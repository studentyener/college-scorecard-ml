"""Institution-level clustering: Beyond the Price of College.
Run python Analysis.py from the extracted submission directory.
The economic results are descriptive associations, not causal estimates.
"""
import argparse, hashlib, json, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import KMeans, DBSCAN, OPTICS, HDBSCAN
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, adjusted_rand_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
SEED=2026
ROOT=Path(__file__).resolve().parent
STATES=set('AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC'.split())
OUTCOMES=['earnings10','debt','completion']

def prepare(path,pilot,all_campuses=False):
    if path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as z:
            names=[x for x in z.namelist() if Path(x).name.lower()=='most-recent-cohorts-institution.csv']
            if len(names)!=1: raise ValueError('Extract and supply the official institution-level CSV explicitly.')
            with z.open(names[0]) as f: a=pd.read_csv(f,low_memory=False,na_values=['PrivacySuppressed','NULL'])
    else: a=pd.read_csv(path,low_memory=False,na_values=['PrivacySuppressed','NULL'])
    source_n=len(a)
    if pilot:
        d=a.rename(columns={'institution_id':'id','tuition_in_state':'cost','pct_pell_grant':'pell','pct_first_gen':'firstgen','retention_rate':'retention','median_earnings_10yr':'earnings10','grad_median_debt':'debt','graduation_rate':'completion'}).copy()
        cost_kind='Published in-state tuition (pilot proxy; not net cost)'
    else:
        need=['UNITID','CONTROL','PREDDEG','STABBR','UGDS','NPT4_PUB','NPT4_PRIV','PCTPELL','RET_FT4','MD_EARN_WNE_P10','GRAD_DEBT_MDN','C150_4']
        absent=set(need)-set(a.columns)
        if absent: raise ValueError(f'Official schema missing {sorted(absent)}; check vintage/dictionary.')
        for c in set(need)-{'STABBR'}: a[c]=pd.to_numeric(a[c],errors='coerce')
        a=a.loc[a.STABBR.isin(STATES)&a.CONTROL.isin([1,2])&(a.PREDDEG==3)&(a.UGDS>0)].copy()
        broad_n=len(a)
        if not all_campuses and 'CURROPER' in a: a=a.loc[pd.to_numeric(a.CURROPER,errors='coerce')==1].copy()
        active_n=len(a)
        if not all_campuses and 'MAIN' in a: a=a.loc[pd.to_numeric(a.MAIN,errors='coerce')==1].copy()
        main_n=len(a)
        d=pd.DataFrame({'id':a.UNITID,'control':a.CONTROL,'cost':a.NPT4_PUB.where(a.CONTROL==1,a.NPT4_PRIV),'pell':a.PCTPELL,'retention':a.RET_FT4,'earnings10':a.MD_EARN_WNE_P10,'debt':a.GRAD_DEBT_MDN,'completion':a.C150_4})
        d['firstgen']=pd.to_numeric(a['FIRST_GEN'],errors='coerce') if 'FIRST_GEN' in a else np.nan
        if {'NPT41_PUB','NPT41_PRIV'} <= set(a.columns):
            d['low_cost']=pd.to_numeric(a.NPT41_PUB.where(a.CONTROL==1,a.NPT41_PRIV),errors='coerce')
        for flag in ['HBCU','TRIBAL','HSI','PBI','ANNHI','AANAPII','NANTI','MENONLY','WOMENONLY']:
            if flag in a: d[flag]=pd.to_numeric(a[flag],errors='coerce').where(lambda x:x.isin([0,1]))
        cost_kind='Average net price (NPT4_PUB / NPT4_PRIV)'
    for c in d: d[c]=pd.to_numeric(d[c],errors='coerce')
    if d.id.isna().any() or d.id.duplicated().any(): raise ValueError('Missing or duplicate UNITID; investigate instead of deduplicating.')
    for c in ['pell','firstgen','retention','completion']: d[c]=d[c].where(d[c].between(0,1))
    for c in ['earnings10','debt']: d[c]=d[c].where(d[c]>=0)
    if pilot: d.cost=d.cost.where(d.cost>=0)
    # Negative net prices can be legitimate. Signed log retains their sign.
    features=['cost','pell','retention'] + (['firstgen'] if pilot else [])
    missing=d.isna().sum().to_dict(); eligible=len(d)
    included=d[features].notna().all(axis=1)
    coverage=d.assign(included=included).groupby('control').included.agg(['count','sum','mean'])
    # No filtering by economic outcomes on official data.
    d=d.loc[included].reset_index(drop=True)
    if len(d)<20: raise ValueError('Too few observations')
    return d,features,{'source_rows':source_n,'eligible':eligible,'complete':len(d),'missing':missing,'coverage_by_control':coverage.to_dict(),'cost_definition':cost_kind,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'pilot':pilot, **({} if pilot else {'broad_eligible':broad_n,'active_eligible':active_n,'main_active_eligible':main_n if not all_campuses else None,'all_campuses':all_campuses})}

def transform(d,features,robust=False,log=True):
    v=d[features].to_numpy(float).copy()
    if log and 'cost' in features:
        j=features.index('cost');v[:,j]=np.sign(v[:,j])*np.log1p(np.abs(v[:,j]))
    if np.any(np.ptp(v,axis=0)==0): raise ValueError('Constant feature')
    return (RobustScaler() if robust else StandardScaler()).fit_transform(v)

def fit_k(X,k,seed=SEED,n_init=30):
    return KMeans(n_clusters=k,n_init=n_init,random_state=seed,algorithm='lloyd',tol=1e-10,max_iter=1000).fit(X)

def pam(D,k):
    """PAM BUILD + exact best SWAP (distance objective, no squared distances)."""
    n=len(D); med=[]; near=np.full(n,np.inf)
    for _ in range(k):
        cost=np.minimum(D,near[:,None]).sum(axis=0);cost[med]=np.inf
        med.append(int(cost.argmin()));near=np.minimum(near,D[:,med[-1]])
    for _ in range(200):
        a=D[:,med]; owner=a.argmin(axis=1); first=a[np.arange(n),owner];second=np.partition(a,1,axis=1)[:,1]
        base=np.minimum(D,first[:,None])-first[:,None]; common=base.sum(axis=0)
        extra=np.minimum(D,second[:,None])-first[:,None]-base
        delta=np.vstack([common+extra[owner==g].sum(axis=0) for g in range(k)])
        delta[:,med]=np.inf;g,j=np.unravel_index(delta.argmin(),delta.shape)
        if delta[g,j]>=-1e-10: break
        med[g]=int(j)
    else: raise RuntimeError('PAM iteration limit')
    labels=D[:,med].argmin(axis=1);labels[med]=np.arange(k)
    return labels,np.array(med)

def diana(D,k):
    """Top-down DIANA: largest diameter; splinter group via average dissimilarity."""
    groups=[np.arange(len(D))]
    while len(groups)<k:
        j=int(np.argmax([D[np.ix_(g,g)].max() if len(g)>1 else -1 for g in groups])); a=groups.pop(j)
        sub=D[np.ix_(a,a)]; s=int(sub.sum(1).argmax()); b=np.array([a[s]]); a=np.delete(a,s)
        while len(a)>1:
            delta=D[np.ix_(a,a)].sum(1)/(len(a)-1)-D[np.ix_(a,b)].mean(1)
            s=int(delta.argmax())
            if delta[s]<=0: break
            b=np.append(b,a[s]);a=np.delete(a,s)
        groups.extend([a,b])
    labels=np.empty(len(D),int)
    for i,g in enumerate(groups):labels[g]=i
    return labels

def macqueen(X,k,seed):
    """Sequential relocation: exact centroid updated immediately on reassignment."""
    rng=np.random.default_rng(seed); L=rng.permutation(np.arange(len(X))%k)
    counts=np.bincount(L,minlength=k); sums=np.stack([X[L==g].sum(0) for g in range(k)])
    for _ in range(100):
        moves=0
        for i in rng.permutation(len(X)):
            old=L[i];g=np.argmin(((sums/counts[:,None]-X[i])**2).sum(1))
            if g!=old and counts[old]>1:
                sums[old]-=X[i];counts[old]-=1;sums[g]+=X[i];counts[g]+=1;L[i]=g;moves+=1
        if not moves:break
    return L

def core_proxy(D,L,k,fraction=.2):
    """Illustration of Diday's representative cores, not claimed exact historical algorithm.
    Select central observations per cluster and reassign by mean dissimilarity to cores.
    """
    for _ in range(50):
        cores=[]
        for g in range(k):
            a=np.flatnonzero(L==g)
            if not len(a):return L
            scores=D[np.ix_(a,a)].mean(1);cores.append(a[np.argsort(scores)[:max(1,int(np.ceil(fraction*len(a))))]])
        next_=np.stack([D[:,a].mean(1) for a in cores],axis=1).argmin(1)
        if len(np.unique(next_))!=k or np.array_equal(L,next_):return L
        L=next_
    return L

def kernel_kmeans(D,L,k):
    """RBF kernel; initialization from reference partition. Geometry sensitivity only."""
    pos=D[D>0]**2;gamma=1/np.median(pos);K=np.exp(-gamma*D**2)
    for _ in range(100):
        G=np.eye(k)[L];n=G.sum(0)
        if np.any(n==0):raise RuntimeError('Empty kernel cluster')
        A=K@G; dist=1-2*A/n+np.sum(G*A,axis=0)/(n*n); next_=dist.argmin(1)
        if len(np.unique(next_))!=k:return L,gamma,False
        if np.array_equal(next_,L):return L,gamma,True
        L=next_
    return L,gamma,False

def gower(d,features):
    V=d[features].to_numpy(float);ranges=np.ptp(V,axis=0);M=np.abs(V[:,None,:]-V[None,:,:])/ranges
    return (M.sum(2)+(d.control.to_numpy()[:,None]!=d.control.to_numpy()[None,:]))/(len(features)+1)

def cut_merges(Z,k):
    """Cut by merge order, even for centroid linkage with inversions in heights."""
    n=len(Z)+1; active={i:[i] for i in range(n)}
    for i,row in enumerate(Z[:n-k]):
        a,b=map(int,row[:2]);active[n+i]=active.pop(a)+active.pop(b)
    L=np.empty(n,int)
    for g,ids in enumerate(active.values()):L[ids]=g
    assert len(np.unique(L))==k
    return L

def evaluate(X,L,ref=None,D=None):
    valid=L>=0; a=L[valid];k=len(np.unique(a));n=len(a)
    result={'clusters':k,'noise':int((~valid).sum()),'sizes':' / '.join(map(str,sorted(np.unique(a,return_counts=True)[1],reverse=True))),'coverage':float(valid.mean()),'silhouette':np.nan,'ch':np.nan,'ari_common':np.nan,'ref_silhouette_common':np.nan,'native_silhouette':np.nan}
    if 1<k<n:
        result['silhouette']=silhouette_score(X[valid],a);result['ch']=calinski_harabasz_score(X[valid],a)
        if D is not None:result['native_silhouette']=silhouette_score(D[np.ix_(valid,valid)],a,metric='precomputed')
    if ref is not None and n>1:
        result['ari_common']=adjusted_rand_score(ref[valid],a)
        if 1<len(np.unique(ref[valid]))<n:result['ref_silhouette_common']=silhouette_score(X[valid],ref[valid])
    return result

def gap(X,models,B=30):
    rng=np.random.default_rng(SEED);lo=X.min(0);hi=X.max(0);nulls=[rng.uniform(lo,hi,size=X.shape) for _ in range(B)];rows=[]
    for k,model in models.items():
        v=np.log([max(fit_k(A,k,seed=SEED+b,n_init=10).inertia_,1e-15) for b,A in enumerate(nulls)])
        rows.append({'k':k,'gap':v.mean()-np.log(model.inertia_),'se':v.std(ddof=1)*np.sqrt(1+1/B)})
    g=pd.DataFrame(rows);choices=g.k.iloc[:-1][g.gap.iloc[:-1].to_numpy()>=g.gap.iloc[1:].to_numpy()-g.se.iloc[1:].to_numpy()]
    return g,int(choices.iloc[0]) if len(choices) else None

def clustering_analysis(path,pilot,B,all_campuses=False):
    mode='pilot' if pilot else ('official_all_campuses' if all_campuses else 'official');out=ROOT/'results'/mode;fig=ROOT/'figures'/mode;out.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    d,features,meta=prepare(path,pilot,all_campuses);X=transform(d,features);n,p=X.shape;D=squareform(pdist(X)); assert np.allclose(D,D.T) and np.allclose(np.diag(D),0)
    stats=d[features+OUTCOMES].describe().T;stats['skew']=d[features+OUTCOMES].skew();stats['excess_kurtosis']=d[features+OUTCOMES].kurt();stats.to_csv(out/'descriptive.csv');d[features+OUTCOMES].corr().to_csv(out/'correlation.csv')
    models={k:fit_k(X,k) for k in range(1, min(8,n-1)+1)};tab=pd.DataFrame([{'k':k,'wcss':m.inertia_,**evaluate(X,m.labels_)} for k,m in models.items()]);tab.to_csv(out/'k_selection.csv',index=False);g,gk=gap(X,models,B);g.to_csv(out/'gap.csv',index=False)
    if not pilot:
        rotated=PCA().fit_transform(X); gr,kr=gap(rotated,models,B); gr.to_csv(out/'gap_rotated.csv',index=False); meta['k_gap_rotated_one_se']=kr
    k_sil=int(tab.loc[tab.silhouette.idxmax(),'k']);k_ch=int(tab.loc[tab.ch.idxmax(),'k']);k=k_ch if gk==k_ch and k_ch>=2 else k_sil;ref=models[k].labels_.copy();results=[];labels={}
    def add(name,L,metric=None):
        labels[name]=L;results.append({'method':name,**evaluate(X,L,ref,metric)})
    add('K-means',ref);med,ids=pam(D,k);add('PAM Euclidean',med,D);meta['medoid_ids']=d.id.iloc[ids].tolist()
    for metric in ['cityblock','chebyshev','minkowski','correlation']:
        # Pearson is a profile-shape distance and not a general metric. Minkowski p=3.
        dist=squareform(pdist(X,metric,**({'p':3} if metric=='minkowski' else {})))
        if np.isfinite(dist).all():add('PAM '+metric,pam(dist,k)[0],dist)
    # Jaccard only for meaningful binary attributes: no arbitrary thresholding in primary data.
    G=gower(d,features);add('PAM Gower mixed',pam(G,k)[0],G)
    flags=[c for c in ['HBCU','TRIBAL','HSI','PBI','ANNHI','AANAPII','NANTI','MENONLY','WOMENONLY'] if c in d and d[c].notna().all() and d[c].nunique()>1]
    if len(flags)>=2:
        binary=d[flags].to_numpy(bool);J=squareform(pdist(binary,'jaccard'));add('PAM Jaccard binary extension',pam(J,k)[0],J)
    meta['jaccard_flags']=flags;meta['jaccard_note']='Binary institutional designations only; shared absence ignored; all-zero pairs distance zero by convention. Not run when suitable fields are absent.'
    for m in ['single','complete','average','centroid','ward']:
        Z=linkage(X,method=m);add('AGNES '+m,cut_merges(Z,k))
        if m=='ward':
            plt.figure(figsize=(9,4));dendrogram(Z,truncate_mode='lastp',p=min(30,n),show_leaf_counts=True);plt.ylabel('Ward distance');plt.tight_layout();plt.savefig(fig/'ward.png',dpi=150);plt.close()
    add('DIANA',diana(D,k));add('MacQueen sequential',macqueen(X,k,SEED));add('Representative-core illustration',core_proxy(D,ref.copy(),k));L,gamma,conv=kernel_kmeans(D,ref.copy(),k);add('Kernel K-means',L);meta['kernel_gamma']=gamma;meta['kernel_converged']=conv
    pca=PCA().fit(X);Y=pca.transform(X);meta['pca_variance']=pca.explained_variance_ratio_.tolist();db=[]
    for name,A in [('full',X),('PCA2',Y[:,:2])]:
        dist=squareform(pdist(A));p0=A.shape[1]
        for m in sorted(set([max(4,2*p0),3*p0])):
            kd=np.sort(dist,axis=1)[:,m-1]
            for q in [.25,.4,.5,.6,.7,.8,.9,.95]:
                e=float(np.quantile(kd,q));model=DBSCAN(eps=max(e,1e-12),min_samples=m).fit(A);L=model.labels_;db.append({'space':name,'minpts':m,'epsilon':e,'quantile':q,'core':len(model.core_sample_indices_),'border':int((L>=0).sum()-len(model.core_sample_indices_)),**evaluate(X,L,ref)})
                labels[f'DBSCAN {name} m{m} q{q}']=L
    pd.DataFrame(db).to_csv(out/'dbscan_grid.csv',index=False)
    add('OPTICS extension',OPTICS(min_samples=2*p).fit_predict(X));add('HDBSCAN extension',HDBSCAN(min_cluster_size=max(5,2*p),min_samples=2*p).fit_predict(X))
    pd.DataFrame(results).to_csv(out/'methods.csv',index=False)
    rng=np.random.default_rng(SEED);st=[]
    for i in range(20):
        idx=np.sort(rng.choice(n,size=int(.8*n),replace=False));A=transform(d.iloc[idx],features);L=fit_k(A,k,SEED+i).labels_;st.append(adjusted_rand_score(ref[idx],L))
    meta['stability_mean']=float(np.mean(st));meta['stability_min']=float(np.min(st));meta['k_reference']=k;meta['k_silhouette']=k_sil;meta['k_ch']=k_ch;meta['k_gap_one_se']=gk;meta['k_gap_max']=int(g.loc[g.gap.idxmax(),'k'])
    sensitivity=[]
    for name,A in [('robust',transform(d,features,robust=True)),('unlogged',transform(d,features,log=False)),('without_cost',transform(d,[v for v in features if v!='cost']))]:
        L=fit_k(A,k).labels_;sensitivity.append({'variant':name,'ari':adjusted_rand_score(ref,L),**evaluate(X,L,ref)})
    for c,a in d.groupby('control'):
        if len(a)>max(10,k):
            A=transform(a,features);L=fit_k(A,k).labels_;sensitivity.append({'variant':f'within_control_{c}','ari':np.nan,**evaluate(A,L)})
    if not pilot and d.firstgen.notna().sum()>=max(20,k+1):
        mask=d.firstgen.notna().to_numpy(); A=transform(d.loc[mask],features+['firstgen']); L=fit_k(A,k).labels_;sensitivity.append({'variant':'firstgen available cases (cohort audit required)','ari':adjusted_rand_score(ref[mask],L),'sample_fraction':float(mask.mean()),**evaluate(A,L)})
    if not pilot and 'low_cost' in d:
        mask=d.low_cost.notna().to_numpy(); a=d.loc[mask].copy(); a['cost']=a.low_cost; A=transform(a,features); L=fit_k(A,k).labels_; sensitivity.append({'variant':'low-income net price','ari':adjusted_rand_score(ref[mask],L),'sample_fraction':float(mask.mean()),**evaluate(A,L)})
    pd.DataFrame(sensitivity).to_csv(out/'sensitivity.csv',index=False)
    d.assign(cluster=ref).to_csv(out/'analysis_sample.csv',index=False)
    d.assign(cluster=ref).groupby('cluster')[features+OUTCOMES].agg(['count','mean','median','std','min','max']).to_csv(out/'profiles.csv');pd.crosstab(ref,d.control).to_csv(out/'sector.csv');pd.DataFrame({'id':d.id,**labels}).to_csv(out/'assignments.csv',index=False)
    # Candidate institutions for qualitative follow-up; criteria defined on observed institutional distributions.
    cand=d[(d.pell>=d.pell.median())&(d.completion>=d.completion.median())&(d.earnings10>=d.earnings10.median())].copy();cand.to_csv(out/'candidate_cases.csv',index=False)
    # Check decomposition and consistency against sklearn implementation.
    total=((X-X.mean(0))**2).sum();within=sum(((X[ref==j]-X[ref==j].mean(0))**2).sum() for j in np.unique(ref));between=sum((ref==j).sum()*((X[ref==j].mean(0)-X.mean(0))**2).sum() for j in np.unique(ref));assert np.isclose(total,within+between);assert np.isclose(within,models[k].inertia_);assert np.isclose((between/(k-1))/(within/(n-k)),calinski_harabasz_score(X,ref));assert sum(np.unique(ref,return_counts=True)[1])==n
    assert all(r['core']+r['border']+r['noise']==n for r in db);meta['inertia_check']={'total':float(total),'within':float(within),'between':float(between)}
    meta['features']=features;meta['n']=n;meta['p']=p;meta['gap_B']=B;meta['candidate_count']=len(cand);(out/'audit.json').write_text(json.dumps(meta,indent=2,default=lambda x: x.item() if hasattr(x,'item') else str(x)))
    fig0,ax=plt.subplots(1,2,figsize=(9,3.5));ax[0].plot(tab.k,tab.wcss,'o-');ax[0].set(xlabel='K',ylabel='WCSS');ax[1].plot(tab.k,tab.silhouette,'o-');ax[1].set(xlabel='K',ylabel='Silhouette');fig0.tight_layout();fig0.savefig(fig/'selection.png',dpi=150);plt.close(fig0)
    plt.figure(figsize=(6,4));plt.errorbar(g.k,g.gap,yerr=g.se,fmt='o-');plt.xlabel('K');plt.ylabel('Gap');plt.tight_layout();plt.savefig(fig/'gap.png',dpi=150);plt.close()
    plt.figure(figsize=(7,5));plt.scatter(Y[:,0],Y[:,1],c=ref,s=24,cmap='tab10');plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})');plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})');plt.tight_layout();plt.savefig(fig/'pca.png',dpi=150);plt.close()
    print(json.dumps({x:meta[x] for x in ['n','p','k_reference','k_silhouette','k_ch','k_gap_one_se','stability_mean','stability_min','inertia_check']},indent=2))


from scipy.cluster.vq import kmeans2
import xml.etree.ElementTree as ET
import re

R = ROOT
O = ROOT / 'results/official'
F = ROOT / 'figures/official'

# Independent numerical checks and alternative medoid updates
def alternate_medoids(D,k,initial):
    med=np.array(initial,dtype=int)
    for _ in range(200):
        L=D[:,med].argmin(1); L[med]=np.arange(k)
        new=np.array([g[D[np.ix_(g,g)].sum(1).argmin()] for g in [np.where(L==j)[0] for j in range(k)]])
        if np.array_equal(new,med):return L,med
        med=new
    raise RuntimeError('Medoid updates did not converge')

def independent_checks(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        f=z.open('Most-Recent-Cohorts-Institution.csv'); cols=pd.read_csv(f,nrows=0).columns.tolist()
        names=['UNITID','INSTNM','STABBR','CONTROL','PREDDEG','UGDS','MAIN','CURROPER','OPEID6','NPT4_PUB','NPT4_PRIV','NPT41_PUB','NPT41_PRIV','PCTPELL','RET_FT4','MD_EARN_WNE_P10','C150_4','GRAD_DEBT_MDN','FIRST_GEN']
        a=pd.read_csv(z.open('Most-Recent-Cohorts-Institution.csv'),usecols=names,dtype=str)
    for c in set(names)-{'INSTNM','STABBR','OPEID6'}:a[c]=pd.to_numeric(a[c],errors='coerce')
    assert a.UNITID.is_unique
    b=a[a.STABBR.isin(STATES)&a.CONTROL.isin([1,2])&(a.PREDDEG==3)&(a.UGDS>0)].copy();b=b[(b.MAIN==1)&(b.CURROPER==1)].copy()
    b['cost']=np.where(b.CONTROL==1,b.NPT4_PUB,b.NPT4_PRIV)
    b['low_cost']=np.where(b.CONTROL==1,b.NPT41_PUB,b.NPT41_PRIV)
    b['included']=b.cost.notna()&b.PCTPELL.between(0,1)&b.RET_FT4.between(0,1)
    b[['UNITID','CONTROL','included','UGDS','cost','PCTPELL','RET_FT4','MD_EARN_WNE_P10','C150_4','GRAD_DEBT_MDN']].to_csv(O/'eligibility.csv',index=False)
    b.groupby(['CONTROL','included'])[['UGDS','cost','PCTPELL','RET_FT4','MD_EARN_WNE_P10','C150_4','GRAD_DEBT_MDN']].agg(['count','median','mean']).to_csv(O/'missingness_by_sector.csv')
    d=pd.read_csv(O/'analysis_sample.csv');L=d.cluster.to_numpy(); c=b[b.included].set_index('UNITID').loc[d.id]
    assert set(b[b.included].UNITID)==set(d.id)
    for a1,a2 in [('cost','cost'),('pell','PCTPELL'),('retention','RET_FT4'),('earnings10','MD_EARN_WNE_P10'),('debt','GRAD_DEBT_MDN'),('completion','C150_4'),('firstgen','FIRST_GEN'),('low_cost','low_cost')]:
        np.testing.assert_allclose(d[a1],c[a2],equal_nan=True,rtol=1e-10)
    X=d[['cost','pell','retention']].to_numpy().copy();X[:,0]=np.sign(X[:,0])*np.log1p(np.abs(X[:,0]));X=(X-X.mean(0))/X.std(0)
    D=cdist(X,X);n=len(X);groups=np.unique(L);centers=np.stack([X[L==j].mean(0) for j in groups]);W=np.sum((X-centers[L])**2);T=np.sum(X**2);B=T-W;CH=(B/(len(groups)-1))/(W/(n-len(groups)))
    # Independent silhouette via pairwise sums rather than sklearn metric.
    S=np.zeros(n)
    for j in groups:
        mask=L==j; A=D[np.ix_(mask,mask)].sum(1)/(mask.sum()-1); BB=np.min(np.stack([D[np.ix_(mask,L==h)].mean(1) for h in groups if h!=j]),axis=0);S[mask]=(BB-A)/np.maximum(A,BB)
    table=pd.read_csv(O/'k_selection.csv').set_index('k'); assert abs(S.mean()-table.loc[2,'silhouette'])<1e-10; assert abs(CH-table.loc[2,'ch'])<1e-8; assert abs(W-table.loc[2,'wcss'])<1e-8
    _,slabels=kmeans2(X,centers.copy(),minit='matrix',iter=100); assert adjusted_rand_score(L,slabels)==1
    rng=np.random.default_rng(2026); alt=[]
    for _ in range(30):
        la,med=alternate_medoids(D,2,rng.choice(n,2,replace=False));alt.append((D[:,med].min(1).sum(),la,med))
    obj,la,med=min(alt,key=lambda a:a[0]); m=pd.read_csv(O/'methods.csv');m.loc[len(m)]={'method':'K-medoids alternating (course update)',**evaluate(X,la,L,D)};m.to_csv(O/'methods_extended.csv',index=False)
    assign=pd.read_csv(O/'assignments.csv');assert np.array_equal(assign.id,d.id);assign['K-medoids alternating (course update)']=la;assign.to_csv(O/'assignments_extended.csv',index=False)
    # Compare broad sample labels to restricted sample on shared UNITIDs.
    broad=pd.read_csv(R/'results/official_all_campuses/assignments.csv').set_index('id').loc[d.id]
    ari_broad=adjusted_rand_score(L,broad['K-means'])
    # Distinct institutional versus federal reporting units, and outcome duplication risk.
    cases=pd.read_csv(O/'candidate_cases.csv').merge(c[['INSTNM','STABBR','OPEID6']].reset_index(),left_on='id',right_on='UNITID',validate='1:1'); cases.to_csv(O/'candidate_cases_named.csv',index=False)
    # Check stability across full comparison methods after optimally aligning binary labels.
    names=['PAM Euclidean','AGNES ward','DIANA','MacQueen sequential','Kernel K-means','K-medoids alternating (course update)']; aligned=[]
    for name in names:
        x=assign[name].to_numpy();aligned.append(x if np.mean(x==L)>=.5 else 1-x)
    agree=np.mean(np.stack(aligned)==L,axis=0); d['agreement']=agree; d['name']=c.INSTNM.to_numpy(); d['state']=c.STABBR.to_numpy();d['opeid6']=c.OPEID6.to_numpy();d.to_csv(O/'agreement.csv',index=False)
    d['agreement_band']=pd.cut(d.agreement,[-.01,.5,.999,1],labels=['Half or fewer','Majority, not all','Unanimous']);d.groupby('agreement_band',observed=True)[['cost','pell','retention','earnings10','completion']].agg(['count','mean','median']).to_csv(O/'agreement_summary.csv')
    # IQR outliers, retained in main analysis. Show both sector-specific and full case counts.
    rows=[]
    for col in ['cost','pell','retention','earnings10','debt','completion']:
        v=d[col].dropna();q1,q3=v.quantile([.25,.75]);lo=q1-1.5*(q3-q1);hi=q3+1.5*(q3-q1);rows.append({'variable':col,'lower':lo,'upper':hi,'below':int((v<lo).sum()),'above':int((v>hi).sum()),'missing':int(d[col].isna().sum())})
    pd.DataFrame(rows).to_csv(O/'outliers.csv',index=False)
    # Explicit k-distance diagnostic, not tuning on economic outcomes.
    db=pd.read_csv(O/'dbscan_grid.csv');fig,ax=plt.subplots(1,2,figsize=(10,4));
    for m0 in [6,9]:
        kd=np.sort(np.sort(D,axis=1)[:,m0-1]);ax[0].plot(np.linspace(0,1,n),kd,label=f'MinPts={m0}');sub=db[(db.space=='full')&(db.minpts==m0)];ax[1].plot(sub.epsilon,sub.noise/n,'o-',label=f'MinPts={m0}')
    ax[0].set(xlabel='Ordered fraction of observations',ylabel='k-distance');ax[1].set(xlabel='Epsilon',ylabel='Noise share');ax[0].legend();ax[1].legend();fig.tight_layout();fig.savefig(F/'density_diagnostics.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(10,3.5));
    for j,col in enumerate(['cost','pell','retention']):ax[j].hist(d[col],bins=35);ax[j].set(xlabel=col,ylabel='Institutions' if j==0 else '')
    fig.tight_layout();fig.savefig(F/'distributions.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(d.pell,d.retention,c=L,s=10,alpha=.65);ax.set(xlabel='Pell share',ylabel='Retention rate');fig.tight_layout();fig.savefig(F/'pell_retention.png',dpi=150);plt.close(fig)
    summary={'raw_rows':len(a),'raw_columns':len(cols),'raw_unique_unitid':a.UNITID.nunique(),'eligible':len(b),'sample':n,'source_fields_independently_matched':8,'duplicate_unitid':int(d.id.duplicated().sum()),'distinct_opeid6':int(c.OPEID6.nunique()),'missing_opeid6':int(c.OPEID6.isna().sum()),'independent_W':W,'independent_CH':CH,'independent_silhouette':S.mean(),'scipy_kmeans2_same_partition':True,'broad_sample_ari_on_common':ari_broad,'alternating_medoid_objective':obj,'alternating_medoid_ids':d.id.iloc[med].tolist(),'agreement_unanimous':int((agree==1).sum()),'agreement_half_or_less':int((agree<=.5).sum()),'low_net_price_cases':int(d.low_cost.notna().sum()),'candidate_cases':len(cases),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (O/'independent_checks.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

# Robustness and sensitivity
def dynamic_cores(D,initial,q,max_iter=100):
    """Diday (1971), example 2: fixed-size sets, sum of Euclidean distances.
    Update q representatives over all observations; deterministic ties."""
    L=initial.copy(); k=len(np.unique(L)); n=len(L)
    def update(L):return np.stack([np.argsort(D[:,L==g].sum(1),kind='stable')[:q] for g in range(k)])
    C=update(L); trace=[]
    for t in range(max_iter):
        V=np.column_stack([D[:,c].sum(1) for c in C]); L=V.argmin(1)
        if len(np.unique(L))!=k:raise ValueError('empty core group')
        current=float(V[np.arange(n),L].sum()); new=update(L)
        objective=float(sum(D[np.ix_(L==g,new[g])].sum() for g in range(k)))
        assert objective<=current+1e-7
        if trace:assert current<=trace[-1]+1e-7
        trace.append(objective)
        if np.array_equal(C,new):return L,new,trace,True
        C=new
    return L,C,trace,False

def supplementary_analysis():
    d=pd.read_csv(O/'analysis_sample.csv'); ref=d.cluster.to_numpy(); X=transform(d,['cost','pell','retention']); D=squareform(pdist(X)); n=len(d)
    def row(name,L,A=X):
        k=len(np.unique(L));return dict(method=name,k=k,sizes=' / '.join(map(str,sorted(np.unique(L,return_counts=True)[1],reverse=True))),silhouette=float(silhouette_score(A,L)),ch=float(calinski_harabasz_score(A,L)),ari_reference=float(adjusted_rand_score(ref,L)))
    rows=[];traces=[]
    for q in [1,5,15,30,60]:
        L,C,T,ok=dynamic_cores(D,ref,q); rows.append(dict(**row('Diday fixed cores',L),q=q,iterations=len(T),objective_per_core=T[-1]/q,converged=ok,overlap=len(set(C[0])&set(C[1]))));traces.extend(dict(q=q,iteration=i+1,objective=v) for i,v in enumerate(T));assert ok
    pd.DataFrame(rows).to_csv(O/'diday_fixed_cores.csv',index=False);pd.DataFrame(traces).to_csv(O/'diday_trace.csv',index=False)
    pd.DataFrame([dict(seed=s,**row('MacQueen sequential',macqueen(X,2,s))) for s in range(2026,2046)]).to_csv(O/'macqueen_order.csv',index=False)
    h=[]
    for method in ['single','complete','average','centroid','ward']:
        Z=linkage(X,method=method)
        for k in range(2,9):h.append(row(method,cut_merges(Z,k)))
    for k in range(2,9):h.append(row('DIANA',diana(D,k)))
    pd.DataFrame(h).to_csv(O/'hierarchy_k_grid.csv',index=False)
    A=transform(d,['cost','pell']);alt=fit_k(A,2).labels_; rr=row('access-only K-means',alt,A);rr['silhouette_common_3d']=silhouette_score(X,alt)
    pd.DataFrame([rr]).to_csv(O/'access_only.csv',index=False)
    d.assign(access_cluster=alt).groupby('access_cluster')[['cost','pell','retention','completion','earnings10','debt']].agg(['count','mean','median']).to_csv(O/'access_only_profiles.csv')
    sc=[]
    for group in ['all','public','nonprofit']:
        a=d if group=='all' else d[d.control==(1 if group=='public' else 2)];valid=a[['pell','completion','earnings10']].notna().all(axis=1)
        for q in [.4,.5,.6,.7]:
            t=a[['pell','completion','earnings10']].quantile(q);hit=(a[['pell','completion','earnings10']]>=t).all(axis=1)&valid;sc.append(dict(group=group,quantile=q,n=len(a),observed_outcomes=int(valid.sum()),candidates=int(hit.sum()),pell=t.pell,completion=t.completion,earnings10=t.earnings10))
    pd.DataFrame(sc).to_csv(O/'candidate_thresholds.csv',index=False)
    d.groupby(['control','cluster'])[['cost','pell','retention','completion','earnings10','debt']].agg(['count','mean','median']).to_csv(O/'sector_profiles.csv')
    C=np.stack([X[ref==g].mean(0) for g in sorted(np.unique(ref))]);dist=cdist(X,C);margin=np.abs(dist[:,0]-dist[:,1]);ag=pd.read_csv(O/'agreement.csv').set_index('id').loc[d.id,'agreement'].to_numpy();mm=pd.DataFrame({'margin':margin,'agreement':ag});mm['band']=pd.qcut(mm.margin,4,labels=['Q1 closest','Q2','Q3','Q4 farthest']);mm.groupby('band',observed=True).agg(n=('margin','size'),median_margin=('margin','median'),mean_agreement=('agreement','mean')).to_csv(O/'boundary_agreement.csv')
    fig,ax=plt.subplots(figsize=(7.8,4.1));m=pd.DataFrame(h)
    for method,a in m.groupby('method'):ax.plot(a.k,a.silhouette,marker='o',label=method)
    ax.set(xlabel='Number of clusters',ylabel='Silhouette (Euclidean)');ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(F/'hierarchy_k.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.4,4.0));ax.scatter(margin,ag,s=8,alpha=.24);ax.set(xlabel='Absolute difference between distances to centroids',ylabel='Fraction of six methods agreeing');fig.tight_layout();fig.savefig(F/'boundary.png',dpi=160);plt.close(fig)
    # Outlier and missingness sensitivity: not a replacement for the reference.
    vars=['cost','pell','retention']; q1=d[vars].quantile(.25);q3=d[vars].quantile(.75);iqr=q3-q1
    keep=~((d[vars]<q1-1.5*iqr)|(d[vars]>q3+1.5*iqr)).any(axis=1); sub=d[keep]
    L=fit_k(transform(sub,vars),2).labels_; extra=[{'variant':'exclude IQR flags','n':len(sub),'common_n':len(sub),'ari':adjusted_rand_score(ref[keep],L)}]
    e=pd.read_csv(O/'eligibility.csv').rename(columns={'UNITID':'id','CONTROL':'control','PCTPELL':'pell','RET_FT4':'retention'}); e=e[e[vars].notna().sum(1)>=2].copy()
    for v in vars:e[v]=e[v].fillna(e.groupby('control')[v].transform('median'))
    assert e[vars].notna().all().all(); L=fit_k(transform(e,vars),2).labels_; match=pd.Series(L,index=e.id).reindex(d.id);assert match.notna().all();extra.append({'variant':'sector median imputation, at least two observed','n':len(e),'common_n':len(d),'ari':adjusted_rand_score(ref,match)})
    pd.DataFrame(extra).to_csv(O/'outlier_missing_sensitivity.csv',index=False)
    # Selection figure includes the elbow, silhouette and both Gap references.
    ks=pd.read_csv(O/'k_selection.csv');gp=pd.read_csv(O/'gap.csv');gr=pd.read_csv(O/'gap_rotated.csv')
    fig,axs=plt.subplots(1,3,figsize=(10.2,3.2));axs[0].plot(ks.k,ks.wcss,'o-');axs[0].set(xlabel='K',ylabel='Within inertia',title='Elbow');axs[1].plot(ks.k,ks.silhouette,'o-');axs[1].set(xlabel='K',ylabel='Silhouette',title='Silhouette');axs[2].errorbar(gp.k,gp.gap,yerr=gp.se,fmt='o-',label='Axis aligned');axs[2].errorbar(gr.k,gr.gap,yerr=gr.se,fmt='s-',label='PCA rotated');axs[2].set(xlabel='K',ylabel='Gap',title='Gap statistic');axs[2].legend(fontsize=7);fig.tight_layout();fig.savefig(F/'selection_v3.png',dpi=180);plt.close(fig)
    print('Supplementary diagnostics complete.')

# Variable definitions and alternative outcomes
def documentation_checks(raw, dictionary):
    OUT=ROOT/'results'/'documentation_audit'; OUT.mkdir(parents=True,exist_ok=True)
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(dictionary) as z:
        strings=[''.join(t.itertext()) for t in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',ns)]
        def sheet(n):
            for row in ET.fromstring(z.read(f'xl/worksheets/sheet{n}.xml')).findall('.//m:row',ns):
                d={}
                for c in row.findall('m:c',ns):
                    v=c.find('m:v',ns)
                    if v is not None: d[re.sub(r'\d+$','',c.attrib['r'])]=strings[int(v.text)] if c.attrib.get('t')=='s' else v.text
                yield int(row.attrib['r']),d
        release=dict(sheet(1))[2]['A']; keys=['NPT4_PUB','NPT4_PRIV','NPT41_PUB','NPT41_PRIV','PCTPELL','PCTPELL_DCS','FTFTPCTPELL','RET_FT4','C150_4','GRAD_DEBT_MDN','MD_EARN_WNE_P10','MD_EARN_WNE_5YR','UGDS','MAIN','CURROPER','PREDDEG','CONTROL']
        rows=[{'variable':d['A'],'dictionary_row':i,'historical_cohort':d.get('B'),'historical_merged_file':d.get('C'),'warning':'2024 dictionary; not verified for 2026 release'} for i,d in sheet(6) if d.get('A') in keys]
        pd.DataFrame(rows).to_csv(OUT/'historical_cohort_map.csv',index=False)
        assert '2024' in release
    cols=['UNITID','OPEID6','ICLEVEL','PCTPELL','PCTPELL_DCS','FTFTPCTPELL','MD_EARN_WNE_P10','MD_EARN_WNE_5YR','COUNT_WNE_P10','COUNT_WNE_5YR']
    with zipfile.ZipFile(raw) as z:
        with z.open('Most-Recent-Cohorts-Institution.csv') as f: a=pd.read_csv(f,usecols=cols,low_memory=False)
    for c in cols: a[c]=pd.to_numeric(a[c],errors='coerce')
    d=pd.read_csv(ROOT/'results/official/analysis_sample.csv').merge(a,left_on='id',right_on='UNITID',validate='one_to_one')
    assert len(d)==1539 and np.allclose(d.pell,d.PCTPELL)
    assert np.allclose(d.earnings10,d.MD_EARN_WNE_P10,equal_nan=True)
    assert d.id.is_unique
    assert set(d.cluster)=={0,1}
    res=[]; profiles=[]
    with threadpool_limits(limits=1):
        for c in ['PCTPELL','PCTPELL_DCS','FTFTPCTPELL']:
            sub=d.loc[d[c].between(0,1)].copy(); X=StandardScaler().fit_transform(np.column_stack([np.sign(sub.cost)*np.log1p(abs(sub.cost)),sub[c],sub.retention])); fit=KMeans(n_clusters=2,n_init=30,random_state=2026,algorithm='lloyd',tol=1e-10,max_iter=1000).fit(X); lab=fit.labels_; lab=lab if sub.loc[lab==0,c].mean()>sub.loc[lab==1,c].mean() else 1-lab
            res.append({'variable':c,'n':len(sub),'silhouette':silhouette_score(X,lab),'CH':calinski_harabasz_score(X,lab),'ARI_reference':adjusted_rand_score(sub.cluster,lab),'changed':int((sub.cluster.to_numpy()!=lab).sum()),'n_high_Pell':int((lab==0).sum()),'n_low_Pell':int((lab==1).sum())})
            for g in [0,1]:
                p=sub.loc[lab==g]; profiles.append({'variable':c,'group':g,'n':len(p),'pell_mean':p[c].mean(),'cost_mean':p.cost.mean(),'retention_mean':p.retention.mean(),'completion_mean':p.completion.mean(),'earnings10_mean':p.earnings10.mean()})
        assert res[0]['ARI_reference']==1
    pd.DataFrame(res).to_csv(OUT/'pell_comparison.csv',index=False); pd.DataFrame(profiles).to_csv(OUT/'pell_profiles.csv',index=False)
    # Alternative outcome and common-case comparison, no refit or outcome-based cluster selection.
    for c in ['MD_EARN_WNE_5YR','MD_EARN_WNE_P10']: d[c]=d[c].where(d[c]>=0)
    common=d[['MD_EARN_WNE_5YR','MD_EARN_WNE_P10']].notna().all(axis=1)
    records=[]
    for name, mask in [('available',pd.Series(True,index=d.index)),('common_both',common),('common_counts_ge30',common & (d.COUNT_WNE_P10>=30) & (d.COUNT_WNE_5YR>=30))]:
        for g in [0,1]:
            p=d.loc[mask & (d.cluster==g)]
            for c in ['MD_EARN_WNE_P10','MD_EARN_WNE_5YR']:
                records.append({'sample':name,'cluster':g,'metric':c,'n':int(p[c].count()),'mean_of_medians':p[c].mean(),'median_of_medians':p[c].median()})
    pd.DataFrame(records).to_csv(OUT/'earnings_sensitivity.csv',index=False)
    meta={'dictionary_release':release,'dictionary_sha256':hashlib.sha256(dictionary.read_bytes()).hexdigest(),'raw_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'n':len(d),'four_year_count':int((d.ICLEVEL==1).sum()),'opeid6_duplicates_nonmissing':int(d.OPEID6.dropna().duplicated().sum()),'common_earnings':int(common.sum()),'newer_schema_carnegie':True}
    (OUT/'audit.json').write_text(json.dumps(meta,indent=2)); print(meta);print(pd.DataFrame(res).to_string(index=False));print(pd.DataFrame(records).to_string(index=False))

# Figures used in the report
def monochrome_figures():
    F = ROOT/'figures/monochrome'
    F.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white'})
    def save(fig, name):
        fig.tight_layout(); fig.savefig(F/name, dpi=180); plt.close(fig)

    d = pd.read_csv(O/'analysis_sample.csv')
    X = transform(d, ['cost','pell','retention'])
    L = d.cluster.to_numpy()
    D = cdist(X,X)
    fig, ax = plt.subplots(1,3,figsize=(10,3.5))
    for j, (col,label) in enumerate([('cost','Net price ($)'),('pell','Pell share'),('retention','Retention rate')]):
        ax[j].hist(d[col],bins=35,color='0.35',edgecolor='white',linewidth=.3)
        ax[j].set(xlabel=label,ylabel='Institutions' if j==0 else '')
    save(fig,'distributions.png')
    def scatter(ax,x,y):
        ax.scatter(x[L==1],y[L==1],s=13,marker='o',facecolors='none',edgecolors='0.55',linewidths=.6,alpha=.7,label='Profile B')
        ax.scatter(x[L==0],y[L==0],s=10,marker='.',c='black',alpha=.65,label='Profile A')
        ax.legend(loc='best',fontsize=8,frameon=False)
    fig,ax=plt.subplots(figsize=(7,4));scatter(ax,d.pell.to_numpy(),d.retention.to_numpy());ax.set(xlabel='Pell share',ylabel='Retention rate');save(fig,'pell_retention.png')
    ks=pd.read_csv(O/'k_selection.csv');gp=pd.read_csv(O/'gap.csv');gr=pd.read_csv(O/'gap_rotated.csv')
    fig,axs=plt.subplots(1,3,figsize=(10.2,3.2));axs[0].plot(ks.k,ks.wcss,'ko-',ms=3);axs[0].set(xlabel='K',ylabel='Within inertia',title='Elbow');axs[1].plot(ks.k,ks.silhouette,'ko-',ms=3);axs[1].set(xlabel='K',ylabel='Silhouette',title='Silhouette');axs[2].errorbar(gp.k,gp.gap,yerr=gp.se,fmt='ko-',ms=3,label='Axis aligned');axs[2].errorbar(gr.k,gr.gap,yerr=gr.se,fmt='s--',color='0.4',ms=3,label='PCA rotated');axs[2].set(xlabel='K',ylabel='Gap',title='Gap statistic');axs[2].legend(fontsize=7,frameon=False);save(fig,'selection.png')
    fig,ax=plt.subplots(figsize=(9,4));dendrogram(linkage(X,method='ward'),truncate_mode='lastp',p=min(30,len(X)),show_leaf_counts=True,link_color_func=lambda _: 'black',ax=ax);ax.set_ylabel('Ward distance');save(fig,'ward.png')
    m=pd.read_csv(O/'hierarchy_k_grid.csv');fig,ax=plt.subplots(figsize=(7.8,4.1))
    for (name,g), marker,ls in zip(m.groupby('method'),['o','s','^','D','v','P'],['-','--','-.',':','--','-.']):
        ax.plot(g.k,g.silhouette,marker=marker,ls=ls,color='black',ms=4,lw=1,label=name)
    ax.set(xlabel='Number of clusters',ylabel='Silhouette (Euclidean)');ax.legend(ncol=2,fontsize=8,frameon=False);save(fig,'hierarchy.png')
    db=pd.read_csv(O/'dbscan_grid.csv');fig,ax=plt.subplots(1,2,figsize=(10,4))
    for m0,ls,marker in [(6,'-','o'),(9,'--','s')]:
        kd=np.sort(np.sort(D,axis=1)[:,m0-1]);ax[0].plot(np.linspace(0,1,len(X)),kd,ls,color='black',label=f'MinPts={m0}');sub=db[(db.space=='full')&(db.minpts==m0)];ax[1].plot(sub.epsilon,sub.noise/len(X),ls=ls,marker=marker,ms=3,color='black',label=f'MinPts={m0}')
    ax[0].set(xlabel='Ordered fraction of observations',ylabel='k-distance');ax[1].set(xlabel='Epsilon',ylabel='Noise share');ax[0].legend(frameon=False);ax[1].legend(frameon=False);save(fig,'density.png')
    pca=PCA().fit(X);Y=pca.transform(X);fig,ax=plt.subplots(figsize=(7,5));scatter(ax,Y[:,0],Y[:,1]);ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})');save(fig,'pca.png')
    C=np.stack([X[L==g].mean(0) for g in sorted(np.unique(L))]);dist=cdist(X,C);margin=np.abs(dist[:,0]-dist[:,1]);ag=pd.read_csv(O/'agreement.csv').set_index('id').loc[d.id,'agreement'].to_numpy();fig,ax=plt.subplots(figsize=(7.4,4));ax.scatter(margin,ag,s=8,alpha=.28,color='black');ax.set(xlabel='Absolute difference between distances to centroids',ylabel='Fraction of six methods agreeing');save(fig,'boundary.png')


# Run the complete empirical analysis in the order used in the report.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gap-reps', type=int, default=100,
                        help='Number of null samples per K (100 for the report)')
    args = parser.parse_args()
    raw_name = 'data/Most-Recent-Cohorts-Institution_11022026.zip'
    dictionary_name = 'documentation/CollegeScorecardDataDictionary.xlsx'
    with zipfile.ZipFile(ROOT / 'Data.zip') as archive:
        for name in (raw_name, dictionary_name):
            dest = ROOT / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.read(name))
    raw = ROOT / raw_name
    dictionary = ROOT / dictionary_name
    with threadpool_limits(limits=1):
        clustering_analysis(raw, False, args.gap_reps, True)
        clustering_analysis(raw, False, args.gap_reps)
        independent_checks(raw)
        supplementary_analysis()
        documentation_checks(raw, dictionary)
    monochrome_figures()

if __name__ == '__main__':
    main()
