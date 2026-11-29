# Beyond the Price of College

A comparative unsupervised learning study of educational inequality, institutional profiles and economic outcomes in the United States. Master 2 DS2E, University of Strasbourg, 2026–2027.

**Authors:** Nicolas Aït Amrouche, Lozo Konan and Dogukan Yener.

## Research question

Can institutional profiles based on net price, Pell Grant participation and student retention help describe differences in college completion, debt and subsequent earnings?

We analyse 1,539 active, main-campus public and private nonprofit institutions with a predominant bachelor's degree, using the November 2, 2026 College Scorecard institution-level release. Earnings, debt and completion are not used to fit the reference clusters.

## Main results

| Indicator | Higher-Pell profile | Lower-Pell profile |
|---|---:|---:|
| Institutions | 723 | 816 |
| Average net price | $16,280 | $25,036 |
| Pell Grant share | 50.02% | 28.24% |
| Retention | 67.42% | 83.46% |
| Completion | 44.28% | 66.96% |
| Mean of institutional median earnings, ten years after entry | $53,222 | $68,717 |

The reference K-means partition has a silhouette of 0.3252 and a Calinski–Harabasz index of 830.70. The Gap statistic favours one group, so the two profiles are descriptive rather than evidence of naturally separated populations. The analysis compares partitioning, hierarchical, density-based and kernel methods, alongside sensitivity checks. Associations are not causal estimates.

![PCA projection of the reference profiles](pca.png)
![Selection of the number of clusters](selection.png)

[Read the research report](Report.pdf).

## Reproduce the analysis

Python 3.13 (macOS/Linux). Copy `Data.zip` from the academic submission into the repository root locally. The raw source archive and historical dictionary are intentionally not redistributed in this repository draft. To assemble `Data.zip` yourself, obtain the exact files from the [College Scorecard data page](https://collegescorecard.ed.gov/data/) and [documentation page](https://collegescorecard.ed.gov/data/data-documentation/), and preserve these internal paths:

```text
Data.zip
  data/Most-Recent-Cohorts-Institution_11022026.zip
  documentation/CollegeScorecardDataDictionary.xlsx
```

The source archive SHA-256 is `4c31be45bb6defc17a972a8084a88d3d7ba4a4044884ea9529c03c7570a7305d`. The workbook used in this study is the October 10, 2024 release; the exact 2026 cohort map was not available. A later download may not match these files. Use the original study archive for exact reproduction.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0 matplotlib==3.10.8 threadpoolctl==3.6.0
python Analysis.py
```

The program creates `results/` and `figures/`. Allow several minutes. The main analysis is in `results/official`. HDBSCAN is exploratory: the Linux and macOS runs yielded cluster sizes 1164/7/6 and 1163/8/6, respectively, with 362 noise observations in both runs. The precise cause remains unverified.

Across 52 result files, 30 matched byte-for-byte and 17 were numerically equivalent (including both profile tables). Five contained density-method differences. At the median PCA neighbour distance with MinPts=4, Linux gave 49 groups and macOS 48, both with 594 noise cases; a group of 12 merged into the largest group (ARI 0.986, including noise as a label). On Linux, adding 1e-12 to epsilon reproduced the macOS labels exactly. For the full space, MinPts=9 at the median threshold, one core/border status differs but the labels agree. The principal DBSCAN results in the report are unchanged. Exact platform mechanisms remain unverified.

## Sources and transparency

Data: U.S. Department of Education, College Scorecard. Literature and methodological references appear in the report. AI assistance was used in preparing code and drafting the report; the full analysis was executed locally by Dogukan Yener. The group should review the report and confirm the contribution statement before publication.
