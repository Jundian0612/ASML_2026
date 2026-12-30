# ASML 2026

Applied Statistical Machine Learning

## Course Information

This repository contains coursework and a completed NBA statistical machine learning study. [Official course](https://chtsao.gitlab.io/asml26/about/) · [Course materials](https://chtsao.gitlab.io/asml26/posts/) · **Course textbook:** Hastie, Tibshirani and Friedman (2009), [The Elements of Statistical Learning, Second Edition](https://link.springer.com/book/10.1007/978-0-387-84858-7). Third-party teaching texts are not redistributed by this update.

## Research Project

**Team Payroll and Roster Position Composition: Incremental Predictive Value for NBA Winning Outcomes**

Do payroll and roster allocation improve prediction beyond historical performance? The study separates association, prediction and causality. Its positioning is **retrospective out-of-sample prediction**, not a validated live forecasting system.

## Research Objectives

- Predict next-season winning percentage (Experiment A).
- Predict Home Win probability and class (Experiment B).
- Measure incremental feature value through matched, same-model comparisons.
- Examine frozen-model roster scenarios (Experiment C), without claiming optimal real rosters or causal effects.

## Dataset Overview

2020–21 through 2024–25 Regular Season: **2,583 roster player-season records, 150 team-seasons and 6,000 games**. Player ID and position coverage are 100%; salary coverage is 96.98% (78 unknown salaries). Payroll is a known annual salary reference subtotal for the historical final roster, **not** complete cap, dead-cap or cash expenditure. Unknown salary is not replaced with zero. [Dataset dictionary](nba_payroll_roster_project/docs/publication/data_dictionary.md) · [Sources and coverage](nba_payroll_roster_project/docs/publication/dataset_manifest.json).

## Experimental Design

| Target seasons | Role | A: team-seasons | B: games |
|---|---|---:|---:|
| 2021–22, 2022–23 | Training | 60 | 2,460 |
| 2023–24 | Validation | 30 | 1,230 |
| 2024–25 | Final Test | 30 | 1,230 |

2020–21 supplies initial lagged features. General final refit uses 90 team-seasons / 3,690 games; SVM retains separate chronological base-fit/calibration blocks. Preprocessing is fit-only, selection uses Validation RMSE / Log Loss, and configurations are frozen before Test evaluation.

## Research Methodology

F0–F7 combine historical performance with payroll, roster composition and position salary shares. Baselines, linear/regularized models, KNN, CART, LDA/QDA, SVM, Random Forest and XGBoost were evaluated on the same temporal splits, CPU-only and single-threaded.

```mermaid
flowchart LR
    D[Historical datasets] --> F[Lagged and pregame features]
    F --> T[Training and limited tuning]
    T --> V[Validation selection]
    V --> R[Frozen configuration and refit]
    R --> E[Final Test]
    E --> X[Interpretation and exploratory extensions]
```

## Key Results

| Formal model | F0 Test | F7 Test | Primary metric |
|---|---:|---:|---|
| Linear Regression | 0.131047 | 0.134273 | RMSE |
| LDA | 0.626310 | 0.628417 | Log Loss |

Validation-selected main models remain **Linear Regression/F7** and **LDA/F7**. LDA/F7 Test Accuracy is **65.12%**, ROC AUC **0.6973**. The main models' F7 did not outperform their own F0. Financial and positional salary information did not show stable incremental predictive gains. [Complete results](nba_payroll_roster_project/docs/RESULTS_INDEX.md).

## Exploratory Analysis

All later analyses are **Post-test Exploratory**, not new independent confirmatory tests. Salary concentration (Top-k, HHI, Gini), position-specific concentration and historical retention showed less stable gains. Position minutes and pregame injury information showed directionally consistent loss improvements across the two evaluated seasons; this does not establish causality or universal metric improvement.

In 2024–25, minutes features changed OLS RMSE from 0.131047 to 0.126639 and LDA Log Loss from 0.626310 to 0.623876. On the separate, report-qualified common injury sample (1,218 games), T−60 Log Loss changed from 0.626648 to 0.622088. Different samples must not be mixed in a ranking. [Consolidated research](nba_payroll_roster_project/docs/research_consolidation_20261212_v1/CONSOLIDATED_RESEARCH.md).

### Feature Transformation and Learning Curves

The completed [December 25 experiment](nba_payroll_roster_project/experiments/feature_transformation_20261225_v1/README.md) preserves original F7 and compares T0–T5 under frozen hyperparameters and equal-budget limited tuning. Its 320 aggregate result rows include historical controls; no models were retrained for this publication.

- Limited log transformation modestly improved some simple models: frozen OLS Test RMSE 0.134273 → 0.133122; frozen LDA Test Log Loss 0.628417 → 0.628042.
- More model/feature complexity did not guarantee better generalization. Full second-order polynomial features showed overfitting risks; regularization partly mitigated them.
- Nonlinear payroll/roster information still did not demonstrate stable gains beyond historical performance. Validation-selected transformed models did not replace the formal main models.
- Chronological learning diagnostics are not evidence that limited sample size is the main cause of complex models' weaker performance.

[Full transformation report](nba_payroll_roster_project/experiments/feature_transformation_20261225_v1/FEATURE_TRANSFORMATION_REPORT.md) · [RQ answers](nba_payroll_roster_project/experiments/feature_transformation_20261225_v1/RQ_ANSWERS.md) · [14-figure index](nba_payroll_roster_project/experiments/feature_transformation_20261225_v1/figures/figure_index.csv).

## Scenario Analysis

[Experiment C v2](nba_payroll_roster_project/results/roster_scenario_analysis_20261214_v2/README.md) varies G/F/C composition while holding other inputs fixed, with ternary comparisons, budget levels and composition-preserving ICE. Model responses are conditional sensitivities, not causal effects or feasible roster optima. v1 is local historical material; v2 corrects the historical-support threshold without changing predictions.

## Documentation

| Resource | Purpose |
|---|---|
| [NBA project README](nba_payroll_roster_project/README.md) | Project overview and navigation |
| [Research report](nba_payroll_roster_project/RESEARCH_REPORT.md) | Eight chapters, mathematical methods, results and limitations |
| [Documentation index](nba_payroll_roster_project/docs/INDEX.md) | Formal, exploratory and historical material |
| [Results index](nba_payroll_roster_project/docs/RESULTS_INDEX.md) | Aggregate comparisons and scientific sources |
| [Formal figure inventory](nba_payroll_roster_project/docs/publication/figure_inventory.csv) | Formal PNG/PDF plots |
| [Extended figure and EDA index](nba_payroll_roster_project/docs/research_consolidation_20261212_v1/FIGURE_AND_EDA_INDEX.md) | Concentration, minutes, availability and cases |
| [Critical literature review](nba_payroll_roster_project/docs/critical_review_20261212_v1/CRITICAL_LITERATURE_REVIEW.md) | Evidence scope and comparative evaluation |
| [Reproducibility](nba_payroll_roster_project/docs/REPRODUCIBILITY.md) | Public verification and full replay boundaries |
| [Original proposal](nba_payroll_roster_project/docs/ASML2026_proposal.pdf) | Historical scope, before the final design |

## Repository Structure

```text
ASML_2026/
├── README.md
├── .gitattributes
├── .gitignore
├── requirements-nba.txt
├── Week3_HW1/                         # Existing coursework
└── nba_payroll_roster_project/
    ├── README.md
    ├── RESEARCH_REPORT.md
    ├── *.py / *.ipynb                 # Existing programs kept in place
    ├── data/                         # Sources and integrated rows local-only
    ├── docs/                         # Public documentation and indexes
    ├── experiments/                  # Versioned exploratory transformations
    ├── results/                      # Formal and exploratory aggregate results
    ├── figures/                      # Historical descriptive figures
    └── scripts/                      # Current public-artifact verifier
```

## Reproducibility

Windows CPython 3.14.0, [pinned dependencies](requirements-nba.txt), seed 42, one CPU thread. From the repository root, verify the reviewed release without data downloads or model fitting:

```powershell
.\.venv-nba\Scripts\python.exe -X utf8 -B nba_payroll_roster_project/scripts/verify_public_release.py
```

Public sources, configurations, aggregate results and figures support inspection. Exact historical replay also requires lawfully obtained datasets and the local original archive. Private prediction rows, model binaries, machine-specific manifests, logs, third-party packages and unconfirmed writing workspaces are not published. Earlier version-specific manifests remain historical seals, not hashes of this updated documentation.

## Research Limitations

Small team-season samples, one formal Test season, repeated team observations, unknown salary, final-roster membership and uncertain historical publication availability limit inference. Later results use an already inspected Test season and are exploratory. Predictive association is not causality; cross-dataset Accuracy comparisons are not fair model rankings.

## References

[ASML course](https://chtsao.gitlab.io/asml26/posts/) · [ESLII textbook](https://link.springer.com/book/10.1007/978-0-387-84858-7) · [Verified bibliography](nba_payroll_roster_project/docs/publication/references.bib) · [Source comparison](nba_payroll_roster_project/docs/publication/dataset_comparison.md).

AI-assisted implementation and documentation were reviewed by the researcher, who remains responsible for assumptions, source interpretation and conclusions. [Project disclosure](nba_payroll_roster_project/README.md#documentation-and-references).
