# Team Payroll and Roster Position Composition: Incremental Predictive Value for NBA Winning Outcomes

## Abstract

This completed study asks whether payroll, roster position composition and position salary allocation improve prediction beyond historical performance. Annual features are lagged; game-level history contains only completed earlier games. Limited hyperparameter searches use fixed temporal splits. The Validation-selected models are **Linear Regression/F7** and **LDA/F7**. Both F7 configurations performed worse than same-model F0 on Final Testing. This is **retrospective out-of-sample prediction**, not causal inference or validated historical live deployment.

The [eight-chapter comprehensive report with two appendices](RESEARCH_REPORT.md) is the maintained, self-contained account, with Traditional Chinese explanations, mathematical derivations, actual results and references.

The report now integrates completed **post-test exploratory extensions** on superstar salary concentration, position-specific concentration, exact position minutes, roster continuity and T−60 injury status. Financial concentration's incremental value is less stable; lagged position minutes and pregame status show directionally consistent observed loss reductions in the two evaluation seasons. These extensions are not new independent confirmatory tests and do not replace the original selected models.

## Research Objectives

1. Assess financial and positional features' incremental predictive value.
2. Compare linear, regularized, local, tree and ensemble models under common splits.
3. Separate model effects from feature effects through within-family comparisons.
4. Report negative/unstable results without Test-based reselection.

## Data Sources and Dataset Summary

- [NBA Data](https://github.com/llimllib/nba_data): historical rosters, NBA IDs, positions, game logs and schedules.
- [NBA Salary Prediction](https://github.com/edwinjeon/NBA-Salary-Prediction): annual salary-only CSV.
- [Candidate comparison](docs/publication/dataset_comparison.md): actual selection and access limitations, not mixed salary definitions.

| Item | Coverage |
|---|---:|
| Seasons | 2020–21 through 2024–25 |
| Roster player-season records | 2,583 |
| Team-seasons | 150 |
| Regular-season games | 6,000 |
| Player ID / position coverage | 100% / 100% |
| Known salary records | 2,505 (96.98%) |
| Unknown salaries | 78; 74 in 2024–25 |

Payroll is the **known annual salary reference subtotal for the historical final-roster cohort**, not a cap/tax/dead-cap/cash ledger. Unknown salaries are not zero. The 2024–25 Test annual predictors use 2023–24, not the incomplete 2024–25 salary snapshot.

## Feature Engineering

Prior-season WP, payroll divided by the source-season league mean, G/F roster proportions and known-salary shares. Center is omitted from models to avoid exact compositional collinearity. Game-level annual variables are Home minus Away; historical F0 adds strictly pregame cumulative/recent-5/recent-10 win rates, calendar rest differences and two no-history flags. Only model-matrix NA receives fit-pool median imputation; player salaries themselves are not imputed. Scaling is fit-only.

| Set | Added to Historical Performance | A / B Predictors |
|---|---|---:|
| F0 | None | 1 / 7 |
| F1 | Payroll | 2 / 8 |
| F2 | Roster | 3 / 9 |
| F3 | Salary Share | 3 / 9 |
| F4 | Payroll + Roster | 4 / 10 |
| F5 | Payroll + Salary Share | 4 / 10 |
| F6 | Roster + Salary Share | 5 / 11 |
| F7 | All blocks | 6 / 12 |

## Experimental Design

| Split | Target Seasons | Regression Rows | Classification Games |
|---|---|---:|---:|
| Initial history | 2020–21 | — | — |
| Training | 2021–22 / 2022–23 | 60 | 2,460 |
| Validation | 2023–24 | 30 | 1,230 |
| Development refit | 2021–22 through 2023–24 | 90 | 3,690 |
| Final Testing | 2024–25 | 30 | 1,230 |

A predicts next-season WP, selecting by Validation RMSE. B predicts Home Win probability/class, selecting by Validation Log Loss with fixed class threshold 0.5. No primary Random Split. SVM base/preprocessing and sigmoid calibration have separate chronological blocks. Testing never tunes, selects, recalibrates or updates parameters.

## Model Families

Regression: Mean/previous-WP baselines, Linear, Ridge, Lasso, KNN, CART, RF and XGBoost. Classification: majority/prior and fixed historical Logistic baselines, Logistic, LDA, QDA, KNN, CART, Linear/RBF SVM, RF and XGBoost. QDA passed recorded Training-only numerical gates.

All 300 finite candidates succeeded; 132 model-by-feature settings were frozen. [Grid](docs/publication/hyperparameter_grid.md), [all candidates](results/prediction_phase2_20261206_v3/hyperparameter_search_results.csv), [frozen configurations](results/prediction_phase2_20261206_v3/selected_models.json).

## Validation and Final Testing Results

| Model | Features | Validation Primary Loss | Final Test Primary Loss |
|---|---|---:|---:|
| Linear Regression | F0 | RMSE 0.130180 | RMSE 0.131047 |
| Linear Regression, primary | F7 | RMSE 0.126179 | RMSE 0.134273 |
| LDA | F0 | Log Loss 0.631621 | Log Loss 0.626310 |
| LDA, primary | F7 | Log Loss 0.629941 | Log Loss 0.628417 |

Linear/F7 Test MAE=0.104905, R-squared=0.296813. LDA/F7 Test Accuracy=65.12%, ROC AUC=0.6973, Brier=0.219332. Confusion matrix: `[[291,270],[159,510]]`, true rows/predicted columns, positive Home Win.

## Key Findings and Limitations

- F7's small Validation gains did not persist in either primary family's Test.
- Payroll/position salary shares showed no stable incremental improvement; F2 roster showed small observed, not established significant/stable, gains.
- Frozen alternatives sometimes ranked better on Test; the primary models were **not reselected**.
- Complexity and lower Training error did not guarantee generalization.
- Historical publication vintages are unverified; final roster is not each game's membership or availability; payroll is partial reference data.
- One Test season, 30 teams and dependent repeated-team games limit inference. Earlier descriptive work had inspected Test-season outcomes; no pristine prospective holdout is claimed. No iid significance, causal effect or proven live deployment is asserted.

## Completed Extension Research

| Feature block / fixed model | 2023–24 evaluation | 2024–25 evaluation | Interpretation |
|---|---|---|---|
| Lagged G/F minute shares / Linear | RMSE 0.130180 → 0.126668, n=30 | RMSE 0.131047 → 0.126639, n=30 | Observed improvements in both seasons |
| Lagged G/F minute differences / LDA | Log Loss 0.631621 → 0.629267, n=1,230 | Log Loss 0.626310 → 0.623876, n=1,230 | Actual past minutes, not current-game information |
| T−60 separate Out/Doubtful/Questionable / LDA | Log Loss 0.629470 → 0.618340, n=1,198 | Log Loss 0.626648 → 0.622088, n=1,218 | Matched listing cohorts; not complete roster availability |
| Top1/3/5, HHI/Gini, position HHI / Linear and LDA | Finite single-block comparisons completed | Small or unstable increments; Top-k did not improve | No new tuning or Test-based reselection |
| Historical retained minutes / Linear and LDA | Matched shorter training history | Did not improve its matched F0 | Not pairwise prior shared success |
| Salary-weighted availability | Reference bounds only | Point features remain NA | Unknown/unlisted is not Available |

All 40 external result rows match primary loss/sample counts; 39 also match all reported metrics. One 2023–24 retention F0 AUC differs by approximately 0.00000133. Exact minutes, continuity and original injury inputs are now readable with pyarrow 26.0.1; all four original injury model rows match. T0 external and T−60 extension cohorts/cutoffs are different and are never directly ranked.

The [complete results index](docs/research_consolidation_20261212_v1/README.md) provides Regression RMSE/MAE/R-squared and Classification Log Loss/Accuracy/AUC/Brier/Precision/Recall/F1, with formulas, sample scopes, baselines and source paths. [Seven-reference verification](docs/research_consolidation_20261212_v1/SEVEN_REFERENCES_VERIFICATION.md) records exact DOI metadata and actual reading boundaries; [additional literature](docs/research_consolidation_20261212_v1/ADDITIONAL_LITERATURE.md) is not treated as a same-data benchmark.

## Directory Structure and Publication Scope

Programs and the historical notebook stay in the project root to preserve imports. [Documentation index](docs/INDEX.md) distinguishes essential/supplementary/history/local-only files. [Results index](docs/RESULTS_INDEX.md) links original formal paths without duplicate figure directories. [Consolidation](docs/research_consolidation_20261212_v1/README.md) adds complete aggregate tables and a [53-entry figure inventory](docs/research_consolidation_20261212_v1/FIGURE_AND_EDA_INDEX.md). New datasets, external six-file package, caches, individual predictions, models and private audit notes remain local; no scientific outputs are overwritten. Redistribution rights for the supplied package are unconfirmed, so its original code/documents/data are not release candidates.

## Installation and Reproducibility

Windows CPython 3.14.0, [pinned environment](../requirements-nba.txt), including pyarrow26.0.1 added during the preceding authorized environment repair. Existing package versions are unchanged. The commands below are setup instructions for a reader, **not commands executed during this consolidation**; run from the repository root:

```powershell
py -3.14 -m venv .venv-nba
.\.venv-nba\Scripts\python.exe -m pip install -r requirements-nba.txt
.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project\verify_publication.py
```

The historical verifier does not train, but its original 18-chapter and documentation-hash assertions are version-specific. For the restructured report, see [Appendix B](RESEARCH_REPORT.md#appendix-b-reproducibility); original scientific artifacts remain unchanged. Full historical replay requires separately authorized identical source snapshots and local integrity archives. Clean-clone one-command retraining is not claimed. [Reproducibility guide](docs/REPRODUCIBILITY.md).

## Documentation and References

- [Full report](RESEARCH_REPORT.md), [index](docs/INDEX.md), [results](docs/RESULTS_INDEX.md).
- [Design](docs/publication/experiment_design.md), [features](docs/publication/feature_sets.json), [availability](docs/publication/feature_availability_audit.csv).
- [Mathematics](docs/publication/mathematical_formulations.md), [course](docs/publication/course_material_mapping.md), [references](docs/publication/references.bib).
- [Figures](docs/publication/figure_inventory.csv), [interpretations](docs/publication/figure_interpretation.md).
- [Dictionary](docs/publication/data_dictionary.md), [dataset metadata](docs/publication/dataset_manifest.json), [publication scope](docs/publication/PUBLICATION_SCOPE.md).

ASML Weeks 1–12 and selected ESLII chapters support the methods. OpenAI Codex assisted code development, data processing and verification, source organization, mathematical explanations and drafting. Numerical findings come from saved experiments; the researcher reviews assumptions, citations and conclusions. AI assistance is not independent scientific evidence. This statement remains available for course-submission disclosure requirements.

## Latest Completed Exploratory Experiment

[Feature Transformation, 2026-12-25](experiments/feature_transformation_20261225_v1/README.md) compares T0–T5 on the original F7 under frozen and equally budgeted tuned settings. Limited log transformations modestly help some linear models, while full second-order expansion risks overfitting and regularization only partly mitigates it. No stable nonlinear financial/roster increment over historical performance is established. Learning curves do not identify sample size as the main cause of weaker complex models.

Frozen OLS T1 Test RMSE is 0.133122 versus its T0 0.134273; frozen LDA T1 Test Log Loss is 0.628042 versus 0.628417. These exploratory changes do not replace the formal Validation-selected OLS/F7 and LDA/F7, and are still above their F0 losses of 0.131047 and 0.626310. [All 320 aggregate rows](experiments/feature_transformation_20261225_v1/results/all_selected_train_validation_test_results.csv), [definitions](experiments/feature_transformation_20261225_v1/configs/feature_definitions.json), [figures](experiments/feature_transformation_20261225_v1/figures/figure_index.csv) and [RQ answers](experiments/feature_transformation_20261225_v1/RQ_ANSWERS.md) preserve the complete comparison.

The official [Experiment C v2](results/roster_scenario_analysis_20261214_v2/README.md) and original A/B scientific outputs are unchanged. Historical v1 and all unconfirmed source datasets remain local. Use the [current verification guide](docs/REPRODUCIBILITY.md), rather than treating an earlier document-hash seal as a verifier of the current report.
