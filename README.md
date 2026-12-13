# ASML 2026

Applied Statistical Machine Learning

This repository contains coursework and a completed NBA research project connecting statistical learning theory, feature engineering and chronological model assessment. The research is a **retrospective out-of-sample prediction study**, not a causal analysis or a validated live forecasting system.

## Course Resources

- [Official course website](https://chtsao.gitlab.io/asml26/about/)
- [Course posts and materials](https://chtsao.gitlab.io/asml26/posts/)
- **Course textbook:** Hastie, Tibshirani and Friedman (2009), [The Elements of Statistical Learning, Second Edition](https://link.springer.com/book/10.1007/978-0-387-84858-7). The textbook PDF is not included in the current repository files.
- [Week 3 coursework](Week3_HW1/)

Course materials remain subject to their original rights. This documentation update does not redistribute additional textbook or lecture files.

## Research Project

**Predicting NBA Team Performance Using Payroll and Roster Composition: A Statistical Machine Learning Approach**

Do payroll and positional allocation add predictive information beyond historical performance? The dataset covers **2020–21 through 2024–25**: **2,583 roster player-season records, 150 team-seasons and 6,000 Regular Season games**. Salary is known for 2,505 records (96.98%); 78 remain unknown.

Completed extensions assess **superstar salary concentration (Top-k, HHI and Gini), position-specific concentration, actual position minutes, roster continuity and pregame player-status information**. They retain the original models and are explicitly **post-test exploratory**, not new independent confirmatory tests.

Payroll means the **known annual salary reference subtotal of the historical final roster**, not an official cap, tax, dead-cap or cash-payment ledger. Unknown salary is not set to zero.

### Methodology

- **Experiment A:** next-season winning percentage from lagged annual features; selection by Validation RMSE.
- **Experiment B:** Home Win probability/class from lagged annual differences and strictly pregame history; selection by Validation Log Loss.
- **Temporal split:** Training targets 2021–22/2022–23, Validation 2023–24, Final Test 2024–25. General final refit uses Training + Validation; SVM retains separate chronological base/calibration blocks.
- **F0–F7:** historical performance plus all combinations of payroll, roster composition and position salary shares; assess feature value within the same model family.
- **Methods:** linear/regularized models, KNN, CART, LDA/QDA, SVM, Random Forest and XGBoost, with simple baselines. All original training was CPU-only and single-threaded.

## Research Framework

```mermaid
flowchart LR
    D[Historical public datasets] --> F[Lagged annual and pregame features]
    F --> T[Training and finite search]
    T --> V[Validation selection]
    V --> C[Frozen configurations]
    C --> R[Development refit]
    R --> E[2024-25 final evaluation]
    E --> I[Interpretation and limitations]
```

## Key Results

Primary models remain **Linear Regression/F7** and **LDA/F7**, selected on Validation, regardless of Test rankings.

| Model | Feature Set | Final Test Metric | Value |
|---|---|---|---:|
| Linear Regression | F0 | RMSE | 0.131047 |
| Linear Regression | F7 | RMSE | 0.134273 |
| LDA | F0 | Log Loss | 0.626310 |
| LDA | F7 | Log Loss | 0.628417 |
| LDA | F7 | Accuracy | 65.12% |
| LDA | F7 | ROC AUC | 0.6973 |

Lower RMSE/Log Loss is better. **F7 did not outperform F0 within either primary model on Final Testing.** Payroll and position salary shares did not show stable incremental improvement. Roster composition showed small observed improvements in F2, insufficient to establish stable or statistically significant effects. Validation gains did not reliably persist into Testing.

Historical publication vintages are unverified; final rosters are not game-day availability; only one Test season is available; repeated teams/games are dependent. Predictive association is not causality. [Full interpretation and limitations](nba_payroll_roster_project/RESEARCH_REPORT.md).

### Completed Exploratory Extensions

| Fixed comparison | Evaluation cohort | F0 loss | Extended loss |
|---|---|---:|---:|
| Linear Regression + lagged G/F minutes shares | 2024–25, 30 teams | RMSE 0.131047 | RMSE 0.126639 |
| LDA + lagged G/F minutes-share differences | 2024–25, 1,230 games | Log Loss 0.626310 | Log Loss 0.623876 |
| LDA + separate T−60 injury-status counts | 2023–24, 1,198 matched games | Log Loss 0.629470 | Log Loss 0.618340 |
| LDA + separate T−60 injury-status counts | 2024–25, 1,218 matched games | Log Loss 0.626648 | Log Loss 0.622088 |

Salary concentration showed smaller, less consistent incremental value; lagged position minutes and pregame status information showed directionally consistent observed improvements across the two evaluation seasons. These are **exploratory associations**, not causal findings or proven deployment performance. Injury cohorts use their own matched F0; losses from different samples are not directly ranked. Complete salary-weighted availability remains unestimated rather than treating unknown status as available.

The external package's **40 result rows** reproduced primary losses and sample counts in all 40; **39/40** also matched every reported metric. One retention-baseline AUC discrepancy remains. Windows Python 3.14 now reads all eight cached Parquet inputs with pinned pyarrow 26.0.1; no other package versions were changed.

## Documentation

| Resource | Contents |
|---|---|
| [NBA project README](nba_payroll_roster_project/README.md) | Detailed project orientation |
| [Comprehensive research report](nba_payroll_roster_project/RESEARCH_REPORT.md) | 8 chapters and 2 appendices; Traditional Chinese, English terminology and mathematics |
| [Documentation index](nba_payroll_roster_project/docs/INDEX.md) | Essential, supplementary and historical material |
| [Frozen design](nba_payroll_roster_project/docs/publication/experiment_design.md) | Features, chronology and assessment |
| [Mathematical formulations](nba_payroll_roster_project/docs/publication/mathematical_formulations.md) | Integrated theory navigation |
| [Dataset documentation](nba_payroll_roster_project/docs/publication/data_dictionary.md) | Definitions and source limitations |
| [Final results](nba_payroll_roster_project/docs/RESULTS_INDEX.md) | Frozen model/feature comparisons |
| [Figures](nba_payroll_roster_project/docs/publication/figure_inventory.csv) | Original formal PNG/PDF paths |
| [Reproducibility](nba_payroll_roster_project/docs/REPRODUCIBILITY.md) | Environment, verification and replay boundaries |
| [References](nba_payroll_roster_project/docs/publication/references.bib) | Course, textbook, datasets and software |
| [Consolidated results](nba_payroll_roster_project/docs/research_consolidation_20261212_v1/README.md) | Formal and exploratory results, complete metrics and comparison scopes |
| [Complete figure and EDA index](nba_payroll_roster_project/docs/research_consolidation_20261212_v1/FIGURE_AND_EDA_INDEX.md) | 53 entries with source paths, methods and interpretation |
| [Seven-reference verification](nba_payroll_roster_project/docs/research_consolidation_20261212_v1/SEVEN_REFERENCES_VERIFICATION.md) | DOI metadata, reading scope and citation clarifications |
| [Publication review](nba_payroll_roster_project/docs/research_consolidation_20261212_v1/PUBLICATION_REVIEW.md) | Aggregate-only candidate scope and local-only exclusions |

The [original proposal](nba_payroll_roster_project/docs/ASML2026_proposal.pdf) is historical and predates the final prediction design. No final presentation is claimed or linked.

## Repository Structure

```text
ASML_2026/
  README.md
  requirements-nba.txt
  Week3_HW1/                           # Existing coursework
  nba_payroll_roster_project/
    README.md
    RESEARCH_REPORT.md
    *.py                              # Programs kept in place for imports
    nba_payroll_roster_analysis.ipynb  # Historical notebook
    docs/publication/                 # Public metadata and citations
    docs/research_consolidation_20261212_v1/ # Completed research/result/reference index
    results/prediction_phase2_20261206_v3/  # Selected aggregate tables/figures
    results/prediction_phase3_20261207_v2/  # Frozen aggregate tables/figures
    data/                             # Historical tracked data; new datasets local-only
    figures/                          # Historical plots
```

Full local archives also contain workflow documents, source datasets, individual predictions, serialized models and logs; these are outside the new publication allowlist. Programs were not moved into artificial folders that break path dependencies.

The externally supplied follow-up package and raw injury/source caches stay local because redistribution permission has not been established. Only reviewed original documentation, code and aggregate analyses are candidates for a later commit; this consolidation itself performs no commit or push.

## Reproducibility

Recorded environment: Windows CPython 3.14.0, [pinned dependencies](requirements-nba.txt), seed 42, one CPU thread. The historical publication verifier fits no models and targets its original 18-chapter document snapshot:

```powershell
.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project\verify_publication.py
```

The current report has eight chapters; historical documentation-hash and chapter-count checks are version-specific, not a validator for the restructured report. See [Appendix B](nba_payroll_roster_project/RESEARCH_REPORT.md#appendix-b-reproducibility) for current verification boundaries. Source datasets require separate lawful acquisition. Raw/integrated data, row-level predictions, private manifests, models and third-party teaching texts are not added by this release. Full historical replay requires the corresponding local archive; a clean clone is not advertised as a one-command complete reproduction. See the [guide](nba_payroll_roster_project/docs/REPRODUCIBILITY.md).

## References and AI Usage

The study draws on [ASML](https://chtsao.gitlab.io/asml26/posts/), Hastie, Tibshirani and Friedman (2009), and the documented public dataset repositories. OpenAI Codex assisted implementation, checking and writing; the researcher remains responsible for reviewing sources, assumptions and conclusions. AI is not independent empirical evidence. [Full disclosure](nba_payroll_roster_project/README.md#documentation-and-references).
