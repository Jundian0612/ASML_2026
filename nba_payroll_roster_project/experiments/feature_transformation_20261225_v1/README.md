# Feature Transformation and Learning Curve Analysis

Completed **Post-test Exploratory** experiment, 2026-12-25. Publication review: 2026-12-30. The formal A/B models and Experiment C v2 are unchanged. The inspected 2024–25 season is not a new independent confirmatory Test.

## Research Question and Design

Do limited nonlinear payroll/roster transformations add value beyond original F7 and historical performance? T0 retains F7; T1 adds log payroll; T2 adds five squares; T3 adds eight interactions; T4 combines T2/T3; T5 adds all continuous second-order monomials. A has 6/7/11/14/19/27 columns; B has 12/13/17/20/25/67. B T1–T4 transform each team before differencing; T5 transforms the original continuous model inputs and leaves the two binary flags unchanged.

Frozen hyperparameters and equal-budget limited tuning are separate comparisons. Selection uses Validation only; chronological SVM calibration and fit-only preprocessing are retained. No fits, tuning or new data collection were performed for publication.

## Results and Interpretation

| Same-stage model | Validation-selected transformation | T0 Test loss | Selected Test loss |
|---|---|---:|---:|
| Frozen OLS / RMSE | T1 | 0.134273 | 0.133122 |
| Frozen Logistic / Log Loss | T1 | 0.628584 | 0.627791 |
| Frozen LDA / Log Loss | T1 | 0.628417 | 0.628042 |
| Tuned LDA / Log Loss | T2 | 0.627820 | 0.627179 |

Limited transformations modestly help some simple models, but do not establish stable financial/roster increments over F0 (OLS RMSE 0.131047; LDA Log Loss 0.626310). OLS/T5 Train/Validation/Test RMSE 0.078593/0.180174/0.145450 signals overfitting. Ridge partly mitigates it; polynomial expansion is not universally harmful. Learning curves confound training size and period and do not prove that small N explains complex-model performance.

## Public Research Package

- [Full experiment report](FEATURE_TRANSFORMATION_REPORT.md) and [RQ answers](RQ_ANSWERS.md).
- [Feature definitions](configs/feature_definitions.json), [predeclared protocol/grids](configs/predeclared_protocol.json), [frozen selected settings](publication/selected_configurations.json).
- [All 320 aggregate results](results/all_selected_train_validation_test_results.csv), [same-model differences](results/same_model_transformation_comparison.csv), [Validation selections](results/validation_selected_model_comparison.csv).
- [Historical controls](results/historical_baseline_control.csv), [learning curves](results/learning_curves.csv), [diagnostics](results/diagnostics/feature_diagnostics.csv).
- [Fourteen-figure index](figures/figure_index.csv), [T0 initial reproduction](results/t0_initial_reproduction.csv), [T0 final reproduction](results/t0_final_reproduction.csv).
- [Warning record](publication/model_warning_summary.csv), [scientific verification summary](publication/scientific_verification_summary.json), [public SHA-256 manifest](publication/publication_manifest.json).

The 276 tuned-candidate rows include one nonconverged Lasso/T5 candidate, excluded from selection; it is not hidden. All 320 selected/control rows have final results. Loss improvement signs depend on the table: `extended - baseline` is negative when better; `baseline - extended` is positive when better. Never combine these without conversion.

## Verification and Full Replay

From repository root, in the pinned Windows environment:

```powershell
.\.venv-nba\Scripts\python.exe -X utf8 -B nba_payroll_roster_project/experiments/feature_transformation_20261225_v1/scripts/test_features.py
.\.venv-nba\Scripts\python.exe -X utf8 -B nba_payroll_roster_project/scripts/verify_public_release.py
```

The first command runs six synthetic feature tests, not NBA model training. The second checks the current public package without fits or downloads. [Replay guide](../../docs/REPRODUCIBILITY.md).

Original eight scripts are retained without changes. `run_experiment.py` refuses an existing run; a lawful replay requires a new version directory at the same depth and original local split/configuration inputs. Original verifiers check historical execution seals and local archives, including the then-unchanged Git index; they are not current-documentation validators. Do not bypass those checks to claim exact reproduction.

Row-level predictions, response-grid rows, private logs, models, original machine manifests and local workflow configurations are not redistributed. The original scientific CSVs and PNGs are unchanged; only narrative links and publication metadata are adapted. The public manifest is a separate release seal, not a replacement for original execution evidence.
