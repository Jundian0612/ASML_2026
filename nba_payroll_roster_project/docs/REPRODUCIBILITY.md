# Reproducibility Guide

## Verification versus Full Replay

**Public artifact verification** checks published SHA-256, links, frozen score identities and metric arithmetic without fitting. **Full historical replay** also needs separately obtained inputs and the original local integrity archive, which are not redistributed. Clean-clone one-command full replay is not claimed. A hash identifies bytes; it neither grants a license nor proves historical availability or statistical validity.

## Recorded Environment

Windows CPython 3.14.0; [requirements](../../requirements-nba.txt); seed42. Core versions: numpy2.3.5, pandas2.3.3, scipy1.16.3, scikit-learn1.7.2, statsmodels0.14.6, matplotlib3.10.7, seaborn0.13.2, xgboost3.4.1. The venv is not committed. Below is optional reader setup, not performed for this release; run from Repository root:

```powershell
py -3.14 -m venv .venv-nba
.\.venv-nba\Scripts\python.exe -m pip install -r requirements-nba.txt
.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project/scripts/verify_public_release.py
```

The verifier makes no network request, model fit or new prediction. Numerical processes set OMP/OpenBLAS/MKL/NUMEXPR threads=1 before imports. Original RF/XGB use n_jobs1; XGB uses CPU/hist. No global settings are changed. Fixed seeds do not guarantee cross-platform bitwise identity.

## Lawful Source Acquisition

Obtain data directly from [NBA Data](https://github.com/llimllib/nba_data/) and [NBA Salary Prediction](https://github.com/edwinjeon/NBA-Salary-Prediction). Check source terms yourself before downloading or redistributing; public access alone is not permission. [Dataset Manifest](publication/dataset_manifest.json) records source trees and original output hashes. A code Git tree does not freeze an external raw endpoint; provider retrieval date is not historical publication date.

[download_existing_nba_datasets.py](../download_existing_nba_datasets.py) documents original published-artifact acquisition (`--discover`, `--curated`, `--a-raw`), not per-player crawling. Do not run it merely to view this report. Sources were stored in `data/datasets/public_dataset_20261206_v1/sources/`; integration used `course_research_20261206_v6`. [Integration source](../build_public_nba_research_dataset.py) records normalized/alias unique joins, position weights, Regular Season filtering and checks. Its filename does not grant publication rights. The public package does not include all acquisition/legacy alias-support inputs; inspect imports and fixed paths before replication.

## Feature Construction

[Phase 1 source](../prepare_prediction_stage1.py) constructs team-ID keyed `t -> t+1` joins and strict previous-date histories. [Features](publication/feature_sets.json), [availability](publication/feature_availability_audit.csv) and [splits](publication/dataset_split_summary.csv) document schema. Training A60/B2460, Validation A30/B1230, Test A30/B1230. Salary remains unknown; only model-matrix NA receives fit-only median; G/F are included and C omitted. No current/future outcome or target-season final roster/payroll/standings is a predictor.

## Historical Execution — Local Archive Required

These real script arguments explain the original workflow; **they are not instructions to rerun the completed study**. Identical source data, private workflow inputs, original manifests and archived models are prerequisites. New output names must not exist:

```powershell
.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project\run_prediction_phase2.py --run-id NEW_REPLICATION_PHASE2
.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project\run_prediction_phase3.py --run-id NEW_REPLICATION_PHASE3
```

Phase 2 reads fixed `prediction_stage1_20261206_v2`; Phase 3 pre-audits fixed `prediction_phase2_20261206_v3`. A new run ID does **not** automatically rewire downstream inputs. Checks include original source/document/model hashes. Aggregate-only public directories are deliberately insufficient for that pre-audit. Do not disable checks to claim original replay; changed inputs or paths require a separately documented replication, not a new independent Test.

Phase 2 base SVM/imputer/scaler fit 2021–22; calibration2022–23; Validation2023–24. Phase 3 general refit A90/B3690; SVM base first two target seasons, calibration2023–24. Test model/preprocessing/threshold stay fixed; earlier completed Test outcomes may update pregame history state only.

## Outputs and Check Scope

Phase 2 saves 300 candidate scores,132 frozen configurations, models and diagnostics. Phase 3 saves all frozen metrics, predictions, fitted models, sensitivities, fit audits and manifests. [Results Index](RESULTS_INDEX.md) lists only reviewed aggregate tables and formal figures selected for publication; individual rows/models/private logs remain local.

Documentation assembly verified original Phase1/2/3 output hashes32/207/216. Earlier saved-prediction checking recomputed3,592 metric values without training. Public checks cover available artifacts only and cannot recompute all prediction-based metrics without the intentionally withheld individual predictions.

[Artifact Manifest](publication/artifact_manifest.json) hashes unchanged original public artifacts. [Publication Manifest](publication/publication_manifest.json) inventories reviewed release files and check scope. Public metadata are separate derivatives, not modifications of original scientific manifests.

## Current Release and Version-specific Seals

[Feature Transformation](../experiments/feature_transformation_20261225_v1/README.md) publishes its eight original scripts, two scientific configuration files, frozen selected configurations, aggregate CSVs and 14 PNGs. [Current public manifest](../experiments/feature_transformation_20261225_v1/publication/publication_manifest.json) seals reviewed release bytes and unchanged formal/scenario scientific artifacts. The public verifier uses only the standard library and does not fit models or require withheld inputs. Feature unit tests require the pinned numerical environment and use synthetic data only.

Earlier publication manifests describe earlier document snapshots. Their original hashes remain historical evidence; updated README/report bytes are deliberately sealed separately. In particular, the original transformation completed-run verifier includes private preservation/index checks and is not expected to validate a later authorized publication index. The new verifier does not relax or overwrite those historical checks.

Full replay requires lawful source access, original prediction splits, saved model/configuration archive and exact dependency versions. Original scripts retain their input/output paths; do not run an existing output directory or silently change locked downstream dependencies. No clean-clone full replay is claimed. Private source/integrated rows, local logs, workflow rules, predictions and models are excluded. The nine legacy raw/processed CSV files are retained locally but removed from the current Git tree because redistribution permission is not established; older Git history is not rewritten. Public dictionaries/manifests and source links preserve provenance.
