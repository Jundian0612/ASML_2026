# Experiment C v2 — Roster Composition Scenario Analysis

**Post-test Exploratory Model-based Scenario Analysis.** Adopted research version: v2. The original A/B primary models and results remain frozen. These scenarios are not causal interventions, new confirmatory tests, optimal rosters, or feasible NBA transactions.

## Research and results

- [Complete scientific report](ROSTER_SCENARIO_ANALYSIS.md)
- [Scenario protocol and v1-to-v2 correction](EXPERIMENT_C_PROTOCOL.md)
- [Figure index](FIGURE_INDEX.md), [CSV index](figure_index.csv)
- [Research handoff and verified findings](../../EXPERIMENT_C_PRESENTATION_HANDOFF.md)
- [Scenario definitions](public_results/scenario_definitions.csv), [all abstract scenario evaluations](public_results/aggregate_scenario_results.csv)
- [Balanced ICE responses](public_results/average_scenario_responses.csv), [linear effects](public_results/linear_replacement_effects.csv)
- [Budget quantiles](public_results/budget_quantiles.csv), [budget/history interaction diagnostics](public_results/fixed_feature_interaction_diagnostics.csv)
- [Roster versus Minutes](public_results/roster_vs_minutes_summary.csv), [references](public_results/annual_reference_profile_summary.csv)
- [Prediction ranges](public_results/prediction_ranges.csv), [support summary](public_results/aggregate_support_summary.csv)
- [Model agreement](public_results/model_agreement.csv), [model spread](public_results/model_prediction_spread.csv)
- [Frozen configurations](public_results/frozen_model_configurations.json), [scientific checks](public_results/scientific_verification_summary.json)
- [Dictionary](DATA_DICTIONARY.md), [publication hashes and versions](publication_manifest.json)

## Correction and interpretation

v1 incorrectly treated repeated annual compositions in game rows as distinct support locations, giving a zero composition LOO distance threshold for B. v2 estimates the diagnostic scaling and P95 leave-one-out thresholds on distinct support vectors, rounded to 12 decimal places only for floating-point noise. The simplex/range/hull/full-feature gates remain explicit. Paired scenario, grid, roster ICE and Minutes ICE predictions match v1 exactly (maximum absolute difference 0); only support flags and support-restricted summaries/plots change. v1 remains local and is not a second formal result.

OLS responds much more strongly than RF/XGBoost under the same F7 reference. In the main reference, regression A/B are supported; C/D are extrapolation. Classification only supports A. Gray areas do not mean low win probability. Minutes retain Unknown mass and do not control Payroll. Model disagreement is not a confidence interval.

## Reproducibility and public scope

Windows Python 3.14.0, the existing environment in the root dependency pin, CPU single thread and seed 42. The 16 formal models were reused; only two previously unsaved original F0+Minutes models needed Development-only refits. v2 reused those two. No fitting or experiment is performed for this publication.

Run the self-contained protocol tests from the repository root:

```powershell
./.venv-nba/Scripts/python.exe -X utf8 -B nba_payroll_roster_project/results/roster_scenario_analysis_20261214_v2/scripts/test_protocol.py
./.venv-nba/Scripts/python.exe -X utf8 -B nba_payroll_roster_project/results/roster_scenario_analysis_20261214_v2/scripts/verify_publication.py
```

`scripts/common.py`, `model_reuse_refit.py`, `scenario_analysis.py`, `ice_analysis.py`, `ternary_plots.py`, `ice_plots.py`, `research_documentation.py`, `run_experiment_c.py`, `verify_experiment_c.py` and `refine_figure_labels.py` preserve the original scientific implementation. The full driver/verifier requires local original Phase1 split files, Phase2 configurations, Phase3 artifacts and manifests, exact minute source table and verified historical Minutes artifacts. The historical Minutes artifact path refers to local v1, not published v1 results. Original reports produced by that driver contain local-only source links; they are not publication-ready without the reviewed scope here. Use a new run ID for any historical replay; never overwrite a completed directory. This is not a clean-clone one-command reproduction claim.

Only aggregate/abstract scenario results, own code and selected derived figures are distributed. Original rows, observed per-game predictions, individual ICE, full grids, artifacts, caches and private audits remain local. Public summaries do not reconstruct every plotted grid value. Input ownership and source terms remain applicable; no new license to original datasets is granted. No presentation or oral script is created.

## Current Documentation Verification

The scenario v2 predictions, support-threshold correction and scientific aggregates are unchanged. Original publication hashes describe the original document snapshot; later report/navigation changes have a separate [current release manifest](../../experiments/feature_transformation_20261225_v1/publication/publication_manifest.json). Use the [current public-artifact verifier](../../scripts/verify_public_release.py) for current hashes, without model fitting. The original verifier and execution seals remain historical, not silently rewritten.
