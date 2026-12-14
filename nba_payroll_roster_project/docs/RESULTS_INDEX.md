# Frozen Research Results

## Final Consolidation and Post-test Extensions

- [Complete Regression metrics](research_consolidation_20261212_v1/complete_regression_results.csv): RMSE, MAE, R-squared, matched baseline and scope.
- [Complete Classification metrics](research_consolidation_20261212_v1/complete_classification_results.csv): Log Loss, Accuracy, AUC, Brier, Precision, Recall and F1.
- [Core feature blocks](research_consolidation_20261212_v1/core_feature_block_results.csv), [interpretation](research_consolidation_20261212_v1/CONSOLIDATED_RESEARCH.md).
- [Figure/EDA index](research_consolidation_20261212_v1/FIGURE_AND_EDA_INDEX.md), [seven verified references](research_consolidation_20261212_v1/SEVEN_REFERENCES_VERIFICATION.md), [external benchmarks](research_consolidation_20261212_v1/EXTERNAL_BENCHMARKS.md).

Original formal and post-test exploratory rows remain separate. Different cohorts, cutoff times or frozen hyperparameters are not pooled into a single leaderboard. Supplied package originals, source data and individual predictions are not redistributed.

## Phase 2 — Training and Validation

- [All 300 candidates](../results/prediction_phase2_20261206_v3/hyperparameter_search_results.csv).
- [Regression](../results/prediction_phase2_20261206_v3/regression_train_val_results.csv), [Classification](../results/prediction_phase2_20261206_v3/classification_train_val_results.csv).
- [Feature comparison](../results/prediction_phase2_20261206_v3/feature_set_comparison.csv), [Frozen configurations](../results/prediction_phase2_20261206_v3/selected_models.json).
- [Validation importance](../results/prediction_phase2_20261206_v3/validation_block_permutation_importance.csv).

## Phase 3 — Final Testing

- [All frozen Regression](../results/prediction_phase3_20261207_v2/final_regression_results.csv), [Classification](../results/prediction_phase3_20261207_v2/final_classification_results.csv).
- [Family representatives](../results/prediction_phase3_20261207_v2/final_model_comparison.csv), [Feature comparison](../results/prediction_phase3_20261207_v2/final_feature_set_comparison.csv).
- [Baseline paired summaries](../results/prediction_phase3_20261207_v2/baseline_comparison.csv), [Generalization gaps](../results/prediction_phase3_20261207_v2/generalization_gap.csv).
- [Sensitivity](../results/prediction_phase3_20261207_v2/sensitivity_results.csv), [Coefficients](../results/prediction_phase3_20261207_v2/final_standardized_coefficients.csv).
- [Exploratory Test importance](../results/prediction_phase3_20261207_v2/final_block_permutation_importance.csv), [Calibration bins](../results/prediction_phase3_20261207_v2/final_calibration_bins.csv).

Primary models remain Linear/F7 and LDA/F7. Test rankings never reselect them. Original Training/Validation and final development/Test use different fit pools; Test-minus-Validation is not a pure same-estimator generalization gap.

## Figures

[Inventory](publication/figure_inventory.csv) provides original PNG/PDF paths, split labels and hashes. [Interpretation](publication/figure_interpretation.md) describes axes, purpose and limits. No figures were regenerated. Individual predictions and source rows remain local; [scope](publication/PUBLICATION_SCOPE.md) and [hashes](publication/artifact_manifest.json) explain the reviewed aggregate-only package.

## Critical Literature and Model Evaluation (2026-12-12)

- [Critical Review: fourteen fields per study](critical_review_20261212_v1/CRITICAL_LITERATURE_REVIEW.md).
- [Comparative Research Matrix](critical_review_20261212_v1/RESEARCH_COMPARISON_MATRIX.md).
- [Model Strengths, Limitations and Frozen Scores](critical_review_20261212_v1/MODEL_STRENGTHS_AND_LIMITATIONS.md).
- [Documentation Amendment / Hash Record](critical_review_20261212_v1/README.md). Original result CSVs and frozen models remain unchanged.

## Experiment C v2 — Frozen Roster Scenario Analysis

- [Integrated report Section 5.7](../RESEARCH_REPORT.md#57-experiment-c--roster-composition-scenario-analysis).
- [Scientific report and public scope](../results/roster_scenario_analysis_20261214_v2/README.md).
- [All abstract scenarios](../results/roster_scenario_analysis_20261214_v2/public_results/aggregate_scenario_results.csv), [Balanced ICE](../results/roster_scenario_analysis_20261214_v2/public_results/average_scenario_responses.csv).
- [15 figure sets and interpretations](../results/roster_scenario_analysis_20261214_v2/FIGURE_INDEX.md), [research handoff](../EXPERIMENT_C_PRESENTATION_HANDOFF.md).
- [Scientific verification](../results/roster_scenario_analysis_20261214_v2/public_results/scientific_verification_summary.json), [publication manifest](../results/roster_scenario_analysis_20261214_v2/publication_manifest.json).

Post-test Exploratory Model-based Scenario Analysis only. v1 is local historical evidence, not a second formal result. Full grids, individual ICE, observed-game predictions, artifacts and private audits are not published.
