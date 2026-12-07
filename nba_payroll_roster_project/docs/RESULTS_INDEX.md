# Frozen Research Results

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
