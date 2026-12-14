# Experiment C — Frozen Scenario Protocol

## v2 technical correction, recorded before the v2 execution

The v1 implementation counted repeated annual compositions in game rows as separate support locations. This made its B composition LOO P95 exactly zero. v1 is preserved in full; its conservative support-based summaries are superseded, not presented as substantive evidence. v2 uses distinct support vectors (rounded to 12 decimal places solely for floating-point CSV noise) for the diagnostic scaling and LOO threshold, for both composition and full-feature support. No model, predicted value, scenario, feature definition, or tuning parameter is selected using these results. Predictions at identical inputs must match v1 exactly. This correction is not evidence of improved model performance.

v2 reuses the two verified Minutes artifacts created by the necessary original-specification v1 refits. It performs zero additional fits. Across the entire task there are 16 pre-existing formal artifacts reused and two necessary Minutes refits; no new hyperparameter search or Test data fitting occurs. The chronological v1 protocol below is retained, with these explicit implementation corrections taking precedence.

Positioning: **Post-test Exploratory Model-based Scenario Analysis**. This is not a new independent test, causal effect, roster optimizer, or feasible player-transaction simulator.

## Locked inputs and model rules

- Source data: original Phase1 Training/Validation features and labels only; target seasons2021–22/2022–23/2023–24. No Test features/labels are read by the analysis.
- Reuse all seven A/F7 and nine B/F7 Phase3 artifacts after SHA-256/configuration/scaler checks. Original artifacts are read-only. SVM keeps its saved chronological sigmoid calibration.
- Minutes: only existing F0+lagged G/F Minutes specifications. Refit OLS/LDA on the original Development90/3690, median imputation and StandardScaler, no search; serialize only into the new run. These models do **not** control Payroll.
- CPU1, seed42; no installation, GPU or WSL. The original execution preceded this reviewed publication. PNG300dpi and vector PDF are explicitly authorized for this task.

## Reference profiles fixed before predictions

- A reference is the actual Development row nearest the standardized componentwise median of all six F7 inputs; ties use row_id.
- B reference is the actual complete-input Development game nearest the corresponding twelve-dimensional median; no outcomes are used to choose it.
- Budget P25/P50/P75 uses the90 Development Payroll Ratios; hold all other inputs of the same A reference fixed. This is not joint contractual feasibility.
- Historical-performance interaction check similarly sets only previous WP to its Development P25/P50/P75, before any scenario results are viewed; it uses the same actual base row and support diagnostics.
- Team profiles: GSW/PHX/OKC/BOS, latest Development target2023–24 (source2022–23), without mixing seasons. B uses each team's complete-input home game nearest its median in that same latest Development target season.

## Grids and support

- Simplex: increments2%, all G/F/C sum1; add all15-slot integer and half-slot configurations. Continuous and fractional grids are explicitly abstract, not actual rosters.
- Ternary orientation: Guard lower-left, Forward lower-right, Center top; x=F+C/2,y=sqrt(3)C/2.
- Composition support: observed G/F/C ranges; 2D Convex Hull; nearest-neighbor distance after Development scaling, threshold=P95 leave-one-out nearest-neighbor distances.
- Joint support: full frozen-feature vector standardized using a **separate support diagnostic scaler**, same P95 LOO rule. Model preprocessing is never replaced. B also checks home annual six-feature support.
- Main support mask is the intersection of these gates, shared across model families for the same profile. Historical support is descriptive, not a calibrated probability of feasibility.
- All predictions saved, including Extrapolation and Regression outside[0,1]; never clip. Figures gray unsupported points and use actual point colors, no interpolation or smoothing of trees.

## Sensitivity and agreement

- A/B/C/D15-slot scenarios:6/6/3,8/4/3,4/8/3,6/4/5; add6.5/5.5/3 and5.5/6.5/3 mixed-position examples.
- ICE paths: F→G, C→G, C→F, delta in[-.15,.15] by.01. Valid simplex and support gates required for visible curves.
- Main comparable contrast is+5 percentage points; record changing support counts. Balanced average uses only reference profiles supported throughout[-.05,.05]; undefined averages remain NA.
- A ICE uses all90 Development rows; B uses one complete-input game per home team and season selected by seed42 (90 rows), not by outcomes.
- OLS analytical raw-scale differences must agree with Pipeline differences within1e-10. SVM always predicts calibrated probability.
- Agreement: same profile/common mask; Spearman undefined for constant predictions stays NA. Across-model spread is not a confidence interval.
- Minutes: hold original Unknown share fixed; ternary q is normalized G/F/C conditional on non-Unknown mass, raw inputs=(1-U)q. Compare with roster only under shared-profile/accepted support; configurations differ, so not pure Feature Effect.

All choices above are fixed without viewing new scenario predictions. No adjustment is permitted just to obtain stronger findings or more supported areas.
