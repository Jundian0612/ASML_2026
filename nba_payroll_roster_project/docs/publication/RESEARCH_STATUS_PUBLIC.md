# Public Research Status

Updated 2026-12-07. Dataset development, model training/tuning/selection and final evaluation are complete. Documentation consolidation does not reopen model development.

1. Phase 1: prepared lagged datasets, feature availability audit and temporal splits.
2. Phase 2: evaluated300 finite candidates, selected132 model-by-feature configurations; primary Linear/F7 and LDA/F7.
3. Phase 3: refit frozen specifications on development data, evaluated2024–25 once within the frozen workflow; no Test reselection. Earlier descriptive work had seen Test-season outcomes, so not a pristine prospective holdout.
4. Phase 4: consolidated verified results, theory, citations and figure inventory.
5. Documentation release:18-chapter report, English repository/project navigation, public metadata and aggregate results. No new model, prediction, tuning, slide deck or oral script.

Both primary F7 models failed to improve on same-model F0 in Final Testing. Payroll and salary-share gains were not stable; F2 roster showed small observed improvements only. Interpretation remains retrospective out-of-sample, not causal or proven live deployment. [Report](../../RESEARCH_REPORT.md), [results](../RESULTS_INDEX.md), [reproduction](../REPRODUCIBILITY.md).

Publication cleanup: the current root README has no Overleaf link and explicitly identifies the official Springer textbook. The root textbook PDF is removed from the current file tree; three legacy metadata files use relative paths. Original metadata remain in a local-only archive. No model results changed; older Git versions are not rewritten.
