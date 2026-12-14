# Experiment C v2 — Public Aggregate Data Dictionary

| Field / File | Meaning and restrictions |
|---|---|
| task | A: next-season winning percentage; B: home-win probability, not season WP. |
| profile_id | Actual Development reference, fixed Payroll/History quantile, or same-source team reference. |
| scenario_id | Reference/A/B/C/D/E/F; abstract compositions, not actual signed rosters. |
| g,f,c | Nonnegative fractional roster shares summing to 1. |
| prediction | Actual frozen-pipeline output; A unclipped, B probability with saved calibration where applicable. |
| difference / difference_pp | Scenario minus own model/profile reference; pp=100*difference. Positive means a higher model output, not loss improvement or causal benefit. |
| supported / extrapolation | Intersection of simplex, observed ranges, convex hull, composition NN and full-feature NN; B adds home annual joint support. |
| leaf_change_fraction | Fraction of trees/leaves changing relative to that same original reference; not importance. |
| knn_changed_fraction | 1 minus neighbor overlap divided by k. |
| delta | Composition-preserving replacement; conditional non-Unknown share for Minutes. |
| balanced_mean_difference_pp | Mean over a fixed cohort supported throughout [-.05,.05]; outside this interval NA. |
| available_profile_mean_difference_pp | Mean among supported profiles at that particular delta; changing N can change composition. |
| balanced_cohort_n / supported_n | Fixed-cohort N / supported N at that point; these are Development reference counts, not new Test samples. |
| mean_unknown_share | Preserved Unknown Minutes share; raw G/F/C=(1-U)*conditional G/F/C. |
| spearman | Same profile and common supported grid rank correlation; constant model outputs NA. |
| prediction spread | Across-model disagreement, not a confidence interval. |
| aggregate_scenario_results.csv | 854 abstract model/profile/scenario evaluations, no row IDs, dates, game IDs, observed outcomes or per-game Test predictions. |
| annual_reference_profile_summary.csv | Selected annual team reference summaries; payroll is known final-roster salary reference subtotal, not Cap/Cash. |
| average_scenario_responses.csv | Aggregate ICE means and support counts, not individual curves. |
| aggregate_support_summary.csv | Gate counts by task/profile; not every grid point. |
| frozen_model_configurations.json | Original F7 hyperparameters/feature order, fit/calibration N and artifact hashes; no model binaries. |
| scientific_verification_summary.json | Public scientific verification facts; private working records are not included. |

Unknown salaries are not filled with zero. Source snapshot vintage, final-roster membership, cohort composition and rights limitations remain. Do not infer feasibility, causality, uncertainty intervals or new held-out performance from these model outputs.
