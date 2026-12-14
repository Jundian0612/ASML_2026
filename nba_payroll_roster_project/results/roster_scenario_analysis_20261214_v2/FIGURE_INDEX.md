# Experiment C v2 — Figure Index

15 reviewed figure sets, each with a 300 dpi PNG and vector PDF. All are Post-test Exploratory Model-based Scenario Analysis, not causal effects or new confirmatory evaluations. Exact pointwise grids and individual ICE are retained locally; linked CSVs are aggregate summaries, not complete reconstruction of all plotted points.

## ternary_linear_regression — Linear Regression Roster Composition Response

[PNG](figure_label_review/figures/ternary_linear_regression.png) · [PDF](figure_label_review/figures/ternary_linear_regression.pdf)

- **Question:** Compare legal G/F/C compositions
- **Fixed:** Actual Development reference: historical WP, Payroll Ratio, position salary shares
- **Changed:** G/F/C roster proportions
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 在共同支持的 192 點中，OLS 為 43.3359%–56.6168%；F→G +5 pp 使模型 WP 增加 1.930291 pp。這是固定模型反應，不是因果效果。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## ternary_random_forest — Random Forest Regressor Roster Composition Response

[PNG](figure_label_review/figures/ternary_random_forest.png) · [PDF](figure_label_review/figures/ternary_random_forest.pdf)

- **Question:** Compare legal G/F/C compositions
- **Fixed:** Actual Development reference: historical WP, Payroll Ratio, position salary shares
- **Changed:** G/F/C roster proportions
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 同一 192 點中，RF 為 48.3321%–50.5522%，平台與葉節點跳躍保留；A/B 分別 50.2535%／50.5522%，反應小於 OLS。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## ternary_xgboost — XGBoost Regressor Roster Composition Response

[PNG](figure_label_review/figures/ternary_xgboost.png) · [PDF](figure_label_review/figures/ternary_xgboost.pdf)

- **Question:** Compare legal G/F/C compositions
- **Fixed:** Actual Development reference: historical WP, Payroll Ratio, position salary shares
- **Changed:** G/F/C roster proportions
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 同一 192 點中，XGBoost 為 49.1289%–49.2342%；A/B 同為 49.2342%。depth=1 的既有設定對這些位置配置反應很弱。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## ternary_regression_comparison — Regression Ternary Comparison

[PNG](figure_label_review/figures/ternary_regression_comparison.png) · [PDF](figure_label_review/figures/ternary_regression_comparison.pdf)

- **Question:** Compare three frozen F7 responses
- **Fixed:** Same actual reference and support mask
- **Changed:** G/F/C composition
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 同 Reference、支持 Mask 與色階下，OLS/RF/XGBoost 的支持域內範圍分別為 13.2809／2.2200／0.10525 pp；反應幅度不同，不存在一致的真實最佳陣容結論。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## ternary_prediction_difference — Regression Ternary Comparison

[PNG](figure_label_review/figures/ternary_prediction_difference.png) · [PDF](figure_label_review/figures/ternary_prediction_difference.pdf)

- **Question:** Compare three frozen F7 responses
- **Fixed:** Same actual reference and support mask
- **Changed:** G/F/C composition
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 顏色為相對各模型自身原配置的預測變化 pp，0 為中心。OLS 比 RF/XGBoost 更敏感；正值不是經驗證的勝場改善。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## ternary_budget_comparison — Budget by Roster Composition

[PNG](figure_label_review/figures/ternary_budget_comparison.png) · [PDF](figure_label_review/figures/ternary_budget_comparison.pdf)

- **Question:** Check budget interaction
- **Fixed:** Same reference historical WP and salary shares
- **Changed:** Payroll P25/P50/P75 and legal roster shares
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** P25/P50/P75 Payroll Ratio=0.863291/1.021448/1.098683。OLS 的 B−A 均 +5.147444 pp，RF 為 +0.451995/+0.298636/+0.298636 pp，XGBoost 均為 0；支持域差異不等於因果互動。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## ternary_classification_comparison — Home Roster Composition and Win Probability

[PNG](figure_label_review/figures/ternary_classification_comparison.png) · [PDF](figure_label_review/figures/ternary_classification_comparison.pdf)

- **Question:** Change only home roster composition
- **Fixed:** Same actual game, opponent roster, history and salary features
- **Changed:** Home G/F/C, rebuilding home-away differences
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 固定 2022-10-24 MIA–TOR 的其他資訊。174 支持點中 Logistic/LDA 的範圍約 7.3575/7.4641 pp，RF/XGB 約 2.9784/0.8250 pp；A 支持，B/C/D 不支持。此輸出是單場 Home Win Probability。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## ternary_minutes_conditional — Conditional Minutes Ternary

[PNG](figure_label_review/figures/ternary_minutes_conditional.png) · [PDF](figure_label_review/figures/ternary_minutes_conditional.pdf)

- **Question:** Explore minute composition without dropping Unknown
- **Fixed:** Own actual reference and Unknown share
- **Changed:** Conditional G/F/C minutes
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** Unknown 維持原 Reference 份額；原始 G/F/C 分量回乘 1−U。Minutes 模型不含 Payroll，不能與 F7 敏感度差異直接解釋為純 Feature Effect。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [roster_vs_minutes_summary.csv](public_results/roster_vs_minutes_summary.csv), [scientific_verification_summary.json](public_results/scientific_verification_summary.json)

## regression_scenario_comparison — Scenario A-D Comparison

[PNG](figures/regression_scenario_comparison.png) · [PDF](figures/regression_scenario_comparison.pdf)

- **Question:** Compare all frozen F7 model predictions
- **Fixed:** Same actual reference per task
- **Changed:** A/B/C/D legal composition
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 7 個 F7 家族完整保留；主模型 OLS 的 A/B/C/D=48.4576/53.6050/43.3101/51.7171%。C/D 外插；XGB 的 A/B/D 相同。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## classification_scenario_comparison — Scenario A-D Comparison

[PNG](figures/classification_scenario_comparison.png) · [PDF](figures/classification_scenario_comparison.pdf)

- **Question:** Compare all frozen F7 model predictions
- **Fixed:** Same actual reference per task
- **Changed:** A/B/C/D legal composition
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 9 個 F7 家族完整保留；LDA 的 A/B/C/D=60.2560/63.9402/56.4518/62.9031%。只有 A 通過全部支持；SVM 使用原有校準機率。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## roster_composition_ice — Compositional ICE

[PNG](figures/roster_composition_ice.png) · [PDF](figures/roster_composition_ice.pdf)

- **Question:** Inspect heterogeneous profiles on three sum-preserving paths
- **Fixed:** Each Development reference retains its other inputs
- **Changed:** F→G, C→G, C→F
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 固定 ±5 pp 平衡 cohort 的 F→G：OLS/RF/XGB 平均 +1.930291/+0.303701/+0.025882 pp（N=61）；個別樹反應可能為 0 或異方向，沒有平滑。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [average_scenario_responses.csv](public_results/average_scenario_responses.csv)

## classification_composition_ice — Compositional ICE

[PNG](figures/classification_composition_ice.png) · [PDF](figures/classification_composition_ice.pdf)

- **Question:** Inspect heterogeneous profiles on three sum-preserving paths
- **Fixed:** Each Development reference retains its other inputs
- **Changed:** F→G, C→G, C→F
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 同一路徑、平衡 cohort N=61，Logistic/LDA/RF/XGB 的 F→G 平均 +1.291867/+1.312133/+0.386599/+0.134418 pp，非新 Test 指標。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [average_scenario_responses.csv](public_results/average_scenario_responses.csv)

## team_specific_sensitivity — Team-specific Scenario Sensitivity

[PNG](figures/team_specific_sensitivity.png) · [PDF](figures/team_specific_sensitivity.pdf)

- **Question:** Compare actual teams under identical replacement
- **Fixed:** Each source2022–23 team historical WP, payroll and salary shares
- **Changed:** Forward to Guard, Center fixed
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** GSW/PHX/OKC/BOS 均 Source 2022–23；B 配置相對自身原配置的 OLS 變化為 +4.321679/+4.005306/+4.435567/+6.403935 pp，反映起點不同而非 OLS 斜率不同。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [aggregate_scenario_results.csv](public_results/aggregate_scenario_results.csv), [prediction_ranges.csv](public_results/prediction_ranges.csv), [aggregate_support_summary.csv](public_results/aggregate_support_summary.csv)

## roster_vs_minutes_comparison — Roster versus Minutes Sensitivity

[PNG](figures/roster_vs_minutes_comparison.png) · [PDF](figures/roster_vs_minutes_comparison.pdf)

- **Question:** Compare +5pp path responses
- **Fixed:** Common actual profiles; minute Unknown fixed
- **Changed:** Three composition-preserving paths
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 同 Profile 支持交集的 F→G：A Roster/Minutes=+1.930291/+1.753967 pp（N=65）；B=+1.304382/+1.253459 pp（N=67）。不同規格與條件化分母需保留。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [roster_vs_minutes_summary.csv](public_results/roster_vs_minutes_summary.csv)

## prediction_difference_distribution — Prediction Difference Distribution

[PNG](figures/prediction_difference_distribution.png) · [PDF](figures/prediction_difference_distribution.pdf)

- **Question:** Show variation over actual profiles
- **Fixed:** Each Development row, supported path only
- **Changed:** +5pp in three paths
- **Color:** Actual pipeline predictions; no interpolation. A=next-season WP, B=home win probability; differences=percentage points. Gray=unsupported, not low performance.
- **Actual observation:** 實際 +5 pp Profile 反應的分布顯示 OLS 固定斜率與樹模型的 0 平台／異質性；分布不是取樣誤差、Confidence Interval 或干預效果。
- **Scope:** Frozen-model conditional sensitivity at the stated profile and support gates; no causal/optimal-roster claim.
- **Limits:** Model-based response; not causal; gray denotes unsupported inputs.
- **Aggregate sources:** [average_scenario_responses.csv](public_results/average_scenario_responses.csv)
