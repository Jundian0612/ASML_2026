# Experiment C — Research Evidence and Figure Handoff

本文件僅整理研究結果與來源索引，不是投影片、簡報章節或口頭講稿。

## Research Question and Scope

固定已凍結模型、歷史表現、Payroll Ratio、Position Salary Shares 與其他輸入，改變 G/F/C 配置，預測值如何反應？採用 v2，定位 **Post-test Exploratory Model-based Scenario Analysis**。不是新的 Confirmatory Testing、Causal Effect、實際交易可行性或真實最佳陣容。原正式 A/B 主模型與結果不變。

## Scenarios and Actual Predictions

A=6/6/3，B=8/4/3，C=4/8/3，D=6/4/5，均除以15；E/F=6.5/5.5/3與5.5/6.5/3，沿用 fractional position allocation。G+F+C=1，不能單獨增加 Guard 卻固定另外兩者。

百分比表：`*` 表示 Extrapolation。A 的 Reference 為 Pacers Source2020–21；B 固定2022-10-24 MIA–TOR之其他資訊。這兩項 Target 不同，不能混稱季勝率。

### Next-season Winning Percentage

| model | A | B | C | D |
|---|---|---|---|---|
| Linear Regression | 48.457579 | 53.605023 | 43.310135 * | 51.717111 * |
| Random Forest Regressor | 50.253522 | 50.552158 | 48.332141 * | 50.418354 * |
| XGBoost Regressor | 49.234182 | 49.234182 | 49.128932 * | 49.234182 * |

### Home Win Probability

| model | A | B | C | D |
|---|---|---|---|---|
| LDA | 60.255992 | 63.940162 * | 56.451778 * | 62.903106 * |
| Logistic Regression | 60.070276 | 63.698239 * | 56.328321 * | 62.593106 * |
| Random Forest Classifier | 59.348670 | 59.913638 * | 56.854163 * | 59.666006 * |
| XGBoost Classifier | 57.567072 | 57.567072 * | 56.742078 * | 57.567072 * |

## Budget-level Findings

Development Payroll Ratio P25/P50/P75=0.863291/1.021448/1.098683。固定其餘同一 Reference：OLS 的 B−A 均 +5.147444 pp；RF 約 +0.451995/+0.298636/+0.298636 pp；XGBoost 均 0。OLS 沒有 Budget×Roster interaction；depth1 XGBoost 為 stump 加法結構。這些不是因果 Budget 效果，也不保證能簽入實際球員。

## ICE and Sensitivity — Actual Values

以下均為 +5 pp 組成替換，輸出為模型預測變化 pp。Balanced cohort 在整段 ±5 pp 皆支持，與只在終點支持的 N 分開。

| task | model | path | supported_n | balanced_cohort_n | balanced_mean_difference_pp |
|---|---|---|---|---|---|
| A | Linear Regression | Forward to Guard | 75 | 61 | 1.930291 |
| A | Linear Regression | Center to Guard | 70 | 63 | 0.707967 |
| A | Linear Regression | Center to Forward | 68 | 61 | -1.222325 |
| A | Random Forest Regressor | Forward to Guard | 75 | 61 | 0.303701 |
| A | Random Forest Regressor | Center to Guard | 70 | 63 | 0.156805 |
| A | Random Forest Regressor | Center to Forward | 68 | 61 | -0.155251 |
| A | XGBoost Regressor | Forward to Guard | 75 | 61 | 0.025882 |
| A | XGBoost Regressor | Center to Guard | 70 | 63 | 0.000000 |
| A | XGBoost Regressor | Center to Forward | 68 | 61 | -0.034509 |
| B | Logistic Regression | Forward to Guard | 75 | 61 | 1.291867 |
| B | Logistic Regression | Center to Guard | 70 | 63 | 0.398969 |
| B | Logistic Regression | Center to Forward | 68 | 61 | -0.894542 |
| B | LDA | Forward to Guard | 75 | 61 | 1.312133 |
| B | LDA | Center to Guard | 70 | 63 | 0.374811 |
| B | LDA | Center to Forward | 68 | 61 | -0.939098 |
| B | Random Forest Classifier | Forward to Guard | 75 | 61 | 0.386599 |
| B | Random Forest Classifier | Center to Guard | 70 | 63 | 0.104472 |
| B | Random Forest Classifier | Center to Forward | 68 | 61 | -0.292234 |
| B | XGBoost Classifier | Forward to Guard | 75 | 61 | 0.134418 |
| B | XGBoost Classifier | Center to Guard | 70 | 63 | 0.010354 |
| B | XGBoost Classifier | Center to Forward | 68 | 61 | -0.096111 |

OLS 原尺度 Guard=0.141593346748、Forward=−0.244464928747；解析式與 Pipeline 最大差 9.0205621e−17。F→G 的斜率是兩係數相減，不是僅讀 Guard 的係數。

## Roster versus Minutes

Matched +5pp F→G：A Roster/Minutes=+1.930291/+1.753967pp（N65），B=+1.304382/+1.253459pp（N67）。Minutes保留Unknown，conditional q轉回raw=(1−U)q。Minutes不含Payroll，規格與分母不同，不是純Feature Effect或預測性能比較。

## Contributions and Limits

Feature Ablation問加入Features是否降低樣本外Loss；Scenario問固定估計器後輸入改變的反應。OLS/RF/XGB反應幅度不同；部分平均方向相同不代表每個Profile同方向或共同最佳陣容。Regression Reference A/B支持、C/D外插；Classification只有A支持。Gray不是低勝率，Spread不是CI，無可靠因果或最適化結論。年度薪資口徑、Unknown、vintage、membership、球員能力及交互作用未完整識別。

## Version Correction

v1重複逐場年度配置使Composition LOO P95=0。v2對不同支持向量估Diagnostic Scaler與門檻，12位小數只處理浮點噪音。全部配對Scenario/Grid/Roster ICE/Minutes ICE預測與差值完全一致，最大差0；只有支持域與摘要訂正。v1僅保留本機，非第二套正式成果。

## Figure and CSV Sources

- [Full scientific report](results/roster_scenario_analysis_20261214_v2/ROSTER_SCENARIO_ANALYSIS.md), [all 15 figures and interpretations](results/roster_scenario_analysis_20261214_v2/FIGURE_INDEX.md), [machine-readable index](results/roster_scenario_analysis_20261214_v2/figure_index.csv).
- **ternary_linear_regression:** [PNG](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_linear_regression.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_linear_regression.pdf) — 在共同支持的 192 點中，OLS 為 43.3359%–56.6168%；F→G +5 pp 使模型 WP 增加 1.930291 pp。這是固定模型反應，不是因果效果。
- **ternary_random_forest:** [PNG](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_random_forest.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_random_forest.pdf) — 同一 192 點中，RF 為 48.3321%–50.5522%，平台與葉節點跳躍保留；A/B 分別 50.2535%／50.5522%，反應小於 OLS。
- **ternary_xgboost:** [PNG](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_xgboost.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_xgboost.pdf) — 同一 192 點中，XGBoost 為 49.1289%–49.2342%；A/B 同為 49.2342%。depth=1 的既有設定對這些位置配置反應很弱。
- **ternary_regression_comparison:** [PNG](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_regression_comparison.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_regression_comparison.pdf) — 同 Reference、支持 Mask 與色階下，OLS/RF/XGBoost 的支持域內範圍分別為 13.2809／2.2200／0.10525 pp；反應幅度不同，不存在一致的真實最佳陣容結論。
- **ternary_prediction_difference:** [PNG](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_prediction_difference.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_prediction_difference.pdf) — 顏色為相對各模型自身原配置的預測變化 pp，0 為中心。OLS 比 RF/XGBoost 更敏感；正值不是經驗證的勝場改善。
- **ternary_budget_comparison:** [PNG](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_budget_comparison.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_budget_comparison.pdf) — P25/P50/P75 Payroll Ratio=0.863291/1.021448/1.098683。OLS 的 B−A 均 +5.147444 pp，RF 為 +0.451995/+0.298636/+0.298636 pp，XGBoost 均為 0；支持域差異不等於因果互動。
- **ternary_classification_comparison:** [PNG](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_classification_comparison.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_classification_comparison.pdf) — 固定 2022-10-24 MIA–TOR 的其他資訊。174 支持點中 Logistic/LDA 的範圍約 7.3575/7.4641 pp，RF/XGB 約 2.9784/0.8250 pp；A 支持，B/C/D 不支持。此輸出是單場 Home Win Probability。
- **ternary_minutes_conditional:** [PNG](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_minutes_conditional.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_minutes_conditional.pdf) — Unknown 維持原 Reference 份額；原始 G/F/C 分量回乘 1−U。Minutes 模型不含 Payroll，不能與 F7 敏感度差異直接解釋為純 Feature Effect。
- **regression_scenario_comparison:** [PNG](results/roster_scenario_analysis_20261214_v2/figures/regression_scenario_comparison.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figures/regression_scenario_comparison.pdf) — 7 個 F7 家族完整保留；主模型 OLS 的 A/B/C/D=48.4576/53.6050/43.3101/51.7171%。C/D 外插；XGB 的 A/B/D 相同。
- **classification_scenario_comparison:** [PNG](results/roster_scenario_analysis_20261214_v2/figures/classification_scenario_comparison.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figures/classification_scenario_comparison.pdf) — 9 個 F7 家族完整保留；LDA 的 A/B/C/D=60.2560/63.9402/56.4518/62.9031%。只有 A 通過全部支持；SVM 使用原有校準機率。
- **roster_composition_ice:** [PNG](results/roster_scenario_analysis_20261214_v2/figures/roster_composition_ice.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figures/roster_composition_ice.pdf) — 固定 ±5 pp 平衡 cohort 的 F→G：OLS/RF/XGB 平均 +1.930291/+0.303701/+0.025882 pp（N=61）；個別樹反應可能為 0 或異方向，沒有平滑。
- **classification_composition_ice:** [PNG](results/roster_scenario_analysis_20261214_v2/figures/classification_composition_ice.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figures/classification_composition_ice.pdf) — 同一路徑、平衡 cohort N=61，Logistic/LDA/RF/XGB 的 F→G 平均 +1.291867/+1.312133/+0.386599/+0.134418 pp，非新 Test 指標。
- **team_specific_sensitivity:** [PNG](results/roster_scenario_analysis_20261214_v2/figures/team_specific_sensitivity.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figures/team_specific_sensitivity.pdf) — GSW/PHX/OKC/BOS 均 Source 2022–23；B 配置相對自身原配置的 OLS 變化為 +4.321679/+4.005306/+4.435567/+6.403935 pp，反映起點不同而非 OLS 斜率不同。
- **roster_vs_minutes_comparison:** [PNG](results/roster_scenario_analysis_20261214_v2/figures/roster_vs_minutes_comparison.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figures/roster_vs_minutes_comparison.pdf) — 同 Profile 支持交集的 F→G：A Roster/Minutes=+1.930291/+1.753967 pp（N=65）；B=+1.304382/+1.253459 pp（N=67）。不同規格與條件化分母需保留。
- **prediction_difference_distribution:** [PNG](results/roster_scenario_analysis_20261214_v2/figures/prediction_difference_distribution.png) · [PDF](results/roster_scenario_analysis_20261214_v2/figures/prediction_difference_distribution.pdf) — 實際 +5 pp Profile 反應的分布顯示 OLS 固定斜率與樹模型的 0 平台／異質性；分布不是取樣誤差、Confidence Interval 或干預效果。

All public aggregate CSVs (not individual grid/ICE files):

- [aggregate_scenario_results.csv](results/roster_scenario_analysis_20261214_v2/public_results/aggregate_scenario_results.csv)
- [aggregate_support_summary.csv](results/roster_scenario_analysis_20261214_v2/public_results/aggregate_support_summary.csv)
- [annual_reference_profile_summary.csv](results/roster_scenario_analysis_20261214_v2/public_results/annual_reference_profile_summary.csv)
- [average_scenario_responses.csv](results/roster_scenario_analysis_20261214_v2/public_results/average_scenario_responses.csv)
- [budget_quantiles.csv](results/roster_scenario_analysis_20261214_v2/public_results/budget_quantiles.csv)
- [fixed_feature_interaction_diagnostics.csv](results/roster_scenario_analysis_20261214_v2/public_results/fixed_feature_interaction_diagnostics.csv)
- [linear_replacement_effects.csv](results/roster_scenario_analysis_20261214_v2/public_results/linear_replacement_effects.csv)
- [model_agreement.csv](results/roster_scenario_analysis_20261214_v2/public_results/model_agreement.csv)
- [model_prediction_spread.csv](results/roster_scenario_analysis_20261214_v2/public_results/model_prediction_spread.csv)
- [prediction_ranges.csv](results/roster_scenario_analysis_20261214_v2/public_results/prediction_ranges.csv)
- [roster_vs_minutes_summary.csv](results/roster_scenario_analysis_20261214_v2/public_results/roster_vs_minutes_summary.csv)
- [scenario_definitions.csv](results/roster_scenario_analysis_20261214_v2/public_results/scenario_definitions.csv)

[Scientific verification](results/roster_scenario_analysis_20261214_v2/public_results/scientific_verification_summary.json) · [Publication hash index](results/roster_scenario_analysis_20261214_v2/publication_manifest.json). Figures are existing PNG/vector PDF; no slides were made. Original-data/artifact licensing and local prerequisites are described in the [README](results/roster_scenario_analysis_20261214_v2/README.md).
