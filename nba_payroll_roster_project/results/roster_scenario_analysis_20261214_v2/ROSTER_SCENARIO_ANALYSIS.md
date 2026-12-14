# Experiment C — Roster Composition Scenario and Sensitivity Analysis

正式版本：**v2**。所有數值沿用已驗證輸出；公開範圍與本機完整資料分開記錄。

## 1. Research Motivation

Formal A/B 與 Feature Ablation 已完成；本研究改問「固定已擬合模型與其他輸入，改變位置配置時，模型輸出如何反應」。所有結果為 **Post-test Exploratory Model-based Scenario Analysis**，不新增獨立 Confirmatory Test，不識別 Causal Effect，不代表真實最適陣容或可完成的交易方案。原正式主模型仍為 Linear Regression/F7 與 LDA/F7。

## 2. Research Questions

RQ-C1：固定財務與歷史表現後，配置造成多少模型預測差？RQ-C2：OLS／RF／XGBoost 是否一致？RQ-C3：Budget 是否改變反應？RQ-C4：實際球隊是否不同？RQ-C5：Roster 與 Minutes 表示的敏感度如何？RQ-C6：固定對手後，Home Win Probability 如何變化？

## 3. Mathematical Framework

對  $`q=(RC_G,RC_F,RC_C)`$ ，要求非負且三者和為1。以已凍結模型  $`\hat f`$ ，固定其餘 Features  $`z`$ ，比較



$$
\Delta\hat y(q;q_0,z)=\hat f(q,z)-\hat f(q_0,z).
$$



本次 `difference` 為 Scenario−Reference，正值表示模型輸出增加；`difference_pp=100×difference`。不是 Loss Improvement，更不能和原 Baseline Loss−Extended Loss 混用。

OLS 的原始尺度係數為  $`\beta_k^{raw}=\beta_k^{scaled}/scale_k`$ 。因此



$$
\Delta\widehat{WP}=\beta_G^{raw}\Delta RC_G+\beta_F^{raw}\Delta RC_F.
$$



F→G 固定C時，斜率為  $`\beta_G^{raw}-\beta_F^{raw}`$ ；C→G與C→F分別為  $`\beta_G^{raw}`$ 、 $`\beta_F^{raw}`$ 。Center是省略分量，不是三者可各自獨立增加。所有主要預測均直接通過原始 Pipeline；解析式只作獨立核對。

## 4. Scenario Definitions

A：6/6/3；B：8/4/3；C：4/8/3；D：6/4/5，均為15個位置槽。E：6.5/5.5/3；F：5.5/6.5/3，可由一名G-F球員各配置半個位置槽構成。這是Fractional Allocation的抽象組合，不是完整球員名單。所有定義與原始G/F/C權重相容，未修改球員位置資料。

## 5. Fixed-feature Design

Reference優先選擇Development的實際聯合Feature Row，而非拼湊逐欄Median；Budget僅改同一Reference的Payroll Ratio至Development P25/P50/P75，其他模型輸入不變。Team-specific使用最新Development Target2023–24的Source2022–23，GSW／PHX／OKC／BOS不混季。B固定實際比賽其餘資訊與對手，只改Home Composition並重算差值。

## 6. Model Configurations

重用七個A/F7及九個B/F7原Phase3模型。注意RF Regressor/F7為depth2，XGBoost Regressor/F7為depth1；不能拿原家族代表F5／F1冒充F7。SVM沿用儲存的時間分離sigmoid calibration，輸出Probability而不是Margin。F7的A六個Features與B十二個Features完全按原欄位順序。

整個任務僅在 v1 對必要的兩個 Minutes OLS／LDA，按既有 F0+Minutes 設定以 Development 90／3690 重新擬合；v2 已核對 artifact SHA 後直接重用，沒有額外 fit、Search 或 Test fit。Minutes模型沒有Payroll或Position Salary Share，故其敏感度不構成固定其他所有Features的純Feature Effect。

## 7. Historical Support

支持範圍同時要求：合法Simplex、三位置觀測範圍、Composition Convex Hull、Composition近鄰距離，以及完整Feature Vector近鄰距離。距離以Development專用Diagnostic Standardization計算，閾值是Leave-one-out NN距離P95；不取代模型Scaler、不依Scenario輸出改門檻。B另查Home年度Features的聯合支持。

各模型在相同Profile使用相同Mask；位於Composition Hull不代表完整輸入合理。灰區為Extrapolation，仍保存原模型輸出但不作建議。Support並非簽約可行性的機率，也不涵蓋未觀測合約／能力／名單限制。


### 7.1 Support Implementation Correction

v1 將同一年度陣容的重複逐場列視為不同支持位置，導致 B 的 Composition LOO P95=0，支持域過度退化。v1 完整保留於相鄰版本；v2 的 Diagnostic Scaler 與 LOO 門檻均使用不同的支持向量，僅以 12 位小數去除 CSV 浮點雜訊。這是重複支持點處理的技術訂正，不是為取得較好的模型結果而調參，也不改變模型、情境或預測。

v2 的 Regression／Classification 情境、完整 Grid、Roster ICE、Minutes ICE 與 v1 逐鍵配對核對，預測值及差值完全相同（最大差 0）。支持標記與相依摘要／圖表則依訂正後規則重算。舊 v1 的退化支持域摘要不作實質研究結論。

## 8. Ternary Plot Interpretation

Guard為左下、Forward右下、Center頂點。 $`x=F+C/2`$ ， $`y=\sqrt{3}C/2`$ 。2% Simplex、15-slot整數與半slot網格的數值全部保存。圖上顏色為實際2%格點模型輸出，沒有Gaussian Surface、插值或Tree Smoothing。共同Color Scale供同任務模型比較；差值圖以0為中心。星號是實際Reference，Scenario標籤的*表示Extrapolation。

## 9. Regression Results

以下為主Reference的實際預測（百分比，不是改善百分點）：

| model | A (%) | B (%) | C (%) | D (%) |
|---|---|---|---|---|
| Linear Regression | 48.457579 | 53.605023 | 43.310135 | 51.717111 |
| Random Forest Regressor | 50.253522 | 50.552158 | 48.332141 | 50.418354 |
| XGBoost Regressor | 49.234182 | 49.234182 | 49.128932 | 49.234182 |

解析式替換結果（+5個百分點的配置替換）：

| replacement | raw_scale_slope | prediction_change_for_5pp_pp |
|---|---|---|
| Forward to Guard | 0.386058 | 1.930291 |
| Center to Guard | 0.141593 | 0.707967 |
| Center to Forward | -0.244465 | -1.222325 |

## 10. Classification Results

以下為固定實際比賽及Away配置後的Home Win Probability，不是下一季WP：

| model | A (%) | B (%) | C (%) | D (%) |
|---|---|---|---|---|
| LDA | 60.255992 | 63.940162 | 56.451778 | 62.903106 |
| Logistic Regression | 60.070276 | 63.698239 | 56.328321 | 62.593106 |
| Random Forest Classifier | 59.348670 | 59.913638 | 56.854163 | 59.666006 |
| XGBoost Classifier | 57.567072 | 57.567072 | 56.742078 | 57.567072 |

## 11. Sensitivity Analysis

ICE採三種守恆路徑F→G、C→G、C→F，delta為−15至+15個百分點、間距1個百分點；只展示合法且通過支持Gate的點。A使用90個Development Profiles，B以Seed42從每季每個Home Team抽一個完整輸入比賽，共90。取樣不用結果。紅色Balanced Mean僅使用在預先固定±5pp區間全程受支持的同一組Profiles，避免改變樣本組成後誤認曲線為平均效果；缺少可用Profiles時保留NA。

Tree／KNN只畫實際預測點，不將離散反應平滑成不存在的函數。本機逐筆 sensitivity table保存+5pp所有模型與Profiles，包括不支持標記；`public_results/average_scenario_responses.csv`同時保存每點N及Balanced Cohort N。

## 12. Cross-model Comparison

相同支持網格的Spearman如下；若模型在區域內為常數，Correlation不定義而留NA，不補0。Across-model Prediction Spread只是不同模型的差異，不是Statistical CI。

| task | profile_id | model_1 | model_2 | n_common_supported | spearman | reason |
|---|---|---|---|---|---|---|
| A | reference | Linear Regression | Random Forest Regressor | 192 | 0.940470 | Common supported grid; not a confidence interval |
| A | reference | Linear Regression | XGBoost Regressor | 192 | 0.758236 | Common supported grid; not a confidence interval |
| A | reference | Random Forest Regressor | XGBoost Regressor | 192 | 0.709734 | Common supported grid; not a confidence interval |
| B | reference | Logistic Regression | LDA | 174 | 0.999453 | Common supported grid; not a confidence interval |
| B | reference | Logistic Regression | Random Forest Classifier | 174 | 0.961452 | Common supported grid; not a confidence interval |
| B | reference | Logistic Regression | XGBoost Classifier | 174 | 0.412583 | Common supported grid; not a confidence interval |
| B | reference | LDA | Random Forest Classifier | 174 | 0.959388 | Common supported grid; not a confidence interval |
| B | reference | LDA | XGBoost Classifier | 174 | 0.412148 | Common supported grid; not a confidence interval |
| B | reference | Random Forest Classifier | XGBoost Classifier | 174 | 0.415874 | Common supported grid; not a confidence interval |

主Reference的支持區域內預測範圍如下。此處只描述固定模型，不把最大點稱為實際最佳陣容：

| task | model | supported_points | supported_min | supported_max | supported_prediction_range |
|---|---|---|---|---|---|
| A | Linear Regression | 192 | 0.433359 | 0.566168 | 0.132809 |
| A | Random Forest Regressor | 192 | 0.483321 | 0.505522 | 0.022200 |
| A | XGBoost Regressor | 192 | 0.491289 | 0.492342 | 0.001052 |
| B | Logistic Regression | 174 | 0.563143 | 0.636718 | 0.073575 |
| B | LDA | 174 | 0.564241 | 0.638882 | 0.074641 |
| B | Random Forest Classifier | 174 | 0.570074 | 0.599858 | 0.029784 |
| B | XGBoost Classifier | 174 | 0.567421 | 0.575671 | 0.008250 |

## 13. Research Findings

實際Reference資訊如下：

| profile_id | source_season | team_name | previous_wp | payroll_ratio | team_payroll_reference | guard_share | forward_share | center_share | guard_salary_share | forward_salary_share |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 2020-21 | Indiana Pacers | 0.472222 | 1.010074 | 154040642.000000 | 0.441176 | 0.411765 | 0.147059 | 0.428154 | 0.409646 |
| GSW | 2022-23 | Golden State Warriors | 0.536585 | 1.385197 | 214366468.000000 | 0.529412 | 0.441176 | 0.029412 | 0.564238 | 0.415483 |
| PHX | 2022-23 | Phoenix Suns | 0.548780 | 1.288744 | 199439836.000000 | 0.437500 | 0.375000 | 0.187500 | 0.472010 | 0.339882 |
| OKC | 2022-23 | Oklahoma City Thunder | 0.487805 | 0.688412 | 106535271.000000 | 0.470588 | 0.411765 | 0.117647 | 0.634670 | 0.267567 |
| BOS | 2022-23 | Boston Celtics | 0.695122 | 1.317970 | 203962773.000000 | 0.382353 | 0.441176 | 0.176471 | 0.468842 | 0.417142 |

三個Budget層級的實際支持域與預測範圍：

| profile_id | model | supported_points | supported_min | supported_max | supported_prediction_range |
|---|---|---|---|---|---|
| budget_low_P25 | Linear Regression | 191 | 0.422071 | 0.552048 | 0.129977 |
| budget_low_P25 | Random Forest Regressor | 191 | 0.453098 | 0.478029 | 0.024931 |
| budget_low_P25 | XGBoost Regressor | 191 | 0.440646 | 0.441699 | 0.001052 |
| budget_median_P50 | Linear Regression | 192 | 0.434234 | 0.567043 | 0.132809 |
| budget_median_P50 | Random Forest Regressor | 192 | 0.491688 | 0.513889 | 0.022200 |
| budget_median_P50 | XGBoost Regressor | 192 | 0.491289 | 0.492342 | 0.001052 |
| budget_high_P75 | Linear Regression | 192 | 0.440174 | 0.572983 | 0.132809 |
| budget_high_P75 | Random Forest Regressor | 192 | 0.493261 | 0.515461 | 0.022200 |
| budget_high_P75 | XGBoost Regressor | 192 | 0.491289 | 0.492342 | 0.001052 |

Roster 與 Minutes 的共同 Profile 支持樣本比較如下。Minutes固定原Unknown，三元坐標是其餘質量的條件化G/F/C，原模型輸入回乘  $`(1-U)`$ ；分母不變、沒有刪掉Unknown：

| task | path | total_profiles | common_supported_n | roster_mean_difference_pp | minutes_mean_difference_pp | roster_mean_absolute_difference_pp | minutes_mean_absolute_difference_pp | mean_unknown_share | minutes_controls_payroll | interpretation |
|---|---|---|---|---|---|---|---|---|---|---|
| A | Center to Forward | 90 | 65 | -1.222325 | 0.067618 | 1.222325 | 0.067618 | 0.012241 | False | Different frozen specifications; sensitivity difference is not pure Feature Effect |
| A | Center to Guard | 90 | 66 | 0.707967 | 1.821389 | 0.707967 | 1.821389 | 0.012307 | False | Different frozen specifications; sensitivity difference is not pure Feature Effect |
| A | Forward to Guard | 90 | 65 | 1.930291 | 1.753967 | 1.930291 | 1.753967 | 0.012199 | False | Different frozen specifications; sensitivity difference is not pure Feature Effect |
| B | Center to Forward | 90 | 65 | -0.942978 | 0.091832 | 0.942978 | 0.091832 | 0.012241 | False | Different frozen specifications; sensitivity difference is not pure Feature Effect |
| B | Center to Guard | 90 | 66 | 0.374840 | 1.348770 | 0.374840 | 1.348770 | 0.012307 | False | Different frozen specifications; sensitivity difference is not pure Feature Effect |
| B | Forward to Guard | 90 | 67 | 1.304382 | 1.253459 | 1.304382 | 1.253459 | 0.012034 | False | Different frozen specifications; sensitivity difference is not pure Feature Effect |

各代表情境的支持狀態如下；沒有通過的仍是實際運算結果，但不當成可靠建議：

| task | scenario_id | g | f | c | supported | within_observed_ranges | in_composition_hull | composition_nn_distance | joint_nn_distance |
|---|---|---|---|---|---|---|---|---|---|
| A | A | 0.400000 | 0.400000 | 0.200000 | True | True | True | 0.224700 | 0.617018 |
| A | B | 0.533333 | 0.266667 | 0.200000 | True | True | True | 0.394816 | 1.422339 |
| A | C | 0.266667 | 0.533333 | 0.200000 | False | True | False | 0.061241 | 1.832236 |
| A | D | 0.400000 | 0.266667 | 0.333333 | False | False | False | 0.419183 | 1.557079 |
| A | E | 0.433333 | 0.366667 | 0.200000 | True | True | True | 0.130137 | 0.736172 |
| A | F | 0.366667 | 0.433333 | 0.200000 | True | True | True | 0.121368 | 0.769085 |
| B | A | 0.400000 | 0.400000 | 0.200000 | True | True | True | 0.224700 | 0.755537 |
| B | B | 0.533333 | 0.266667 | 0.200000 | False | True | True | 0.394816 | 1.266538 |
| B | C | 0.266667 | 0.533333 | 0.200000 | False | True | False | 0.061241 | 1.017797 |
| B | D | 0.400000 | 0.266667 | 0.333333 | False | False | False | 0.419183 | 1.399840 |
| B | E | 0.433333 | 0.366667 | 0.200000 | True | True | True | 0.130137 | 0.971308 |
| B | F | 0.366667 | 0.433333 | 0.200000 | True | True | True | 0.121368 | 0.446704 |


### 13.1 Supported Findings versus Extrapolation

本次實際得到 854 筆代表情境預測、214,232 筆網格模型預測、133,920 筆 Roster ICE 與 16,740 筆 Minutes ICE。合併網格有 1,756 個不同配置；其中 2% 網格 1,326 個、15-slot 整數網格 136 個、半 slot 網格 496 個，重疊點不重複計數。Reference A 是 Indiana Pacers 的 Source 2020–21、Target 2021–22 實際資料；Reference B 是 2022-10-24、Game ID `0022200045`（Home MIA、Away TOR），年度特徵來自 2021–22，逐場歷史只用此前已完成比賽。

以下以百分比呈現全部 F7 家族的 A/B/C/D 預測；`*` 是外插，不代表可推薦配置。A 任務為下一季勝率，B 任務為固定該場比賽的 Home Win Probability，兩者不能混稱。

**Regression — all seven frozen F7 configurations**

| model | A | B | C | D |
|---|---|---|---|---|
| CART Regression | 49.162 | 49.162 | 49.162 * | 49.162 * |
| KNN Regression | 49.512 | 53.902 | 43.659 * | 55.366 * |
| Lasso Regression | 48.708 | 53.655 | 43.762 * | 52.555 * |
| Linear Regression | 48.458 | 53.605 | 43.310 * | 51.717 * |
| Random Forest Regressor | 50.254 | 50.552 | 48.332 * | 50.418 * |
| Ridge Regression | 48.464 | 53.604 | 43.323 * | 51.729 * |
| XGBoost Regressor | 49.234 | 49.234 | 49.129 * | 49.234 * |

**Classification — all nine frozen F7 configurations**

| model | A | B | C | D |
|---|---|---|---|---|
| CART Classifier | 59.102 | 59.102 * | 59.102 * | 59.102 * |
| KNN Classifier | 53.333 | 64.000 * | 46.667 * | 58.667 * |
| LDA | 60.256 | 63.940 * | 56.452 * | 62.903 * |
| Linear SVM | 59.667 | 63.898 * | 55.288 * | 63.125 * |
| Logistic Regression | 60.070 | 63.698 * | 56.328 * | 62.593 * |
| QDA | 61.850 | 64.824 * | 57.470 * | 65.837 * |
| RBF SVM | 64.355 | 65.050 * | 60.135 * | 65.974 * |
| Random Forest Classifier | 59.349 | 59.914 * | 56.854 * | 59.666 * |
| XGBoost Classifier | 57.567 | 57.567 * | 56.742 * | 57.567 * |

Regression 的 A、B 通過全部支持 Gate；C 超出實際 Composition Hull，D 同時不符觀測範圍與 Hull。Classification 的 A 通過；B 雖在 Composition Hull 內，也通過逐場全輸入 NN，仍未通過 Home 年度六維聯合支持；C 超出 Hull，D 不符範圍、Hull 與 Home 年度聯合支持。這說明僅看位置比例合法或單一邊際範圍會漏掉外插。

在 1,756 點中，主 Reference 的 A 任務有 192 點通過全部支持，B 任務有 174 點通過。這些數字不是 NBA 實際可簽約配置的數量，而是本次抽象網格的診斷結果。支持域內 OLS 預測範圍為 43.3359%–56.6168%，RF 為 48.3321%–50.5522%，XGBoost 為 49.1289%–49.2342%；模型反應幅度差異很大。

### 13.2 Budget and History Interactions

Payroll Ratio 的 Development P25/P50/P75 分別為 0.863291、1.021448、1.098683，分母是同來源賽季聯盟年度已知薪資參考小計的平均值，不是 Salary Cap。下表 A/B 均在其 Budget Profile 通過支持；差值為 B−A 的勝率百分點。

| profile_id | model | A_percent | B_percent | B_minus_A_pp |
|---|---|---|---|---|
| budget_high_P75 | Linear Regression | 49.139040 | 54.286483 | 5.147444 |
| budget_high_P75 | Random Forest Regressor | 51.247496 | 51.546132 | 0.298636 |
| budget_high_P75 | XGBoost Regressor | 49.234182 | 49.234182 | 0.000000 |
| budget_low_P25 | Linear Regression | 47.328727 | 52.476171 | 5.147444 |
| budget_low_P25 | Random Forest Regressor | 47.287697 | 47.739691 | 0.451994 |
| budget_low_P25 | XGBoost Regressor | 44.169882 | 44.169882 | 0.000000 |
| budget_median_P50 | Linear Regression | 48.545056 | 53.692500 | 5.147444 |
| budget_median_P50 | Random Forest Regressor | 51.090221 | 51.388857 | 0.298636 |
| budget_median_P50 | XGBoost Regressor | 49.234182 | 49.234182 | 0.000000 |

OLS 的 B−A 固定為 +5.147444 pp，這是加法模型的結構性結果：固定 Center、Guard 增加 13.333333 pp 且 Forward 減少同量，斜率不隨 Payroll 改變。RF 的 B−A 在低預算為 +0.451995 pp，中／高預算為 +0.298636 pp；存在模型內部條件反應差異，但不能解釋為提高預算造成的因果交互作用。XGBoost 的 A/B 預測相同，並非沒有執行。

將情境相對各自 Reference 的反應，於三個 Budget／History 層級比較，僅使用共同支持的 191 點：OLS 的跨層級差異小於 2e−14 pp；RF 的最大 Budget 反應差異為 0.365596 pp、最大 History 反應差異為 1.553046 pp。XGBoost Regressor 的 depth=1 使其為 stump 加法模型，Budget 反應差異為 0；History 約 5.96e−6 pp 的微差屬 float32 計算量級，不當作學到交互作用的證據。KNN／CART 的其他反應均完整保留在 CSV，不能據此重新選主模型。

### 13.3 Composition-preserving ICE and Team References

OLS 原尺度係數為 Guard 0.141593346748、Forward −0.244464928747；+5 pp 的 F→G、C→G、C→F 變化分別為 +1.930291、+0.707967、−1.222325 個勝率百分點。解析式與原 Pipeline 的最大差為 9.0205621e−17（勝率原尺度），不是額外擬合。

以下 Balanced Mean 使用在整段 ±5 pp 皆通過支持的固定 cohort；F→G 與 C→F 各 61 個、C→G 63 個，並列單獨 +5 pp 時的可用 N。平均正反應不是每一個 Profile 都同方向，不能把平均值寫成對每隊都成立的效果。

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

兩項任務的主要模型，在受支持 cohort 的平均方向上呈現 F→G 正、C→F 負；C→G 的 XGBoost Regression 為 0。幅度並不一致，且樹模型存在平台與 Profile 異質性。因此沒有所有模型一致支持的真實最佳陣容，更不能推論 Guard 球員普遍比 Forward 或 Center 更重要。

四隊實際 Reference 均使用 Source 2022–23、Target 2023–24，保留各隊自身歷史勝率、Payroll 與 Position Salary Shares。下表是同一 B 配置相對各隊自身原配置的反應；原配置不同，因此 OLS 的差值也不同，不是四個不同的 OLS 斜率。

| profile_id | model | prediction | difference_pp | supported |
|---|---|---|---|---|
| GSW | Linear Regression | 0.572792 | 4.321679 | True |
| GSW | Random Forest Regressor | 0.562599 | 0.041521 | True |
| GSW | XGBoost Regressor | 0.551471 | 0.105256 | True |
| PHX | Linear Regression | 0.595520 | 4.005306 | True |
| PHX | Random Forest Regressor | 0.566295 | 0.032155 | True |
| PHX | XGBoost Regressor | 0.551471 | 0.000000 | True |
| OKC | Linear Regression | 0.487974 | 4.435567 | True |
| OKC | Random Forest Regressor | 0.490796 | 0.116232 | True |
| OKC | XGBoost Regressor | 0.471975 | 0.000000 | True |
| BOS | Linear Regression | 0.673995 | 6.403935 | True |
| BOS | Random Forest Regressor | 0.594316 | 0.514917 | True |
| BOS | XGBoost Regressor | 0.572680 | 0.105256 | True |

### 13.4 Roster versus Minutes

比較的是 F7 OLS／LDA 與原 F0＋Minutes OLS／LDA，後者沒有 Payroll 或 Position Salary Shares；不可將差異全歸因於表示方法。Minutes 的條件化比例 q 轉回原始模型輸入為 (1−U)q，Unknown 質量 U 不變，因此相同 +5 pp 的條件化配置變化，不等於同量原始總 Minutes 變化。

Matched Profile、各自支持 Gate 交集中的 +5 pp F→G：A 的 Roster 平均 +1.930291 pp，Minutes +1.753967 pp（N=65）；B 的 Roster +1.304382 pp，Minutes +1.253459 pp（N=67）。C→F 的方向則不同：A 為 −1.222325 對 +0.067618 pp（N=65），B 為 −0.942978 對 +0.091832 pp（N=65）。這不是預測性能優劣，也不是相同模型條件下的純 Feature Effect。

### 13.5 Cross-model Agreement and Valid Claims

主 Reference 支持域中，A 的 OLS/RF Spearman=0.940470、OLS/XGBoost=0.758236、RF/XGBoost=0.709734；B 的 Logistic/LDA=0.999453，但 LDA/XGBoost=0.412148。高 rank correlation 不代表預測數值相同，樹模型的多個 tied predictions 亦須保留。跨模型 Spread 是估計器間差異，不是參數或預測的 Confidence Interval。

本研究能回答：「在指定且已凍結的模型、固定 Reference 與相同薪資特徵下，位置比例改變會使模型輸出如何反應？」不能回答：「相同預算實際簽入哪些球員一定能增加勝場？」因為未固定球員品質、技能、合約、輪替、教練、傷病或完整 game-date membership，也未識別因果機制。

### 13.6 Actual Figures and Reuse Notes

以下圖表的顏色全部來自已保存的實際 Pipeline 輸出；相同任務比較使用共同色階與相同支持 Mask。灰色不支持區域不是低勝率區域。完整數值、各圖固定／改變的變數、實際觀察及不能支持的主張見 [Figure Index](FIGURE_INDEX.md)。

![Frozen F7 regression ternary comparison](figure_label_review/figures/ternary_regression_comparison.png)

![Budget-level ternary comparison](figure_label_review/figures/ternary_budget_comparison.png)

![Classification ternary comparison](figure_label_review/figures/ternary_classification_comparison.png)

![Composition-preserving ICE](figures/roster_composition_ice.png)

上圖採用無重疊標籤的另存修訂版；原始 300 dpi 圖與 PDF 全數保留，不修改任何模型預測。所有圖檔是研究素材，沒有建立任何投影片或講稿。

## 14. Limitations and Methodological Connection

本分析補足原F0/F2或F5/F7的Ablation：Ablation問Out-of-sample Loss有無改善，Scenario問固定估計器對輸入變化的反應，兩者不直接識別Causal Effect。OLS在固定Feature Set內沒有Budget×Composition交互作用；若其不同預算可見範圍不同，是支持域不同，不是學到非線性交互作用。LDA／Logistic的log-odds為線性，而Probability可能因Reference baseline不同呈現不同差值；這也不是自動存在log-odds interaction的證據。

年度Payroll是final-roster已知薪資參考小計，非完整Cap／Cash／Dead Cap；固定Position Salary Shares同時改人數配置，並不保證有實際球員可滿足。Reference人數未固定15時，15-slot Scenario只指定相同比例，不意味真的從原名單交易到15人。Source Vintage及game-date membership限制仍存在。Scenario非新的模型評估，不新增Test RMSE或Accuracy排名。

Katayama／Kim提醒Cohort改變會改變薪資分散的解釋；Mukherjee的Shared Success不同於人數配置與Retention；Horvat的Prediction Horizon與模型更新不同；Sarlis的歷史傷病分析不證明本次配置可得或可干預。ESLII提供統計學習與模型解釋框架。細節沿用既有Critical Review，不將不同目標視為他人研究缺陷。

補充來源僅查閱Abstract：[Goldstein et al., ICE](https://arxiv.org/abs/1309.6392)說明個別條件反應可揭露平均曲線遮蔽的異質性；[Apley & Zhu, ALE](https://arxiv.org/abs/1612.08468)提醒相依Features下傳統PDP的外插風險。本研究實作的是受Composition與Joint Support約束的Scenario／ICE，**沒有聲稱已實作ALE或其推論**。

## 15. Reproducibility and Figure Index

正式採用 v2。v1 僅保留本機歷史版本，不屬於公開正式成果。原有 16 個 F7 artifacts 只讀；兩個必要 Minutes original-specification refits 在本機歷史版本建立，v2 核對後重用。沒有新調參、Test 擬合或原正式研究覆寫。

公開版本提供自有研究程式、全部抽象情境模型值、支持域彙總、Balanced ICE、模型設定、15 組既有 PNG／PDF 與數值驗證摘要；不提供原始／整合資料、逐場實際預測、個別 ICE、完整 Grid、模型或私人紀錄。故不能宣稱 clean clone 可一鍵重現全部數值。完整重播仍須合法取得原來源版本與相符 artifacts；公開 CSV 僅足以核對已列的彙總結論，不足以重畫所有逐點色塊。

完整讀取與重現界線見 [README](README.md)，各圖問題、固定條件、實際觀察及 PNG/PDF 路徑見 [Figure Index](FIGURE_INDEX.md)，跨文件交接見 [Research Handoff](../../EXPERIMENT_C_PRESENTATION_HANDOFF.md)。[Public Manifest](publication_manifest.json) 對本次公開範圍建立新的 hash index；舊 execution/completion manifests 留在本機作原版本快照，沒有重寫舊科學紀錄。
