# Predicting NBA Team Performance Using Payroll and Roster Composition: A Statistical Machine Learning Approach

**Comprehensive Research Report** · Formal study 2026-12-07 · Consolidated 2026-12-12

利用球隊薪資與陣容組成預測 NBA 球隊表現：統計機器學習方法

## Abstract

本研究以2020–21至2024–25現成Regular Season資料，在固定temporal train/validation/test與F0–F7下研究財務／位置特徵的增量預測價值。Phase2原Validation選出A Linear/F7及B LDA/F7；Phase3保持主模型，以development refit後評估2024–25。結果不支持Payroll與Position Salary Share具有穩定增量改善；F2的Roster Composition在主家族有小幅觀測改善，但未進行可靠顯著性推論。定位為Retrospective Out-of-sample Prediction，不是causal effect或已證歷史賽前部署。後續探索性extension中，lagged Position Minutes Share在A/B、T−60 Injury Information在B，均在兩季primary Loss上有方向一致的觀測改善；薪資集中度增量較小且不穩，不作新獨立Confirmatory聲明。


本報告主要使用繁體中文，章節、模型及統計專有名詞保留英文。所有正式數值引用凍結產出；示意例子另標註。主模型不依 Testing 排序改選。

## Contents

1. Chapter 1. Introduction
2. Chapter 2. Data Collection and Dataset
3. Chapter 3. Exploratory Data Analysis
4. Chapter 4. Statistical Machine Learning Framework
5. Chapter 5. Feature Engineering
6. Chapter 6. Lagged Prediction and Temporal Data Leakage
7. Chapter 7. Feature Set Experiments
8. Chapter 8. Experimental Design
9. Chapter 9. Experiment A — Next-season Winning Percentage Prediction
10. Chapter 10. Experiment B — Game-level Win/Loss Prediction
11. Chapter 11. Evaluation Metrics
12. Chapter 12. Hyperparameter Tuning and Model Selection
13. Chapter 13. Final Testing Results
14. Chapter 14. Discussion
15. Chapter 15. Research Conclusions
16. Chapter 16. ASML Course and ESLII Integration
17. Chapter 17. Reproducibility
18. Chapter 18. References and AI Usage Disclosure

## Chapter 1. Introduction

NBA 球隊必須在薪資規範、球員能力與陣容配置之間分配有限資源。高薪球隊可能有較多明星球員，但年度薪資同時受到過往表現、合約時間、年資與市場條件影響。本研究不將金錢支出直接等同於當季競技能力，而是詢問：在已知 Historical Performance 後，Payroll、Roster Composition 與 Position Salary Share 是否仍能降低後續賽季的 Out-of-sample Prediction Error？

原始方向是同賽季的描述性分析：薪資與勝率 Scatter Plot、位置人數與薪資占比、Payroll Efficiency，以及以季末勝率是否至少 50% 建立的早期分類。這有助發現問題，但同季季末資訊並不是該季開始前已知的訊息。舊 In-sample AUC 0.812 的 Target 與目前 Home Win 不同，不能作為新版模型的泛化證據。

研究先嘗試薪資來源查核，後轉向使用現成 Dataset，最後採 Prediction-oriented Statistical Machine Learning。研究流程經過 Dataset/Temporal Design、Training/Validation/Selection、Frozen Refit/Final Testing、Documentation 四階段；本報告整合其結果，不新增實驗。

八項 Research Questions 為：(1) Team Payroll 是否有下一季預測價值？(2) Roster Position Composition 是否改善？(3) Position Salary Share 是否增加資訊？(4) 全部資訊是否優於 Historical Performance？(5) 哪些模型較能 Generalize？(6) Regression 與 Classification 是否一致？(7) 觀測改善是否有實際意義？(8) 資料及評估還有哪些限制？

Association 是觀測變數之間的共同變動；Prediction 是以已定義資訊集降低未來或保留樣本的 Loss；Causality 則詢問介入所造成的效果。本研究沒有隨機分配薪資、識別工具變數或其他因果設計。即使薪資與勝率有相關，若其訊息已被上一季勝率吸收，加入薪資仍未必改善有限樣本的估計；新增變數也可能增加估計不穩定性。因此「相關」不是「有增量預測價值」，後者也不是「提高薪資會造成更多勝場」。

## Chapter 2. Data Collection and Dataset

### 2.1 Research Evolution and Source Selection

早期程式從公開球隊戰績、球員薪資與位置資訊整合 Team-season 與 Game-level 資料。Salary Validation 發現同一 Season–Team–Player 可能包含多份合約、Two-Way、Buyout 或 Dead Cap，而 Base Salary、Cap Hit、現金支付與年度參考數值不能直接互換。姓名相似也不能證明身分相同。故沒有為提高查核率任意合併衝突金額、將缺薪資補 0 或宣稱舊表已 100% 驗證。

課程研究的重心隨後回到 Feature Engineering 與 Model Evaluation，而非自行重建完整合約交易歷史。A `llimllib/nba_data` 提供已整理的歷史 roster、NBA IDs、positions、team game logs 與 schedule。C `edwinjeon/NBA-Salary-Prediction` 的 annual salary-only CSV 作唯一薪資補充來源。C 的 merged Kaggle/GitHub CSV 在取得時 hash 相同，不是獨立兩票驗證。B Salary Cap & Contracts 候選當時遇到 403/401，未繞過；D HoopViz 部分賽季 games 不足，且 team salary 是 average，未選為本研究的完整總額。

來源連結、候選比較與版本見 [Dataset Comparison](docs/publication/dataset_comparison.md) 及 [Dataset Manifest](docs/publication/dataset_manifest.json)。公開可取得不等於允許再散布，本版本不附原始或整合逐列 Dataset。

### 2.2 Identity, Positions and Regular Season

NBA Player ID 與 Team ID 由 A 的 roster/game logs 保留，IDs 只作 Join Keys、不作 predictors。C 沒有可直接共用的 NBA ID，整合程式以相同 Season 的唯一正規化姓名及已記錄 Alias 連接到 A 的 ID；非唯一或未配對金額保留 Unknown，未使用模糊相似度強配。這是可重現的資料 Join，並非宣稱每個年度薪資已獨立查核。

PG/SG/G 映射 Guard，SF/PF/F 映射 Forward，C 映射 Center。混合大類平均配權：G-F 為 G/F 各 1/2；PG-SG 仍完全歸 Guard，而非兩次計數。位置權重用於年度 roster 的人數配置，不是上場時間或場上五人配置。

僅納入 Game ID 前綴 002 的 Regular Season；排除 Play-In、Playoffs、All-Star 與不算例行賽的 Cup Final。每場保留一列 Home-designated/Away，而非雙方各一列。2020–21 每隊 72 場，其後各季 82 場，總數 1,080+4×1,230=6,000。五場中立場的 Home designation 由同來源 schedule 補正，Home 並不必然等於場館優勢。

### 2.3 Coverage and Meaning of Payroll
| season | Player_Records | Known_Salary | Unknown_Salary | Salary_Coverage |
|---|---|---|---|---|
| 2020-21 | 503 | 502 | 1 | 0.998012 |
| 2021-22 | 506 | 504 | 2 | 0.996047 |
| 2022-23 | 508 | 508 | 0 | 1.000000 |
| 2023-24 | 532 | 531 | 1 | 0.998120 |
| 2024-25 | 534 | 460 | 74 | 0.861423 |

合計 2,583 筆 final-roster Player-season、150 Team-season、6,000 Games；2,505 筆有 Salary，78 筆 Unknown，人數 Coverage 為 2,505/2,583=96.98%。Player ID 與 Position Coverage 均為 100%。2024–25 有 74 筆缺薪資，不能將人數 Coverage 解釋成已掌握真實總薪資金額的比例。

Payroll 是「季末名單中已知年度薪資參考金額之小計」，不等於完整 Salary Cap、Cap Hit、Dead Cap、Tax Payroll 或 Actual Cash Paid。轉隊按來源 final roster 歸屬，不代表每場 Membership、可上場狀態或分攤合約責任。未知金額仍 Unknown；已知數值可求小計，不表示未知球員薪資為 0。詳細欄位見 [Data Dictionary](docs/publication/data_dictionary.md)。

## Chapter 3. Exploratory Data Analysis

原始 EDA 涵蓋同季 Payroll–Winning Percentage、Roster Composition、Position Salary、Payroll Efficiency、Correlation、Season Comparison。Payroll Efficiency 只是以特定薪資分母計算的觀測比值，不是因果投資報酬。舊 Payroll/Salary Cap Ratio 與新版除以聯盟平均薪資小計的 Payroll Ratio 不同。本報告以新版 Prediction-oriented EDA 為模型相關證據，舊圖僅作研究動機，不混用兩者定義。

新版 Training-only EDA 使用目標季 2021–22、2022–23，包含 Target Distribution、Feature Correlation、VIF、Design Matrix Rank 與 Condition Diagnostics。另有明確標示的 Training/Validation Distribution Diagnostics，展示季節分布、Home/Away Difference 與 Missingness；沒有依 Testing EDA 修改變數。首場 Dynamic Features 有缺值，即使年度已知薪資小計非 NA，其財務內容仍可能不完整。

既有 Training-only Pearson Correlation：A 的 Previous-season WP 與下一季 WP 為 0.602677，Lagged Payroll Ratio 為 0.401413；B 的 Previous-season WP Difference 與 Home Win 為 0.218098，Pre-game Cumulative WP Difference 為 0.228929。這些是 marginal correlations，不代表其他變數固定後的增量效果。相關 Features 也會分攤 Permutation Importance。

G/F/C 份額相加為 1，含 Intercept 全部入模必有完全共線性；Standardization 不會改變線性依賴。省略 Center 可解除這一個精確約束，但不保證其餘 Features 的 VIF 很低。模型保持預先定義的 F0–F7，而非看到相關矩陣後以 Test 挑變數。

本章與結果章的圖均引用既有正式產出。每張重要圖的 axes、split、用途與限制見 [Figure Interpretation](docs/publication/figure_interpretation.md)，完整圖檔見 [Figure Inventory](docs/publication/figure_inventory.csv)。


### Fig-03 — A Training Correlation

![A Training Correlation](results/prediction_phase2_20261206_v3/figures/eda_A_training_correlation.png)

**Dataset Split:** Training-only. **Axes / Reading:** X/Y 是 Training features 與下一季 target；顏色是 Pearson r（−1到1）。 60個Training team-seasons的 marginal correlation；Payroll r=.401413不證明控制歷史後有增量價值。


### Saved Training-only Feature Distributions

以下逐季摘要直接取自保存的 EDA，沒有重新從 Test 計算。`target_end_year=2022/2023` 分別是 2021–22/2022–23 targets；年度 Features 來自其前季。Payroll Ratio 的來源季聯盟平均為1是定義，不是模型表現。

| target_end_year | feature | n | missing | mean | std | min | median | max |
|---|---|---|---|---|---|---|---|---|
| 2022 | lag_winning_percentage | 30 | 0 | 0.500000 | 0.139080 | 0.236111 | 0.513889 | 0.722222 |
| 2022 | lag_payroll_ratio | 30 | 0 | 1.000000 | 0.216272 | 0.522455 | 1.026625 | 1.601234 |
| 2022 | lag_guard_roster_proportion | 30 | 0 | 0.447254 | 0.049079 | 0.352941 | 0.441176 | 0.529412 |
| 2022 | lag_forward_roster_proportion | 30 | 0 | 0.413848 | 0.051851 | 0.323529 | 0.403125 | 0.500000 |
| 2022 | lag_guard_salary_share | 30 | 0 | 0.450075 | 0.131334 | 0.207440 | 0.442338 | 0.696093 |
| 2022 | lag_forward_salary_share | 30 | 0 | 0.398628 | 0.116163 | 0.225656 | 0.410682 | 0.689440 |
| 2023 | lag_winning_percentage | 30 | 0 | 0.500000 | 0.141060 | 0.243902 | 0.530488 | 0.780488 |
| 2023 | lag_payroll_ratio | 30 | 0 | 1.000000 | 0.230823 | 0.359522 | 1.018373 | 1.586379 |
| 2023 | lag_guard_roster_proportion | 30 | 0 | 0.463174 | 0.080119 | 0.323529 | 0.441176 | 0.705882 |
| 2023 | lag_forward_roster_proportion | 30 | 0 | 0.404044 | 0.066022 | 0.235294 | 0.409007 | 0.500000 |
| 2023 | lag_guard_salary_share | 30 | 0 | 0.463075 | 0.127155 | 0.264902 | 0.467822 | 0.793772 |
| 2023 | lag_forward_salary_share | 30 | 0 | 0.394479 | 0.134767 | 0.103459 | 0.385499 | 0.665290 |

### Saved Multicollinearity Diagnostics

$VIF_k=1/(1-R_k^2)$，其中輔助回歸以其餘 predictors 解釋第k欄；這只是 Training-only 診斷，不用 Test 刪 Features。兩個 no-history flags 高相關與composition特性均需注意，Scaler不會修復線性依賴。

| experiment | split | feature | VIF |
|---|---|---|---|
| A | train | lag_winning_percentage | 1.510546 |
| A | train | lag_payroll_ratio | 1.409619 |
| A | train | lag_guard_roster_proportion | 2.801190 |
| A | train | lag_forward_roster_proportion | 2.639478 |
| A | train | lag_guard_salary_share | 4.535224 |
| A | train | lag_forward_salary_share | 4.233968 |
| B | train | lag_winning_percentage_difference | 1.889524 |
| B | train | pregame_cumulative_wp_difference | 3.500377 |
| B | train | pregame_recent5_wp_difference | 3.135128 |
| B | train | pregame_recent10_wp_difference | 4.995821 |
| B | train | rest_days_difference | 1.001662 |
| B | train | home_no_current_season_history | 7.755648 |
| B | train | away_no_current_season_history | 7.757060 |
| B | train | lag_payroll_ratio_difference | 1.425742 |
| B | train | lag_guard_roster_proportion_difference | 2.753002 |
| B | train | lag_forward_roster_proportion_difference | 2.653375 |
| B | train | lag_guard_salary_share_difference | 4.445978 |
| B | train | lag_forward_salary_share_difference | 4.242121 |

B Training Home Win=1,383/2,460（56.22%）、Validation=668/1,230（54.31%），來自原 Prior Baseline 的 TP/FP 數量；不是本輪從 Test 做 EDA。

## Chapter 4. Statistical Machine Learning Framework

令 $D=\{(X_i,Y_i)\}_{i=1}^n$ 為 Training observations，$\hat f_D$ 為估計函數。Regression 輸出連續勝率；Classification 估計機率 $p(x)=P(Y=1\mid X=x)$ 與類別。一般風險為

$$R(f)=\mathbb E[L(Y,f(X))],\qquad R^*=\inf_f R(f).$$

Expected Prediction Error 是在指定未來資料分布下的預期 Loss；有限 Test 平均只是特定後續賽季的觀測估計。Bayes Risk 取決於未知真分布，不能把本研究最低分數直接稱 Bayes Risk。

### 4.1 Conditional Expectation under Squared Error

固定 $X=x$，令 $m(x)=E[Y\mid X=x]$，任何常數決策 $a$ 皆滿足

$$E[(Y-a)^2\mid x]=E[(Y-m(x))^2\mid x]+(m(x)-a)^2,$$

因 $E[Y-m(x)\mid x]=0$ 使交叉項消失。第一項不隨 $a$ 改變，故 $a^*=m(x)$。此為所有可測函數中的理論最優規則；Linear Regression 只在有限線性函數類別內估計，並不保證恢復真實 $m(x)$。

### 4.2 Bayes Classifier and Probability Losses

Binary 0–1 Loss 下，預測 1 的 conditional risk 為 $1-p(x)$，預測 0 為 $p(x)$，故等成本 Bayes Rule 為 $1\{p(x)\ge 1/2\}$，Bayes conditional risk 為 $\min(p,1-p)$。不對稱成本時 threshold 可不同，但本研究事前固定 0.5，未以 Test 調 threshold。

若以機率 $q$ 作決策，conditional Log Loss 為 $-p\log q-(1-p)\log(1-q)$；導數為 $-p/q+(1-p)/(1-q)$，在 $q=p$ 達最低值（邊界取極限）。同理 conditional Brier Loss 為 $p(1-q)^2+(1-p)q^2=p(1-p)+(q-p)^2$，最優亦為 $p$。這說明估計 Posterior Probability 不等同僅追求分類正確率。

### 4.3 Bias–Variance Tradeoff

若 $Y=f^*(x)+\epsilon$，固定 $x$、$E[\epsilon\mid x]=0$、Variance 有限且未來 Noise 與 Training sample 獨立，則

$$E_{D,Y}[(Y-\hat f_D(x))^2\mid x]=\sigma^2(x)+\{E_D[\hat f_D(x)]-f^*(x)\}^2+\operatorname{Var}_D(\hat f_D(x)).$$

加減 $E_D\hat f_D(x)$ 後，零均值交叉項消失，得到 Noise、Squared Bias 與 Variance。這是標準條件下的恆等式；本研究沒有獨立重複抽樣估計三個分量，不能以一條 Training/Validation 曲線直接量出它們。NBA 比賽有球隊、對手及時間相依，季節分布亦可能不同。

過簡模型可能 Underfit；高複雜度模型能降低 Training Error，卻可能擬合 Noise 而 Overfit。Regularization、較大 K、限制 Tree Depth/Leaf Size、Boosting Learning Rate 是控制自由度的方法，不保證每次都降低 Test Error。Generalization 必須以未用於選模的後續資料評估，而非看 Training fit。

## Chapter 5. Feature Engineering

令 $R_{jt}$ 為 Team $j$ 在 Source Season $t$ 的 unique final-roster players，$K_{jt}\subseteq R_{jt}$ 為薪資已知者；$s_{it}$ 為年度參考 Salary，$w_{ip}\ge0$ 是 Position $p\in\{G,F,C\}$ 權重且合計 1。

$$P^{obs}_{jt}=\sum_{i\in K_{jt}}s_{it},\quad \bar P_t=\frac1{30}\sum_{j=1}^{30}P^{obs}_{jt},\quad PR_{jt}=P^{obs}_{jt}/\bar P_t.$$

$$RC_{jtp}=\frac{\sum_{i\in R_{jt}}w_{ip}}{|R_{jt}|},\quad PS_{jtp}=\sum_{i\in K_{jt}}w_{ip}s_{it},\quad SS_{jtp}=PS_{jtp}/P^{obs}_{jt}.$$

Roster Composition 衡量「人數位置配置」，Position Salary Share 衡量「已知薪資的位置配置」；薪資高的少數 Guard 可有低人數比例但高薪資比例。分子分母採同 cohort 與薪資口徑，不把 Dead Cap 混入位置分母。未知薪資不填 0，故 $P^{obs}$ 與 $SS$ 都可能受缺漏影響；Unknown Position 目前為零不代表未知 Salary 為零。

Payroll Ratio 用 Source Season 聯盟平均作 contextual normalization；例如（**示意值，非實驗資料**）小計 120、聯盟平均 100，Ratio 為 1.2。這不等於 Salary Cap Ratio，也不代表超過 Tax Threshold 20%。來源期聯盟平均是變數定義，不是在 Target Test 上估計 StandardScaler。

$$WP_{jt}=W_{jt}/G_{jt},\qquad \Delta Z_g=Z_{home,t}-Z_{away,t}.$$

對 Experiment A，Features 是上述 Season $t$ 變數、Target 為 $WP_{j,t+1}$。對 B，年度 predictors 均為 Home–Away Difference。動態資料以 $H_j(g)=\{h:date(h)<date(g),\ h\text{ is a completed same-season regular game of }j\}$ 定義：

$$CWP_j(g)=\frac{\sum_{h\in H_j(g)}Win_{jh}}{|H_j(g)|},\quad R_kWP_j(g)=\frac{\sum_{h\in Last_k(H_j(g))}Win_{jh}}{\min(k,|H_j(g)|)},\ k=5,10.$$

無同季歷史時分母為零，保留 NA，並設 $N_j(g)=1\{|H_j(g)|=0\}$；不把首場當 0% 勝率。Rest Days 為比賽日期減前次同季 Regular Season 比賽日期再減 1；首場仍 NA，不假裝含季前、季後及傷病的完整休息。兩隊 Difference 只要任一方無歷史便可為 NA，交給當前 fit pool median 處理，兩個 flags 保留。未發現同隊同日多場的模糊排序；若有，date-only 不能以 ID 猜時間。

| Block | Actual Variables | Source / Implementation | Missingness / Availability |
|---|---|---|---|
| A Historical | `lag_winning_percentage` | Previous source-season wins/games | Prior completed season; no target-season final WP |
| B Historical | `lag_winning_percentage_difference` | Difference of prior WP | Same chronology |
| B Current History | `pregame_cumulative_wp_difference`, `pregame_recent5_wp_difference`, `pregame_recent10_wp_difference` | Strict earlier-date results; windows up to 5/10, minimum 1 | NA at opening; fit-only median |
| B Rest | `rest_days_difference` | Home minus away calendar rest | NA without prior regular game |
| B Flags | `home_no_current_season_history`, `away_no_current_season_history` | 0/1 indicators defined above | Known before game; not salary imputation |
| Payroll | A `lag_payroll_ratio`; B suffix `_difference` | Known annual subtotal / source league mean | Partial totals retained and flagged |
| Roster | A `lag_guard_roster_proportion`, `lag_forward_roster_proportion`; B differences | Unique roster players and fractional positions | Source snapshot vintage unproven |
| Salary Share | A `lag_guard_salary_share`, `lag_forward_salary_share`; B differences | Same known salary cohort in numerator/denominator | Unknown amount not inferred |

完整 $RC_G+RC_F+RC_C=1$，且薪資 Share 在該已知 cohort 亦加總 1，因此含 Intercept 只用 G/F，省略 C；C 的分量仍保存作稽核。不能將提高 G 但其他兩類完全不變當作合法 composition intervention。原資料中有 Salary Cap Ratio 等欄位，但不在凍結 Features 中，未宣稱做過該 ablation。

每個 Pipeline 依序 `SimpleImputer(strategy='median', keep_empty_features=True)`、`StandardScaler`、Estimator。$z_{ik}=(\tilde x_{ik}-\mu_k)/\sigma_k$，median、$\mu_k$ 及 $\sigma_k$ 只由當前 Training pool 估計，Validation/Test 只 transform。StandardScaler 採 fit pool 的 population-standard-deviation convention。Trees 不必 scaling，但沿用相同 deterministic preprocessing。Player Salary 本身未被 median 補值；補的是模型 Feature matrix 的 NA。實作見 [Phase 1](prepare_prediction_stage1.py) 與 [Phase 2](run_prediction_phase2.py)。

## Chapter 6. Lagged Prediction and Temporal Data Leakage

Contemporaneous Analysis 以當季完整年度配置解釋同季戰績；如果名單或薪資已包含季中調整與季末資訊，這不是季前 Prediction。新版以 $X_{jt}\to Y_{j,t+1}$，B 再加入嚴格賽前的當季已完成結果。

```mermaid
flowchart LR
    S[Source season t final reference data] --> L[Lag by team ID]
    L --> X[Features for target season t plus 1]
    P[Strictly earlier completed games] --> B[Pregame history for Experiment B]
    X --> M[Frozen estimator]
    B --> M
    M --> Y[Predicted value or probability]
    Y --> E[Evaluate after outcome occurs]
```

例如預測 2024–25 使用 2023–24 年度 Features，不使用 2024–25 季末 Salary 或勝率。2024–25 的 74 筆缺薪資因此不是這次 Test 的年度 predictor 缺漏；Test 來源期只有一個有缺薪資的 Team-season，影響其 82 場，而非依當季缺薪資刪除 Detroit。

Temporal Data Leakage 包含 Target-season final standings、當場／未來比分、未 Shift 的 rolling mean、以全部資料估 Scaler/Imputer，以及拿 Test 選 Features/Hyperparameters。以先開全表再事後過濾也不如分檔白名單嚴格；Phase 2 透過讀取白名單隔離 Test Features/Labels。

然而 Source Season 標籤較早，只證明 economic-time alignment，不證明該檔案在當年已公開。Roster 來源快照於 2026 取得，歷史修訂／publication-vintage gate 仍未證實。因此研究只能稱 **Retrospective Out-of-sample Prediction**，不是已驗證的真實賽前部署。B 是 rolling game-day forecast：已完成 Test 比賽可更新下一場 history state，但不更新模型、前處理、校準器或 threshold，亦非季初一次預測整季。


### Fig-02 — Research Framework

![Research Framework](results/prediction_phase3_20261207_v2/figures/02_research_framework.png)

**Dataset Split:** Design; no performance estimate. **Axes / Reading:** 箭頭由先前年度特徵／Strict Pregame History 流向凍結設定、Development Refit 與 Test；無數值座標。 區分資料、估計、選擇與評估，不能把框架本身當成效果證據。

## Chapter 7. Feature Set Experiments

| Feature Set | Definition | A Predictors | B Predictors |
|---|---|---|---|
| F0 | Historical Performance | 1 | 7 |
| F1 | F0 + Payroll | 2 | 8 |
| F2 | F0 + Roster | 3 | 9 |
| F3 | F0 + Salary Share | 3 | 9 |
| F4 | F0 + Payroll + Roster | 4 | 10 |
| F5 | F0 + Payroll + Salary Share | 4 | 10 |
| F6 | F0 + Roster + Salary Share | 5 | 11 |
| F7 | All Features | 6 | 12 |

各 Feature Sets 共用相同 split 與 rows。無 Feature 的 Mean/Prior Baseline 另列；A Persistence 雖不估係數，仍使用前季勝率，不是完全無資訊基準。

對同家族 $m$，定義 $\Delta_{m,F}=Loss(m,F)-Loss(m,F0)$；負值表示觀測改善。Historical Performance Baseline 防止把已反映在歷史實力的薪資訊息誤認成獨立新增價值。跨家族比較（例如 Linear/F0 與 RF/F7）同時更改模型與變數，不能單獨歸因 Feature Effect。

本研究重點同家族 F0/F7。Primary Linear 與 LDA 的 Hyperparameters 在各 F sets 相同，該對照較直接；其他家族原本可各自選不同 Hyperparameters，`same_hyperparameters_as_F0` 已標示，此時比較的是不同特徵下的凍結估計流程，不是保持所有學習設定不變的純變數效應，更非因果作用。

## Chapter 8. Experimental Design

| Role | Season | A Rows | B Games |
|---|---|---|---|
| Initial history | 2020–21 | 0 | 0 |
| Training targets | 2021–22 / 2022–23 | 60 | 2460 |
| Validation target | 2023–24 | 30 | 1230 |
| Development refit | 2021–22 to 2023–24 | 90 | 3690 |
| Final Test target | 2024–25 | 30 | 1230 |

Training 用於估計參數、median 與 scaler；Validation 比較有限候選、選擇 Hyperparameters/Model/Feature Set；Testing 在凍結後僅評估。Season-based split 比 Random Split 更符合「較早資料預測後季」目標，也避免同一年度配置跨 train/test 的不實便利，但不能消除 team/time dependence 或 snapshot-vintage 問題。

Phase 2 固定 Seed 42、CPU 單執行緒與有限 grid；A 以 Validation RMSE、B 以 Validation Log Loss 選擇。差距不超過 $10^{-6}$ 視為 numerical tie，B 輔以 AUC 及較簡模型。預先給定 absolute loss difference ≤0.005 的 competitive rule 是簡潔性偏好，不是 equivalence test。

凍結檔保存 132 組 model×Feature Set 設定，主模型 A Linear/F7、B LDA/F7 不再改動。Phase 3 一般模型以 90/3,690 development rows 重估 preprocessing 與模型參數；SVM 例外依原流程，base/imputer/scaler fit 前兩季 2,460、sigmoid calibration fit 2023–24 的 1,230，然後固定評估 Test。

所有主模型與預定 sensitivity fits 在 Test 解鎖前完成。Test 不用於 Feature Selection、Preprocessing Parameter Estimation、調參、Threshold 或 Model Selection。更早描述性研究曾檢視 2024–25 outcomes，因此不宣稱這是整個專案絕對從未看過的 pristine Test；Phase 2 未用其選模的工作流限制仍成立。


### Fig-01 — Temporal Train / Validation / Test Timeline

![Temporal Train / Validation / Test Timeline](results/prediction_phase3_20261207_v2/figures/01_train_validation_test_timeline.png)

**Dataset Split:** Design; no performance estimate. **Axes / Reading:** 時間向右，方塊為初始歷史、Training、Validation、Test；無數值 Y-axis。 展示年度角色與 final development refit，不是模型績效；時間較早不證明資料當年已發布。

## Chapter 9. Experiment A — Next-season Winning Percentage Prediction

目標 $Y_{j,t+1}=W_{j,t+1}/G_{j,t+1}$，估計 $E[Y_{j,t+1}\mid X_{jt}]$，以 Training 擬合並用 Validation RMSE 比較。以下逐一說明九種實際方法；全數成功，沒有以缺失方法補造分數。模型使用同一 temporal split；全部實際設定見 [Selected Models](results/prediction_phase2_20261206_v3/selected_models.json)。
（Section 7）

### A1 Mean Baseline／A2 Previous-season WP（Weeks2/4；ESL2/7）

$\hat f(x)=\bar y_{fit}$ 最小化constant function class的empirical SSE；persistence為 $\hat y_{j,t+1}=WP_{jt}$，沒有fitted slope。前者無features，後者使用歷史勝率但不估slope，不能與Linear/F0視為相同模型。優點是透明、低variance；限制是未捕捉變動、persistence可能延續前季noise。沒有hyperparameters。

### A3 Linear Regression（Week3；ESL3）

$$
\hat\beta=\arg\min_{\beta_0,\beta}\sum_i(y_i-\beta_0-z_i^T\beta)^2,\quad
\hat f(x)=\hat\beta_0+z(x)^T\hat\beta.
$$

線性conditional mean是working approximation；Gaussian/homoscedasticity不是計算OLS point predictions的必要條件，本研究不做傳統iid係數p-values。優點是小樣本可解釋；限制是非線性、相關features及extrapolation，預測可能超出[0,1]。主設定F7含6個predictors、intercept，共7個線性參數，非60/90個「獨立薪資效果」。

### A4 Ridge／A5 Lasso（Week3；ESL3 §3.4）

$$
\hat\beta_R=\arg\min\{\mathrm{SSE}+\alpha\|\beta\|_2^2\},\quad
\hat\beta_L=\arg\min\{\tfrac1{2n}\mathrm{SSE}+\alpha\|\beta\|_1\}.
$$

intercept不penalize；features先用fit pool StandardScaler。Ridge shrinkage降低不穩定性但增加bias；Lasso可產生sparsity，相關predictors可能互相替代，不等於選出真因果變數。兩套objective scaling不同，不直接比較alpha數值大小。家族代表F7：Ridge alpha=.1；Lasso alpha=.001,max_iter=10000；所有F sets實際設定見凍結CSV。

### A6 KNN Regression（Weeks2b/7；ESL2/13）

$$
\hat f(x)=k^{-1}\sum_{i\in N_k(z(x))}y_i.
$$

uniform weights，距離為fit-scaled Euclidean；需要局部鄰近代表性。小k較靈活但variance可能高，維度增加鄰域稀疏；不外推出observed neighbor targets範圍。代表F1/k10；其他F sets k5/10/20由原Validation凍結，不能把不同k的F0/F7差全當純feature改變。

### A7 CART Regression（Week8；ESL9 §9.2）

$$
\hat f(x)=\sum_{m=1}^M c_m\mathbf1(x\in R_m),\quad
c_m=\mathrm{mean}_{i:x_i\in R_m}y_i.
$$

greedy recursive splits降低child SSE，不是全域最優tree搜尋；leaf mean最小化該leaf的SSE。代表F1 depth3/min_samples_leaf5。可捕捉interaction、不需線性均值假設；限制是小樣本不穩定、piecewise constant及boundary跳躍。使用depth/leaf限制，沒有執行額外cost-complexity pruning或新alpha search，不把教材介紹等同本輪實作。

### A8 Random Forest Regressor（Week12–13；ESL15/16）

$$
\hat f_{RF}(x)=B^{-1}\sum_{b=1}^B T_b(x).
$$

bootstrap Training rows、平均弱樹，通常降低variance但不保證較低Test loss。代表F5：200 trees,depth3,leaf5。**本實作Regression max_features=1.0，每次split可用全部features；不能宣稱這個Regression版本使用sqrt feature subsampling。** 樹的差異主要來自bootstrap及可能的tie隨機性。年資料僅90 development rows、相依及weak incremental signal可能限制收益，這是可能解釋，不是已識別機制。

### A9 XGBoost Regressor（Week12–13／ESL10/16的延伸實作）

$$
\hat y_i=F_0+\sum_{b=1}^B\eta f_b(z_i),\quad
\mathcal L=\sum_i\ell(y_i,\hat y_i)+\sum_b\Omega(f_b),\quad
\Omega(f)=\gamma T+\tfrac\lambda2\sum_{j=1}^T w_j^2.
$$
$$
\tilde{\mathcal L}_b=\sum_i[g_i f_b(x_i)+\tfrac12h_i f_b(x_i)^2]+\Omega(f_b),\qquad
w_j^*=-G_j/(H_j+\lambda)\quad(\text{fixed tree; zero L1 penalty}).
$$

reg:squarederror對應平方loss；hist是近似split search，不聲稱全域最優。代表F1：100 trees,depth1,eta=.03,lambda10,CPU hist。優點是逐步改善additive fit及interaction；限制是樣本不足、overfitting／hyperparameter sensitivity。無early stopping。XGBoost不是2009 ESL原書的具體套件；陳述general boosting原理，不假稱已精讀其完整論文。


### Actual Training, Validation and Final Testing

下表是每一家族依 Validation 預先挑出的代表，非 Test 挑出的 winner；四欄的 fit pool 不同，不能把全部稱同一模型的一次訓練曲線。
| model | feature_set | phase2_train_RMSE | phase2_validation_RMSE | development_apparent_RMSE | test_RMSE |
|---|---|---|---|---|---|
| Mean Baseline | none | 0.129770 | 0.160803 | 0.140876 | 0.160123 |
| Previous-season WP Baseline | none | 0.119436 | 0.128097 | 0.122391 | 0.147388 |
| Linear Regression | F7 | 0.099960 | 0.126179 | 0.109106 | 0.134273 |
| Ridge Regression | F7 | 0.099961 | 0.126200 | 0.109106 | 0.134259 |
| Lasso Regression | F7 | 0.100050 | 0.126605 | 0.109184 | 0.133739 |
| KNN Regression | F1 | 0.099952 | 0.133564 | 0.114313 | 0.136992 |
| CART Regression | F1 | 0.087548 | 0.135615 | 0.102676 | 0.130191 |
| Random Forest Regressor | F5 | 0.086896 | 0.132304 | 0.098020 | 0.135431 |
| XGBoost Regressor | F1 | 0.096871 | 0.138755 | 0.109363 | 0.137054 |

主 Linear/F7 的六個 predictors 為 lag WP、Payroll Ratio、G/F Roster Proportions、G/F Salary Shares；另有 Intercept。以標準化資料作 OLS，未估傳統 iid p-values。最終 RMSE 0.134273、MAE 0.104905、$R^2=0.296813$，Mean Prediction Error（predicted−actual）為 −0.005230。預先規則保留 raw predictions 不 clip；所有凍結 A 配置 Test 預測均沒有超出 [0,1]，不是事後 clipping 得到的結果。

RMSE 約為勝率 13.43 percentage points，不表示每隊都偏差此值；MAE 約 10.49 percentage points。Mean Error 接近零也不保證個別誤差小，因正負可抵銷。家族代表 RF/XGB 的 Test RMSE 高於 Linear，但不能推廣為所有非線性方法都較差。


### Saved Development-standardized Coefficients

| feature | standardized_coefficient |
|---|---|
| lag_winning_percentage | 0.072852 |
| lag_payroll_ratio | 0.018444 |
| lag_guard_roster_proportion | 0.009931 |
| lag_forward_roster_proportion | -0.015152 |
| lag_guard_salary_share | -0.024031 |
| lag_forward_salary_share | -0.008094 |

令 $Z$ 含 Intercept 與標準化 Features，OLS 的梯度為 $-2Z^T(y-Z\beta)$，normal equations 為 $Z^TZ\hat\beta=Z^Ty$；full-column-rank 時 $\hat\beta=(Z^TZ)^{-1}Z^Ty$。實際數值解由套件穩定線性代數計算，不表示直接對矩陣作不穩定反矩陣。上表是在 Development90 重新擬合後的 slope；例如 lag WP 係數約 .07285 是增加一個該 fit-pool SD 的條件預測變化，不是增加一單位勝率的 raw-scale效果。Intercept與Scaler須從完整pipeline重建預測，不能只拿這張slope表代替模型。

## Chapter 10. Experiment B — Game-level Win/Loss Prediction

Target $Y_g=1$ 表示 Home-designated Team 贏球；每個模型輸出 $\hat p_g$ 與 $\hat y_g=1\{\hat p_g\ge0.5\}$。Decision Boundary 決定機率達 threshold 的區域，Decision Score 則未必為 Posterior Probability。以下十一項方法（Historical Baseline 與同規格 Logistic 的證據不重複計算）均為實際執行，QDA 的 Training sample/rank/condition gates 通過。
（Section 8）

### B1 Majority Class + Prior／B2 Historical Performance Baseline（Weeks4/5；ESL2/4）

$\hat p_0=\sum y_i/n$，class以0.5判定，不能用hard class 0/1當唯一probability輸出。Historical baseline是固定Logistic/F0,C=1，不是raw previous-WP difference直接等於win probability；與同規格Logistic candidate不是獨立兩項證據。constant prior假設無feature effect；historical模型仍受線性log-odds限制。

### B3 Logistic Regression（Week8；ESL4 §4.4）

$$
p_\beta(x)=\frac1{1+e^{-(\beta_0+z^T\beta)}},\quad
\hat\beta=\arg\min\left\{\sum_i\ell_{log}(y_i,p_\beta(x_i))+\frac1{2C}\|\beta\|_2^2\right\}.
$$

此為local sklearn1.7.2/lbfgs、等權重的等價objective，亦可除以n寫average loss加 $1/(2Cn)$ penalty；intercept不penalize。代表F7/C10,max_iter2000；historical基準C1。模型假設線性log-odds，不要求features marginally Gaussian。可解釋及有界機率，限制為misspecification與相關features；estimated posterior不是已知真值。

### B4 LDA／B5 QDA（Weeks5/8；ESL4 §4.3）

$$
P(Y=k\mid z)=\frac{\pi_k\phi(z;\mu_k,\Sigma_k)}{\sum_l\pi_l\phi(z;\mu_l,\Sigma_l)}.
$$
$$
\delta_k^{LDA}(z)=z^T\Sigma^{-1}\mu_k-\tfrac12\mu_k^T\Sigma^{-1}\mu_k+\log\pi_k,
$$
$$
\delta_k^{QDA}(z)=-\tfrac12\log|\Sigma_k|-\tfrac12(z-\mu_k)^T\Sigma_k^{-1}(z-\mu_k)+\log\pi_k.
$$

LDA共用covariance→linear boundary；QDA各類covariance→quadratic boundary。屬Gaussian generative density estimation後的Bayes rule，不是直接以Validation Log Loss fit參數。LDA/F7 solver=lsqr、shrinkage=auto，可能以regularized covariance改善穩定性；QDA代表F0/reg_param=.5，scaled空間近似 $\hat\Sigma_{k,\alpha}=(1-\alpha)\hat\Sigma_k+\alpha I$。Gaussian／shared-covariance是working assumptions；LDA可能欠擬合，QDA參數多、covariance不穩。本輪QDA各類n>d+5、full rank及condition≤1e8的fit-pool gates皆通過，不用Test covariance決定可否執行。

### B6 KNN Classifier（Week7；ESL13）

$\hat p(x)=k^{-1}\sum_{i\in N_k(z(x))}\mathbf1(y_i=1)$，class用固定.5。代表F7/k75、uniform weights；所有已凍結B F sets k75。無parametric density假設，但依賴局部平滑及distance definition，可能有curse of dimensionality與不校準的local class fractions。不是新fit的probability calibrator。

### B7 CART Classifier（Week8；ESL9）

leaf probability為該leaf的Training class fraction，split criterion為Gini $G(R)=1-\sum_k\hat p_{k,R}^2$，選split減少weighted child impurity；**不是直接最小化Test/Validation Log Loss**。代表F0/depth3/leaf50。優點interaction與規則可視化；缺點variance及piecewise probabilities。評估仍按凍結Log Loss規則，未增加pruning。

### B8 Linear SVM／B9 RBF SVM（Week9；ESL12）

以 $u_i=2y_i-1\in\{-1,1\}$：
$$
\min_{w,b,\xi}\frac12\|w\|^2+C\sum_i\xi_i,\quad
u_i(w^T\varphi(z_i)+b)\ge1-\xi_i,\quad\xi_i\ge0.
$$

Linear kernel $K(z,z')=z^Tz'$；RBF $K(z,z')=e^{-\gamma\|z-z'\|^2}$。gamma=scale從base-fit資料估計 $1/(d\operatorname{Var}(Z))$。代表Linear/F6 C1；RBF/F5 C.1,gamma=scale；SVC probability=False。Margin score不是posterior。

$$
\hat p(s)=\frac1{1+e^{as+b}},\quad
\min_{a,b}\sum_{i\in calibration}\ell_{log}(\tilde y_i,\hat p(s_i)).
$$

sigmoid calibration使用local sklearn的Platt-style smoothed targets：positive $(n_1+1)/(n_1+2)$、negative $1/(n_0+2)$。這點由local source核對，沒有宣稱閱讀原Platt論文。Phase2 base2021–22、calibration2022–23、Validation2023–24；Phase3 base前兩季、calibration2023–24、Test2024–25。FrozenEstimator確保校準不refit base/imputer/scaler。非線性／margin控制是優點；概率需校準、calibration角色使用不同樣本數、RBF解釋困難是限制。

### B10 Random Forest Classifier（Week12–13；ESL15/16）

$\hat p_{RF}(x)=B^{-1}\sum_b\hat p_b(x)$ 是tree probability平均，不一定等於hard tree votes的比例。代表F2：200 trees,depth5,leaf30,max_features=sqrt；classification此處確實有random feature subsets。bootstrap與subsampling降低tree correlation，但平均不保證probability calibration。較低Training loss不必然更低Final Test。

### B11 XGBoost Classifier（Week12–13；ESL10/16延伸）

additive margin $F_B(x)=F_0+\sum_b\eta f_b(x)$，$p(x)=\sigma(F_B(x))$，以binary:logistic之Bernoulli log loss及上述tree regularization訓練。代表F2：100 trees,depth2,eta.03,lambda10,CPU hist；max_depth／C等只沿用Phase2，沒有本輪搜尋。可捕捉非線性／interaction但可能受小訊號、sample／shift限制，不因套件名稱預設優於LDA。


### LDA versus Logistic Regression: Estimation Details

Logistic 對 $P(Y\mid X)$ 直接建線性 log-odds，Bernoulli likelihood 為 $\prod_i p_i^{y_i}(1-p_i)^{1-y_i}$，負 log 後得到 Log Loss 加 penalty；以數值最佳化估計。LDA 先估 $\pi_k$、$\mu_k$ 與 shared covariance，再由 Bayes theorem 得 posterior。標準 pooled estimator 可寫 $\sum_k\sum_{i:y_i=k}(z_i-\hat\mu_k)(z_i-\hat\mu_k)^T/(n-K)$；本實作 `lsqr/shrinkage=auto` 使用套件的 class covariance weighting 與自動 shrinkage，而非假裝直接套此無收縮公式。

LDA 的 class conditional Gaussian 與 shared covariance 是 working assumptions；Logistic 不要求 marginal X Gaussian。當 LDA 假設近似成立時兩者皆有線性 log-odds，但有限樣本估計方式不同。QDA 每類估不同 covariance，boundary 可二次，參數與不穩定性更多；reg_param=.5 的家族代表較保守，但不因此保證勝過 LDA。

主 LDA/F7 使用 12 predictors、`solver='lsqr', shrinkage='auto'`，以 development data 估 priors/means/covariance。它不需要對 probability 再用 Validation 擬合額外校準器。SVM 的 sigmoid calibration 則有明確獨立時間 block，不能將 SVM margin 當機率或把 `probability=True` 的隨機內部 CV 冒充該流程。

### Actual Training, Validation and Final Testing
| model | feature_set | phase2_train_Log_Loss | phase2_validation_Log_Loss | development_apparent_Log_Loss | test_Log_Loss |
|---|---|---|---|---|---|
| Majority Class + Training Prior Baseline | none | 0.685391 | 0.690169 | 0.686901 | 0.689575 |
| Logistic Regression | F7 | 0.647160 | 0.630119 | 0.640831 | 0.628584 |
| KNN Classifier | F7 | 0.642582 | 0.634630 | 0.636029 | 0.632295 |
| LDA | F7 | 0.647221 | 0.629941 | 0.640875 | 0.628417 |
| QDA | F0 | 0.675549 | 0.659553 | 0.659461 | 0.647476 |
| CART Classifier | F0 | 0.638861 | 0.632850 | 0.635160 | 0.640955 |
| RBF SVM | F5 | 0.649927 | 0.642135 | 0.644876 | 0.641030 |
| Random Forest Classifier | F2 | 0.621123 | 0.631428 | 0.619247 | 0.625891 |
| XGBoost Classifier | F2 | 0.636378 | 0.632865 | 0.632683 | 0.630021 |
| Linear SVM | F6 | 0.650374 | 0.636049 | 0.643299 | 0.631280 |
| Historical Performance Baseline | F0 | 0.648813 | 0.631853 | 0.642468 | 0.626717 |

主 LDA/F7 最終 Accuracy 0.651220、Precision 0.653846、Recall 0.762332、Specificity 0.518717、F1 0.703934、AUC 0.697277、Log Loss 0.628417、Brier 0.219332。ROC 排序能力不是校準完美的證明；較高 Recall 與較低 Specificity 顯示固定 threshold 下兩類錯誤不對稱。


### Saved Development-standardized Coefficients

| feature | standardized_coefficient |
|---|---|
| lag_winning_percentage_difference | 0.256344 |
| pregame_cumulative_wp_difference | 0.346953 |
| pregame_recent5_wp_difference | 0.023496 |
| pregame_recent10_wp_difference | 0.045462 |
| rest_days_difference | 0.131291 |
| home_no_current_season_history | 0.089568 |
| away_no_current_season_history | -0.083302 |
| lag_payroll_ratio_difference | 0.085900 |
| lag_guard_roster_proportion_difference | 0.033459 |
| lag_forward_roster_proportion_difference | -0.074789 |
| lag_guard_salary_share_difference | -0.095933 |
| lag_forward_salary_share_difference | -0.015585 |

LDA表為標準化空間的線性discriminant/log-odds係數；對應shared/shrunk covariance與Development priors，不是每個變數獨立的因果效果。需同時保留intercept及preprocessing才能重建機率。與OLS係數單位不同，不能直接比較大小。

## Chapter 11. Evaluation Metrics

### Regression Metrics

令 $r_i=y_i-\hat y_i$，$\bar y_{eval}$ 為 evaluation targets 的平均：

$$SSE=\sum_i r_i^2,\quad MSE=\frac{SSE}{n},\quad RMSE=\sqrt{MSE},\quad MAE=\frac1n\sum_i|r_i|,$$

$$R^2=1-\frac{SSE}{\sum_i(y_i-\bar y_{eval})^2},\quad MPE=\frac1n\sum_i(\hat y_i-y_i).$$

SSE 隨樣本數改變；MSE 對大誤差平方懲罰；RMSE 回到勝率尺度，故作 A 的主要 Validation 指標。MAE 較不放大極端誤差。$R^2<0$ 表示 SSE 超過 evaluation-mean constant 的誤差，不是計算錯誤；其分母使用 evaluation mean 是 metric 定義，不代表模型拿 Test mean 作 predictor。若 targets 全相同，分母為零須另記不可用情況。

**示意值，非實驗結果：** targets (0.4,0.6)、predictions (0.5,0.5)，SSE=.02、MSE=.01、RMSE=.1、MAE=.1、$R^2=0$。

### Classification Metrics and Worked Confusion Matrix

| Actual / Predicted | Away Win (0) | Home Win (1) |
|---|---:|---:|
| Away Win (0) | TN = 291 | FP = 270 |
| Home Win (1) | FN = 159 | TP = 510 |

以上為 **實際 LDA/F7 Final Test**，不是示意。$n=1230$、positive=Home Win、threshold=.5，rows actual、columns predicted。

$$Accuracy=\frac{TP+TN}{n},\quad Precision=\frac{TP}{TP+FP},\quad Recall=TPR=\frac{TP}{TP+FN},$$

$$Specificity=\frac{TN}{TN+FP},\quad FPR=\frac{FP}{TN+FP},\quad F1=\frac{2TP}{2TP+FP+FN}.$$

因此 Accuracy=(291+510)/1230=65.12%。Precision 是預測 Home Win 者中實際勝利比例；Recall 是實際 Home Win 被抓到比例；Specificity 是實際 Away Win 被判對比例。Precision/Recall/F1 零分母依程式為 0，Specificity 無分母留 NA。

ROC Curve 改變 threshold 繪 $(FPR,TPR)$；AUC 可寫 $P(S^+>S^-)+\tfrac12P(S^+=S^-)$，衡量 ranking，不固定單一分類 threshold，也不是 probability calibration。

$$LogLoss=-\frac1n\sum_i[y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)],\quad Brier=\frac1n\sum_i(y_i-\hat p_i)^2.$$

Log Loss 對錯誤且極有信心的預測懲罰較大，故 B 用它選 probability model；數值計分固定 $\epsilon=10^{-15}$，不改 raw probabilities。Brier 有界並衡量整體 probability quality，但非純 calibration 指標。

**示意值：** 真值為 1，p=.51 與 p=.99 都分類正確，但 Log Loss 約 .673 與 .010，不是同等機率品質。AUC 對保持排序的單調變換可不變，變換後的機率卻可能更不校準。

Calibration Curve 使用預先固定五個 probability bins，橫軸 $\bar p_b=\sum_{i\in B_b}p_i/|B_b|$、縱軸 $\bar y_b=\sum_{i\in B_b}y_i/|B_b|$，並保留每 bin count。接近 identity line 僅為該有限樣本的診斷，不能證明真實 posterior；bins 稀疏及 team dependence 亦限制判讀。

## Chapter 12. Hyperparameter Tuning and Model Selection

Phase 2 共 300 次有限候選評估（A 138、B 162），成功 300、skipped 0；132 個 model×F 組合選出各自設定，沒有反覆擴大 grid、Test early stopping 或 threshold search。候選 grid 如下，數值直接從保存的 search CSV 擷取，列出的不同參數 dict 是有限組合，而不是任意 Cartesian Product。
| Experiment | Model | Candidate_Parameters | Evaluations |
|---|---|---|---|
| A | Mean Baseline | {} | 1 |
| A | Previous-season WP Baseline | {} | 1 |
| A | Linear Regression | {} | 8 |
| A | Ridge Regression | {"alpha": 0.1}; {"alpha": 1.0}; {"alpha": 10.0} | 24 |
| A | Lasso Regression | {"alpha": 0.001, "max_iter": 10000}; {"alpha": 0.01, "max_iter": 10000}; {"alpha": 0.1, "max_iter": 10000} | 24 |
| A | KNN Regression | {"n_neighbors": 5, "weights": "uniform"}; {"n_neighbors": 10, "weights": "uniform"}; {"n_neighbors": 20, "weights": "uniform"} | 24 |
| A | CART Regression | {"max_depth": 1, "min_samples_leaf": 5}; {"max_depth": 2, "min_samples_leaf": 5}; {"max_depth": 3, "min_samples_leaf": 5} | 24 |
| A | Random Forest Regressor | {"max_depth": 2, "min_samples_leaf": 5, "n_estimators": 200, "n_jobs": 1}; {"max_depth": 3, "min_samples_leaf": 5, "n_estimators": 200, "n_jobs": 1} | 16 |
| A | XGBoost Regressor | {"device": "cpu", "learning_rate": 0.03, "max_depth": 1, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"}; {"device": "cpu", "learning_rate": 0.03, "max_depth": 2, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"} | 16 |
| B | Majority Class + Training Prior Baseline | {} | 1 |
| B | Logistic Regression | {"C": 0.1, "max_iter": 2000}; {"C": 1.0, "max_iter": 2000}; {"C": 10.0, "max_iter": 2000} | 24 |
| B | KNN Classifier | {"n_neighbors": 15, "weights": "uniform"}; {"n_neighbors": 35, "weights": "uniform"}; {"n_neighbors": 75, "weights": "uniform"} | 24 |
| B | LDA | {"shrinkage": "auto", "solver": "lsqr"} | 8 |
| B | QDA | {"reg_param": 0.1}; {"reg_param": 0.5} | 16 |
| B | CART Classifier | {"max_depth": 2, "min_samples_leaf": 50}; {"max_depth": 3, "min_samples_leaf": 50}; {"max_depth": 4, "min_samples_leaf": 50} | 24 |
| B | RBF SVM | {"C": 0.1, "gamma": "scale", "kernel": "rbf", "probability": false}; {"C": 1.0, "gamma": "scale", "kernel": "rbf", "probability": false} | 16 |
| B | Random Forest Classifier | {"max_depth": 3, "min_samples_leaf": 30, "n_estimators": 200, "n_jobs": 1}; {"max_depth": 5, "min_samples_leaf": 30, "n_estimators": 200, "n_jobs": 1} | 16 |
| B | XGBoost Classifier | {"device": "cpu", "learning_rate": 0.03, "max_depth": 1, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"}; {"device": "cpu", "learning_rate": 0.03, "max_depth": 2, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"} | 16 |
| B | Linear SVM | {"C": 0.1, "kernel": "linear", "probability": false}; {"C": 1.0, "kernel": "linear", "probability": false} | 16 |
| B | Historical Performance Baseline | {"C": 1.0, "max_iter": 2000} | 1 |

完整 [300 Candidate Results](results/prediction_phase2_20261206_v3/hyperparameter_search_results.csv) 保留 params、seed、execution time、Training/Validation metrics；[132 Frozen Settings](results/prediction_phase2_20261206_v3/selected_models.json) 保留選定 Features 與規則。Training-versus-Validation Error、K/Depth/Regularization curves 是診斷，不是 bias–variance 三項的直接估計。

各家族完整 Validation 代表結果已在 Chapter 9/10 四分割表呈現；所有 model×F 的完整 Validation 結果另外提供 [Regression](results/prediction_phase2_20261206_v3/regression_train_val_results.csv) 與 [Classification](results/prediction_phase2_20261206_v3/classification_train_val_results.csv)。主 A Linear/F7 Validation RMSE 0.126179，Persistence 0.128097；主 B LDA/F7 Log Loss 0.629941，固定 Historical Logistic/F0/C1 為 0.631853。其差異不自動達統計顯著。

不要混淆經選參的 Logistic/F0 與固定 C1 Historical Baseline；它們可能不同。Validation winner 經多候選篩選可能有 selection optimism，只有一個 Validation season 也限制穩定性。因此保留主模型，Phase 3 僅 refit 已凍結設定；Test 排序改變不授權重選。


### Complete Frozen Validation Comparison

下表包含全部132組凍結 model×Feature Set。A Loss為RMSE、B為Log Loss，不跨Target比較數值大小。每組來自既有 `selected_models.json` 的原Training/Validation，非Final Refit的apparent scores。所有300候選（含未選中參數）另保存在前述CSV。

| Experiment | Model | Feature_Set | Candidate_ID | Training_Loss | Validation_Loss |
|---|---|---|---|---|---|
| A | Mean Baseline | none | A_Mean_Baseline_none_0 | 0.129770 | 0.160803 |
| A | Previous-season WP Baseline | none | A_Previous-season_WP_Baseline_none_0 | 0.119436 | 0.128097 |
| A | Linear Regression | F0 | A_Linear_Regression_F0_0 | 0.103554 | 0.130180 |
| A | Linear Regression | F1 | A_Linear_Regression_F1_0 | 0.102332 | 0.128684 |
| A | Linear Regression | F2 | A_Linear_Regression_F2_0 | 0.101999 | 0.129021 |
| A | Linear Regression | F3 | A_Linear_Regression_F3_0 | 0.102918 | 0.130464 |
| A | Linear Regression | F4 | A_Linear_Regression_F4_0 | 0.100834 | 0.127396 |
| A | Linear Regression | F5 | A_Linear_Regression_F5_0 | 0.101501 | 0.128282 |
| A | Linear Regression | F6 | A_Linear_Regression_F6_0 | 0.100918 | 0.127605 |
| A | Linear Regression | F7 | A_Linear_Regression_F7_0 | 0.099960 | 0.126179 |
| A | Ridge Regression | F0 | A_Ridge_Regression_F0_0 | 0.103554 | 0.130208 |
| A | Ridge Regression | F1 | A_Ridge_Regression_F1_0 | 0.102332 | 0.128703 |
| A | Ridge Regression | F2 | A_Ridge_Regression_F2_0 | 0.101999 | 0.129045 |
| A | Ridge Regression | F3 | A_Ridge_Regression_F3_0 | 0.102918 | 0.130491 |
| A | Ridge Regression | F4 | A_Ridge_Regression_F4_0 | 0.100834 | 0.127412 |
| A | Ridge Regression | F5 | A_Ridge_Regression_F5_0 | 0.101501 | 0.128301 |
| A | Ridge Regression | F6 | A_Ridge_Regression_F6_0 | 0.100919 | 0.127634 |
| A | Ridge Regression | F7 | A_Ridge_Regression_F7_0 | 0.099961 | 0.126200 |
| A | Lasso Regression | F0 | A_Lasso_Regression_F0_0 | 0.103559 | 0.130392 |
| A | Lasso Regression | F1 | A_Lasso_Regression_F1_0 | 0.102339 | 0.128858 |
| A | Lasso Regression | F2 | A_Lasso_Regression_F2_0 | 0.102011 | 0.129143 |
| A | Lasso Regression | F3 | A_Lasso_Regression_F3_0 | 0.102965 | 0.130582 |
| A | Lasso Regression | F4 | A_Lasso_Regression_F4_0 | 0.100870 | 0.127462 |
| A | Lasso Regression | F5 | A_Lasso_Regression_F5_0 | 0.101555 | 0.128531 |
| A | Lasso Regression | F6 | A_Lasso_Regression_F6_0 | 0.100958 | 0.127970 |
| A | Lasso Regression | F7 | A_Lasso_Regression_F7_0 | 0.100050 | 0.126605 |
| A | KNN Regression | F0 | A_KNN_Regression_F0_1 | 0.099099 | 0.135937 |
| A | KNN Regression | F1 | A_KNN_Regression_F1_1 | 0.099952 | 0.133564 |
| A | KNN Regression | F2 | A_KNN_Regression_F2_0 | 0.102314 | 0.143800 |
| A | KNN Regression | F3 | A_KNN_Regression_F3_0 | 0.100134 | 0.136846 |
| A | KNN Regression | F4 | A_KNN_Regression_F4_1 | 0.099319 | 0.144277 |
| A | KNN Regression | F5 | A_KNN_Regression_F5_2 | 0.107174 | 0.138011 |
| A | KNN Regression | F6 | A_KNN_Regression_F6_0 | 0.090417 | 0.138128 |
| A | KNN Regression | F7 | A_KNN_Regression_F7_0 | 0.094793 | 0.139356 |
| A | CART Regression | F0 | A_CART_Regression_F0_1 | 0.095459 | 0.140414 |
| A | CART Regression | F1 | A_CART_Regression_F1_2 | 0.087548 | 0.135615 |
| A | CART Regression | F2 | A_CART_Regression_F2_1 | 0.095459 | 0.140414 |
| A | CART Regression | F3 | A_CART_Regression_F3_1 | 0.095459 | 0.140414 |
| A | CART Regression | F4 | A_CART_Regression_F4_2 | 0.087548 | 0.135615 |
| A | CART Regression | F5 | A_CART_Regression_F5_2 | 0.087548 | 0.135615 |
| A | CART Regression | F6 | A_CART_Regression_F6_1 | 0.095459 | 0.140414 |
| A | CART Regression | F7 | A_CART_Regression_F7_2 | 0.087548 | 0.135615 |
| A | Random Forest Regressor | F0 | A_Random_Forest_Regressor_F0_0 | 0.095049 | 0.134998 |
| A | Random Forest Regressor | F1 | A_Random_Forest_Regressor_F1_0 | 0.092021 | 0.133307 |
| A | Random Forest Regressor | F2 | A_Random_Forest_Regressor_F2_0 | 0.093216 | 0.136109 |
| A | Random Forest Regressor | F3 | A_Random_Forest_Regressor_F3_0 | 0.093966 | 0.133865 |
| A | Random Forest Regressor | F4 | A_Random_Forest_Regressor_F4_0 | 0.090807 | 0.133556 |
| A | Random Forest Regressor | F5 | A_Random_Forest_Regressor_F5_1 | 0.086896 | 0.132304 |
| A | Random Forest Regressor | F6 | A_Random_Forest_Regressor_F6_0 | 0.092757 | 0.134962 |
| A | Random Forest Regressor | F7 | A_Random_Forest_Regressor_F7_0 | 0.090430 | 0.132853 |
| A | XGBoost Regressor | F0 | A_XGBoost_Regressor_F0_1 | 0.094840 | 0.139713 |
| A | XGBoost Regressor | F1 | A_XGBoost_Regressor_F1_0 | 0.096871 | 0.138755 |
| A | XGBoost Regressor | F2 | A_XGBoost_Regressor_F2_0 | 0.098481 | 0.141452 |
| A | XGBoost Regressor | F3 | A_XGBoost_Regressor_F3_1 | 0.092003 | 0.139148 |
| A | XGBoost Regressor | F4 | A_XGBoost_Regressor_F4_0 | 0.096622 | 0.139558 |
| A | XGBoost Regressor | F5 | A_XGBoost_Regressor_F5_0 | 0.096871 | 0.138755 |
| A | XGBoost Regressor | F6 | A_XGBoost_Regressor_F6_0 | 0.098481 | 0.141452 |
| A | XGBoost Regressor | F7 | A_XGBoost_Regressor_F7_0 | 0.096622 | 0.139558 |
| B | Majority Class + Training Prior Baseline | none | B_Majority_Class_plus_Training_Prior_Baseline_none_0 | 0.685391 | 0.690169 |
| B | Logistic Regression | F0 | B_Logistic_Regression_F0_2 | 0.648813 | 0.631830 |
| B | Logistic Regression | F1 | B_Logistic_Regression_F1_2 | 0.648240 | 0.631155 |
| B | Logistic Regression | F2 | B_Logistic_Regression_F2_2 | 0.648349 | 0.631411 |
| B | Logistic Regression | F3 | B_Logistic_Regression_F3_2 | 0.648359 | 0.632334 |
| B | Logistic Regression | F4 | B_Logistic_Regression_F4_2 | 0.647759 | 0.630619 |
| B | Logistic Regression | F5 | B_Logistic_Regression_F5_2 | 0.647764 | 0.631269 |
| B | Logistic Regression | F6 | B_Logistic_Regression_F6_2 | 0.647580 | 0.630777 |
| B | Logistic Regression | F7 | B_Logistic_Regression_F7_2 | 0.647160 | 0.630119 |
| B | KNN Classifier | F0 | B_KNN_Classifier_F0_2 | 0.642964 | 0.637438 |
| B | KNN Classifier | F1 | B_KNN_Classifier_F1_2 | 0.640661 | 0.636635 |
| B | KNN Classifier | F2 | B_KNN_Classifier_F2_2 | 0.642580 | 0.641070 |
| B | KNN Classifier | F3 | B_KNN_Classifier_F3_2 | 0.644477 | 0.636585 |
| B | KNN Classifier | F4 | B_KNN_Classifier_F4_2 | 0.642413 | 0.639325 |
| B | KNN Classifier | F5 | B_KNN_Classifier_F5_2 | 0.644548 | 0.634669 |
| B | KNN Classifier | F6 | B_KNN_Classifier_F6_2 | 0.646600 | 0.634671 |
| B | KNN Classifier | F7 | B_KNN_Classifier_F7_2 | 0.642582 | 0.634630 |
| B | LDA | F0 | B_LDA_F0_0 | 0.648906 | 0.631621 |
| B | LDA | F1 | B_LDA_F1_0 | 0.648331 | 0.630991 |
| B | LDA | F2 | B_LDA_F2_0 | 0.648428 | 0.631158 |
| B | LDA | F3 | B_LDA_F3_0 | 0.648441 | 0.632134 |
| B | LDA | F4 | B_LDA_F4_0 | 0.647840 | 0.630402 |
| B | LDA | F5 | B_LDA_F5_0 | 0.647845 | 0.631117 |
| B | LDA | F6 | B_LDA_F6_0 | 0.647639 | 0.630614 |
| B | LDA | F7 | B_LDA_F7_0 | 0.647221 | 0.629941 |
| B | QDA | F0 | B_QDA_F0_1 | 0.675549 | 0.659553 |
| B | QDA | F1 | B_QDA_F1_1 | 0.675429 | 0.662323 |
| B | QDA | F2 | B_QDA_F2_1 | 0.672857 | 0.660947 |
| B | QDA | F3 | B_QDA_F3_1 | 0.674342 | 0.661032 |
| B | QDA | F4 | B_QDA_F4_1 | 0.672677 | 0.663880 |
| B | QDA | F5 | B_QDA_F5_1 | 0.674159 | 0.663215 |
| B | QDA | F6 | B_QDA_F6_1 | 0.671398 | 0.661623 |
| B | QDA | F7 | B_QDA_F7_1 | 0.671281 | 0.664400 |
| B | CART Classifier | F0 | B_CART_Classifier_F0_1 | 0.638861 | 0.632850 |
| B | CART Classifier | F1 | B_CART_Classifier_F1_1 | 0.638861 | 0.632850 |
| B | CART Classifier | F2 | B_CART_Classifier_F2_1 | 0.638861 | 0.632850 |
| B | CART Classifier | F3 | B_CART_Classifier_F3_1 | 0.638861 | 0.632850 |
| B | CART Classifier | F4 | B_CART_Classifier_F4_1 | 0.638861 | 0.632850 |
| B | CART Classifier | F5 | B_CART_Classifier_F5_1 | 0.638861 | 0.632850 |
| B | CART Classifier | F6 | B_CART_Classifier_F6_1 | 0.638861 | 0.632850 |
| B | CART Classifier | F7 | B_CART_Classifier_F7_1 | 0.638861 | 0.632850 |
| B | RBF SVM | F0 | B_RBF_SVM_F0_0 | 0.651095 | 0.644006 |
| B | RBF SVM | F1 | B_RBF_SVM_F1_0 | 0.649517 | 0.643311 |
| B | RBF SVM | F2 | B_RBF_SVM_F2_0 | 0.651215 | 0.649336 |
| B | RBF SVM | F3 | B_RBF_SVM_F3_0 | 0.651217 | 0.643070 |
| B | RBF SVM | F4 | B_RBF_SVM_F4_0 | 0.649056 | 0.647568 |
| B | RBF SVM | F5 | B_RBF_SVM_F5_0 | 0.649927 | 0.642135 |
| B | RBF SVM | F6 | B_RBF_SVM_F6_0 | 0.651662 | 0.648125 |
| B | RBF SVM | F7 | B_RBF_SVM_F7_0 | 0.649610 | 0.646019 |
| B | Random Forest Classifier | F0 | B_Random_Forest_Classifier_F0_1 | 0.629856 | 0.634166 |
| B | Random Forest Classifier | F1 | B_Random_Forest_Classifier_F1_1 | 0.626846 | 0.634138 |
| B | Random Forest Classifier | F2 | B_Random_Forest_Classifier_F2_1 | 0.621123 | 0.631428 |
| B | Random Forest Classifier | F3 | B_Random_Forest_Classifier_F3_1 | 0.620339 | 0.632539 |
| B | Random Forest Classifier | F4 | B_Random_Forest_Classifier_F4_1 | 0.619627 | 0.632872 |
| B | Random Forest Classifier | F5 | B_Random_Forest_Classifier_F5_1 | 0.619154 | 0.633788 |
| B | Random Forest Classifier | F6 | B_Random_Forest_Classifier_F6_1 | 0.620948 | 0.634214 |
| B | Random Forest Classifier | F7 | B_Random_Forest_Classifier_F7_1 | 0.619982 | 0.633533 |
| B | XGBoost Classifier | F0 | B_XGBoost_Classifier_F0_1 | 0.636528 | 0.632896 |
| B | XGBoost Classifier | F1 | B_XGBoost_Classifier_F1_1 | 0.635230 | 0.633082 |
| B | XGBoost Classifier | F2 | B_XGBoost_Classifier_F2_1 | 0.636378 | 0.632865 |
| B | XGBoost Classifier | F3 | B_XGBoost_Classifier_F3_1 | 0.636007 | 0.633721 |
| B | XGBoost Classifier | F4 | B_XGBoost_Classifier_F4_1 | 0.635306 | 0.633460 |
| B | XGBoost Classifier | F5 | B_XGBoost_Classifier_F5_1 | 0.635024 | 0.633911 |
| B | XGBoost Classifier | F6 | B_XGBoost_Classifier_F6_1 | 0.635929 | 0.633586 |
| B | XGBoost Classifier | F7 | B_XGBoost_Classifier_F7_1 | 0.634965 | 0.633933 |
| B | Linear SVM | F0 | B_Linear_SVM_F0_1 | 0.651048 | 0.637758 |
| B | Linear SVM | F1 | B_Linear_SVM_F1_0 | 0.651076 | 0.637708 |
| B | Linear SVM | F2 | B_Linear_SVM_F2_1 | 0.651137 | 0.637529 |
| B | Linear SVM | F3 | B_Linear_SVM_F3_1 | 0.650914 | 0.638431 |
| B | Linear SVM | F4 | B_Linear_SVM_F4_1 | 0.651222 | 0.637373 |
| B | Linear SVM | F5 | B_Linear_SVM_F5_0 | 0.651168 | 0.639078 |
| B | Linear SVM | F6 | B_Linear_SVM_F6_1 | 0.650374 | 0.636049 |
| B | Linear SVM | F7 | B_Linear_SVM_F7_1 | 0.650720 | 0.637236 |
| B | Historical Performance Baseline | F0 | B_Historical_Performance_Baseline_F0_0 | 0.648813 | 0.631853 |

## Chapter 13. Final Testing Results

完整全部凍結比較見 [Final Regression Results](results/prediction_phase3_20261207_v2/final_regression_results.csv)、[Final Classification Results](results/prediction_phase3_20261207_v2/final_classification_results.csv) 與 [Generalization Gap](results/prediction_phase3_20261207_v2/generalization_gap.csv)。Chapter 9/10 列出 20 個預先凍結的家族代表，不代表所有 132 組的 Test 最佳。沒有按 Test 更新模型。

### Same-model Feature Set Comparison

Experiment A，Linear Regression（RMSE）：
| model | feature_set | phase2_validation_RMSE | test_RMSE | same_hyperparameters_as_F0 |
|---|---|---|---|---|
| Linear Regression | F0 | 0.130180 | 0.131047 | True |
| Linear Regression | F1 | 0.128684 | 0.133070 | True |
| Linear Regression | F2 | 0.129021 | 0.129017 | True |
| Linear Regression | F3 | 0.130464 | 0.131747 | True |
| Linear Regression | F4 | 0.127396 | 0.130010 | True |
| Linear Regression | F5 | 0.128282 | 0.132973 | True |
| Linear Regression | F6 | 0.127605 | 0.134483 | True |
| Linear Regression | F7 | 0.126179 | 0.134273 | True |

Experiment B，LDA（Log Loss）：
| model | feature_set | phase2_validation_Log_Loss | test_Log_Loss | same_hyperparameters_as_F0 |
|---|---|---|---|---|
| LDA | F0 | 0.631621 | 0.626310 | True |
| LDA | F1 | 0.630991 | 0.627624 | True |
| LDA | F2 | 0.631158 | 0.625381 | True |
| LDA | F3 | 0.632134 | 0.627028 | True |
| LDA | F4 | 0.630402 | 0.626117 | True |
| LDA | F5 | 0.631117 | 0.627709 | True |
| LDA | F6 | 0.630614 | 0.628485 | True |
| LDA | F7 | 0.629941 | 0.628417 | True |

兩個主家族 F7 皆未優於 F0。Linear 的 Test RMSE 增加約 .003226；LDA 的 Test Log Loss 增加約 .002107。反之 Validation F7 分別改善約 .004001 與 .001679。Payroll-only F1、Salary-Share F3 在 Test 亦未改善；Roster-only F2 有約 .002030 RMSE / .000929 Log Loss 的觀測下降，但沒有改選 F2，也沒有顯著性聲明。

A 主模型雖優於 Mean/Persistence，仍輸給 Linear/F0；「贏過某個 Baseline」不能直接證明薪資有額外訊息。B 主模型也未優於固定 Historical Logistic Baseline。CART/F1 與 RF Classifier/F2 等家族代表 Test 排序較好僅描述，不事後改主模型。

### Generalization, Importance and Sensitivity

原 Training/Validation 來自 Phase 2 estimator；Development apparent/Test 來自重新擬合的 Phase 3 estimator。Test−Validation 同時混合 refit 與季節變動，不是同一估計器的純 Generalization Gap。Test−Development apparent 是有限單季診斷，不是已估計 EPE 分解。

Validation Block Permutation Importance 於選模凍結後計算；B 的年度 block 在 Team-season 一致置換，再重建 Home−Away，而非將同隊年度值逐場獨立洗牌。Final Test Importance 僅作 post-assessment exploratory interpretation，不回選 Features。相關 Features、composition 約束及 off-manifold 組合限制歸因；擾動 SD 不是泛化誤差 CI。標準化 Linear/LDA 係數亦不是 causal effect。

預定完整 Source Salary sensitivity 的 Development A87/B3448，保持相同 full Test A30/B1230。A RMSE .134641（主 .134273），B LDA Log Loss .627609（主 .628417）；不補未知薪資。Complete-source Test subset A29/B1148 須與主模型同 rows 比較，而非拿不同樣本分數直接相減。Lag-only Logistic C10 Log Loss .655603，rolling 對照 .626752，是不同資訊時點，不能說是薪資獨立效果。排除五場已知中立場後 LDA Log Loss .628375，亦有樣本改變。完整情境見 [Sensitivity Results](results/prediction_phase3_20261207_v2/sensitivity_results.csv)。不同 Base/Cap/Cash、Salary Cap Ratio、完全無 Historical Performance 的新 ablation 沒有凍結設定，未執行，不能補寫成已做。

重要結果圖與逐圖完整閱讀方式列於 [Figure Interpretation](docs/publication/figure_interpretation.md)；保留原英文 titles、split 標記、PNG/PDF，不重畫更有利版本。


### Fig-04 — Regression: Frozen Family Representatives

![Regression: Frozen Family Representatives](results/prediction_phase3_20261207_v2/figures/A_final_model_comparison.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** Y為已凍結家族代表模型／Feature Set，X為Final Test RMSE；橘色是原主模型。 bar越短loss越低；排列沿原Validation而非重新Test選模，CART較低不改主模型。


### Fig-05 — Classification: Frozen Family Representatives

![Classification: Frozen Family Representatives](results/prediction_phase3_20261207_v2/figures/B_final_model_comparison.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** Y為已凍結家族代表，X為Final Test Log Loss；橘色為LDA/F7。 不是Accuracy；RF/F2較低不改事前選定LDA，也不能把跨家族差異稱Feature Effect。


### Fig-06 — Actual vs Predicted Winning Percentage and Residuals

![Actual vs Predicted Winning Percentage and Residuals](results/prediction_phase3_20261207_v2/figures/A_actual_predicted_residual.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** 左X actual WP、Y predicted WP；右X predicted WP、Y residual=actual−predicted。 2024–25的30隊與主Linear/F7。左接近identity較好；右接近零較好；預測向中間集中，不能單憑圖證明誤差機制。


### Fig-07 — Final Test ROC Curves

![Final Test ROC Curves](results/prediction_phase3_20261207_v2/figures/B_final_ROC.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** X為False Positive Rate，Y為True Positive Rate；legend是各凍結家族AUC。 2024–25的1,230場；LDA/F7 AUC=.697277，ROC量ranking不量calibration；曲線密集宜全寬閱讀。


### Fig-08 — Final Test Confusion Matrices

![Final Test Confusion Matrices](results/prediction_phase3_20261207_v2/figures/B_final_confusion_matrices.png)

**Dataset Split:** Final Test 2024–25; threshold 0.5. **Axes / Reading:** 橫軸predicted、縱軸actual Home Win；左主LDA/F7、右固定Historical Logistic。 threshold=.5，主矩陣[[291,270],[159,510]]；Recall高不代表兩類同樣容易判對，不能拿本圖調threshold。


### Fig-09 — Probability Calibration: Five Fixed Bins

![Probability Calibration: Five Fixed Bins](results/prediction_phase3_20261207_v2/figures/B_final_calibration.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** X為每bin平均預測機率、Y為觀測Home Win率；虛線為identity。 2024–25五個固定uniform bins；需同讀bin counts，稀疏點或接近對角線不證明perfect calibration。


### Fig-10 — Regression: Same-family F0 vs F7

![Regression: Same-family F0 vs F7](results/prediction_phase3_20261207_v2/figures/A_F0_vs_F7.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** X為同家族F0 Test RMSE、Y為F7 Test RMSE；虛線identity。 對角線下才F7較好；Linear/F7較F0差。其他家族可能Hyperparameters不同；labels密集時同讀Chapter13表格。


### Fig-11 — Classification: Same-family F0 vs F7

![Classification: Same-family F0 vs F7](results/prediction_phase3_20261207_v2/figures/B_F0_vs_F7.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** X為同家族F0 Test Log Loss、Y為F7 Test Log Loss。 LDA/F7高於F0，不能把Test中較有利的F set改為原主模型。


### Fig-12 — Prespecified Missing Salary Sensitivity

![Prespecified Missing Salary Sensitivity](results/prediction_phase3_20261207_v2/figures/final_missing_salary_sensitivity.png)

**Dataset Split:** Final Test; unchanged evaluation rows. **Axes / Reading:** X為主模型／預定Logistic，Y為Final Test Loss；bar區分全Development及完整Source Salary Development。 同full Test rows比較；A變化小幅較差、B小幅較好，不等同完整金額不確定性或等效檢定。

## Chapter 14. Discussion

### Evidence versus Explanatory Hypotheses

直接證據是同模型 F7 的 Validation 改善在單季 Final Test 未延續；F1/F3 未見穩定新增價值，F2 有小幅觀測改善。可能原因包含弱增量訊號、Historical Performance 已吸收部分實力、年度薪資代理量測不完整、相關變數造成不穩、小樣本、Validation selection optimism、跨季分布改變。但本研究沒有識別實驗分辨各項機制，不能把其中一項寫成已證事實。

複雜模型可降低 Training Error，但 Training A60 相對模型自由度很小；即使 final refit A90，仍非大量獨立年度。RF/XGB 不能憑名稱保證優於 OLS。A 的主 Linear Test 優於兩個 Ensemble 家族代表，B 的 RF/F2 則優於 LDA/F7，因此也不能宣稱簡單模型普遍優越。Prediction Loss 比較是模型與資料條件共同結果。

### Uncertainty and Practical Relevance

A Test 僅 30 隊，彼此對戰與聯盟勝敗約束使其不獨立；B 同隊反覆出賽且每場涉及兩隊，有 dyadic/time dependence。未將 1,230 場當 iid 計算漂亮 CI/p-values，也未建立可靠 Prediction Intervals。已保存的 paired loss、team/month influence 是描述，不是獨立群集檢定。

觀測差值應同時報量級。勝率 RMSE 差乘 82 只是在比賽數尺度的誤差換算，不是多贏球或薪資因果收益；Log Loss 差也不能直接轉成經濟收益。未預先定義部署成本效益門檻，故不能宣稱具部署實用性。無顯著證據不代表已證「無任何效果」，微小觀測改善也不是已證穩定。

Snapshot-vintage 未證、final roster 非每場 Available Payroll、Unknown Salary 與多份合約口徑限制，均不能藉單次 sensitivity 完全修復。研究最有價值的部分是區分理論目標、可用資料代理、有限模型、選擇與最終評估，並如實呈現負面或不穩定結果。

## Chapter 15. Research Conclusions

| ID | Question | Evidence-based answer | Traceable material |
|---|---|---|---|
| RQ1 | Team Payroll是否有next-season predictive value？ | 主模型家族的F1對F0在Test未改善；不推廣為所有方法／未來賽季都無用。 | Chapter 13同模型F0與F1 |
| RQ2 | Roster Position Composition是否改善？ | 原F2在Linear與LDA有小幅觀測改善，不改主模型，亦無可靠顯著性聲明。 | Chapter 13同模型F0與F2 |
| RQ3 | Position Salary Share是否有額外能力？ | 主家族F3在Test未優於F0，沒有穩定額外改善證據。 | Chapter 13同模型F0與F3 |
| RQ4 | 全部財務／陣容是否優於Historical Performance？ | F7不優於同家族F0；A仍優於persistence，但不能據此證明薪資獨立增量。 | Chapter 13及固定historical baseline |
| RQ5 | 哪些模型有較好Generalization？ | 原Validation選定Linear/F7與LDA/F7保持不變；其他凍結家族代表的Test排序不同，不作事後重選或普遍最佳宣稱。 | Chapter 9/10四種fit/split分數 |
| RQ6 | Regression與Classification是否一致？ | 主家族F7相對F0在兩項Test loss皆較差；target及loss不同，不比較數值大小。 | Chapter 13及Final Test同模型比較 |
| RQ7 | 改善是否具實際意義？ | 報告觀測幅度；未定義外部成本收益門檻，也未有可靠CI/p-value，不能宣稱具部署收益。 | Chapter 13；Chapter 14 |
| RQ8 | 有哪些資料與方法限制？ | vintage未證、薪資代理／Unknown、final roster不等於逐場available、單季30隊與dyadic/time dependence、selection optimism及歷史Test曾檢視。 | Chapter 14及Chapter 14 |


總結：在本次固定歷史 Out-of-sample 評估中，Payroll 與 Position Salary Share 未顯示穩定增量改善；Roster Composition 有小幅觀測改善，但不足以宣稱穩定或統計顯著效果。兩個主模型 F7 在 Final Testing 都未優於同模型 F0，仍保留 Validation 選出的 Linear/F7 與 LDA/F7。這不證明薪資在所有 NBA 情境無用，不將 Prediction Association 解釋為 Causality，亦不宣稱已驗證真實賽前部署。模型開發與 Final Testing 已結束。

## Chapter 16. ASML Course and ESLII Integration

### Course Mapping Overview

| Week | Course Topic | Mathematical Concept | Research Application | Corresponding Experiment | ESLII Chapter |
|---|---|---|---|---|---|
| 1 | Supervised learning / data | Function estimation | Define targets and analysis units | A / B | 2 |
| 2a | Function class / loss / risk | Expected prediction error | Prespecify losses, model classes and disclosure | A / B | 2 / 7 |
| 2b | Global versus local / KNN | Linear fit and neighborhoods | Compare linear models with KNN; respect sequential data | A / B | 2 / 3 / 13 |
| 3 | Regression / regularization | SSE, L1/L2, rank deficiency | OLS/Ridge/Lasso and G/F composition | A; preprocessing in B | 3 |
| 4 | Statistical decision theory | Conditional risk / conditional mean | Derive squared-loss optimal rule; distinguish risk from observed loss | A / B | 2.4 / 7 |
| 5 | Bayes / Gaussian classification | Posterior / shared versus class covariance | LDA/QDA working assumptions | B | 2 / 4 |
| 6 | Categorical encoding / disclosure | Identifiability and representation | Binary target, IDs not predictors; no new one-hot needed | B; workflow in A | 4 |
| 7 | Question-data-EDA-model / KNN | Local estimation and dimension | Feasible dataset and scaled KNN | A / B | 2 / 7 / 13 |
| 8 | Elementary machines | Logistic likelihood / discriminants / partitions | Logistic, LDA/QDA, CART | A / B | 4 / 9 |
| 9 | Separating hyperplane / SVM | Margin / C / kernel | Linear and RBF SVM; chronological calibration is study-specific | B | 4.5 / 12 |
| 10-11 | Scores, probabilities, ROC | TPR/FPR, ranking versus calibration | Log Loss selection, ROC/AUC and calibration diagnosis | B | 4 / 7 |
| 12-13 | Ensemble combination | Averaging / additive boosting | RF and XGBoost; actual RF regression uses all split features | A / B | 10 / 15 / 16 |

## Official Article Links and Reading Boundaries



已讀 About、三頁 Posts 索引及實際文章正文。URL 由文章連結發現，不猜 /w1/；Week 2 有 a／b，Week 10–11、12–13 為合併文章。沒有宣稱看過全部投影片、影片或延伸文獻。

| 週次 | 實際文章 | 已讀正文主題 | ESL 章節 | 本研究用途 |
|---|---|---|---|---|
| Week 1 | [Week 1a. SML Why, What and How (in AI Time/Hype)](https://chtsao.gitlab.io/asml26/posts/w01a/) | Supervised learning、data／metadata、prediction 與研究工作流程 | 2 | 預測任務／資料與模型分開 |
| Week 2a | [Week 2a. SML: A very short intro](https://chtsao.gitlab.io/asml26/posts/w02a/) | 函數類別、loss／risk、AI usage disclosure | 2,7 | 事前宣告目標與候選模型 |
| Week 2b | [Week 2b. Prelude to SML: On ESLII Intro](https://chtsao.gitlab.io/asml26/posts/w02b/) | Regression vs KNN、global vs local、time-sequential data | 2,3,13 | LR／KNN 比較；時間序列不能直接假設 iid |
| Week 3 | [Week 3. Stat Regression. A closer look](https://chtsao.gitlab.io/asml26/posts/w03/) | Regression、MSE、regularization、multicollinearity | 3,7 | Linear／Ridge／Lasso；控制 A 的小樣本複雜度 |
| Week 4 | [Week 4. Statistical Decision Theory](https://chtsao.gitlab.io/asml26/posts/w04/) | Decision theory、EPE、Bayes risk、conditional expectation | 2 §2.4; 10 | 平方損失對應 conditional mean，0–1 loss 對應 posterior argmax |
| Week 5 | [Week 5. Optimal (Bayes) Machine/Learning Method](https://chtsao.gitlab.io/asml26/posts/w05/) | Bayes theorem、optimal prediction、FDA／LDA／QDA | 2,4 | 真實 posterior 不可直接取得；由估計器近似 |
| Week 6 | [Week 6. Encoding of Categoricals](https://chtsao.gitlab.io/asml26/posts/w06/) | Categorical encoding、one-hot、複雜度／可解釋性；AI disclosure | 4 §§4.1–4.2 | binary target、training-only transformations，保留資料定義 |
| Week 7 | [Week 7. Project and Data](https://chtsao.gitlab.io/asml26/posts/w07/) | 問題－資料－EDA－模型迭代、KNN與維度災難 | 2,7,13 | 先做可行性／不改追完美薪資資料庫 |
| Week 8 | [Week 8. Elementary Machines](https://chtsao.gitlab.io/asml26/posts/w08/) | Logistic、LDA／QDA、CART 與 pruning | 4; 9 §9.2 | Elementary machines、loss＋complexity；實驗比較 |
| Week 9 | [Week 9. Separating hyperplane and SVM](https://chtsao.gitlab.io/asml26/posts/w09/) | Separating hyperplane、SVM；明列 ESL 4.5／12.1–12.4 | 4 §4.5;12 | SVM margin／C／kernel；機率校準另參考官方文件 |
| Week 10–11 | [Week 10-11.  Scores to prob; ROC, AUC and pAUC](https://chtsao.gitlab.io/asml26/posts/w10/) | Scores→probability、posterior、ROC／AUC／threshold | 4,7 | 以 log loss 選模，ROC／confusion matrix 另作評估 |
| Week 12–13（本輪對應 Week 12） | [Week 12-13. Ensemble Learning](https://chtsao.gitlab.io/asml26/posts/w12/) | Ensemble、base learners／combination、XGBoost 相關連結 | 10,15,16 | RF／boosting；課文提及 XGBoost 不等於已讀其連結全部內容 |


Only the recorded article bodies and selected ESLII sections were consulted; this does not claim reading every video, slide deck, book chapter or the full XGBoost paper. References are linked, not redistributed.


## Chapter 17. Reproducibility

環境為 Windows CPython 3.14.0、獨立 `.venv-nba`，核心版本 pandas2.3.3、numpy2.3.5、scipy1.16.3、scikit-learn1.7.2、statsmodels0.14.6、matplotlib3.10.7、seaborn0.13.2、XGBoost3.4.1。完整鎖定清單在 [requirements-nba.txt](../requirements-nba.txt)。Seed 42、CPU threads1、RF/XGB n_jobs1、XGB device CPU/hist；固定 Seed 不保證不同平台逐位元相同。

從 Repository 根目錄，以下僅供讀者另行建立專用環境，**不是本次整理執行的安裝**：

```powershell
py -3.14 -m venv .venv-nba
.\.venv-nba\Scripts\python.exe -m pip install -r requirements-nba.txt
.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project\verify_publication.py
```

最後一行僅驗證公開資料包、相對連結與 hash，不訓練、不預測。取得外部 Dataset 前須自行確認各來源授權/使用條款，不透過此 Repository 取得未授權原始資料。來源 Git tree、原始檔 SHA-256、資料字典與流程見 [Reproducibility Guide](docs/REPRODUCIBILITY.md)。

公開版保留研究程式、300 candidate scores、132 frozen configurations、全部正式 Test metrics 與既有正式圖表；不散布原始／整合逐列資料、原始 internal manifests、逐筆 predictions、joblib models、第三方教材或私人操作紀錄。因此公開 hash verification 可直接執行，但從乾淨 clone 完整逐位元 replay 需要另外合法取得相同版本的 inputs 及原始離線檔案；不能聲稱 clone 後一鍵完整重訓。各歷史腳本包含固定版本及嚴格 integrity guards，改變 inputs 後應視為另版 replication，不繞過 checks 或重新包裝為原 Test。

本機既有保存 predictions 曾獨立重算 3,592 個 metrics；11,397 筆數值索引另區分 source-tracing 與差值核對。這是既有結果的一致性驗證，不是新獨立 Test。詳細指令、預期產物與可重現邊界在上述 Guide。

## Chapter 18. References and AI Usage Disclosure

### References

1. ASML 2026. [Official Course Website](https://chtsao.gitlab.io/asml26/about/), [Posts](https://chtsao.gitlab.io/asml26/posts/). 實際 Week 1–12 article links 與合併週次見 Chapter 16。
2. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. Springer. [DOI](https://link.springer.com/book/10.1007/978-0-387-84858-7). 使用 Chapters 2/3/4/7/9/10/12/13/15/16 的已記錄選段，不宣稱全書精讀；不隨 Repository 再散布教材。
3. [llimllib/nba_data](https://github.com/llimllib/nba_data/) and [Data Dictionary](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md). 歷史 roster/ID/position/game source。
4. [edwinjeon/NBA-Salary-Prediction](https://github.com/edwinjeon/NBA-Salary-Prediction). Annual salary-only supplement。候選 Kaggle/HF/HoopViz 見 Dataset Comparison；未採用者不冒稱正式資料來源。
5. Chen, T., & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754). 僅先前 metadata/abstract 範圍；XGBoost 不是 2009 年 ESLII 直接介紹的軟體實作。
6. scikit-learn. [Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html). 實際套件1.7.2 的 local source 與 FrozenEstimator 時間隔離另經核對，不把最新版網站等同鎖定版本的全部細節。

Machine-readable citations 見 [references.bib](docs/publication/references.bib)。資料及教材權利仍屬原來源，沒有因引用而取得再散布授權。

### AI Usage Disclosure

OpenAI Codex 協助研究流程整理、資料處理與驗證程式開發、公開來源及教材選段整理、實驗程式實作、保存結果的一致性核對、數學說明與文件草擬。研究數值取自實際保存的實驗產出，不以語言模型生成的數值替代實驗。研究者仍須審查資料口徑、程式、數學假設、引用與最終主張；AI 不是研究結果或學術主張的獨立證據。本報告不公開私人對話、完整提示歷程或 Agent 內部操作紀錄。


## Integrated Extension Research and Final Consolidation

### Consolidated Evidence

## Research Scope and Evidence Levels

研究問題是：在Historical Performance之外，Team Payroll、位置人數／薪資配置、球星薪資集中程度、實際位置分鐘與賽前傷病資訊，是否提供額外Prediction Value？原Phase1–4已完成；後續40-row外部重現、財務／分鐘／傷病extension亦完成。此次僅重算保存prediction的缺少指標、彙整結果與查證指定七篇文獻，不fit、不調參、不重新預測。

原主模型始終是A Linear Regression/F7與B LDA/F7。正式Temporal Protocol的Validation及Final Test與後續Post-test Exploratory Extension嚴格區分；2024–25早已查看，不能把新features得到的改善包裝成新的獨立confirmatory test。原正式資料／模型／結果及舊報告保留不改。

資料五季2020–21..2024–25，2583 final-roster player-season、150 team-season、6000 Regular Season games，2505 known salaries、78 Unknown（74在2024–25）。Salary basis為已知final-roster年度reference小計，非完整Cap/Dead Cap/cash。原A Train60/Val30/Test30、final refit90；B2460/1230/1230、refit3690。年度features lag一季；B shifted history只使用此前已完成比賽。


### Extended Feature Definitions

對team-season的已知薪資集合 $K$，$s_i>0$ 為來源年度reference薪資，$S_K=\sum_{i\in K}s_i$，$q_i=s_i/S_K$。Unknown Salary不參與已知小計，並保留未知人數；不是假定為0。所有金額為同一C-source basis，不能當完整Base/Cap/Dead Cap/cash帳本，也不能保證各年度金額皆是當年名目合約值。

$$Top_k=\sum_{i=1}^{\min(k,n)}q_{[i]},\quad HHI=\sum_{i\in K}q_i^2,\quad HHI_N=\frac{HHI-1/n}{1-1/n},\quad n=|K|>1.$$

$q_{[i]}$依薪資降序，Normalized HHI的等薪基準使用**已知薪資人數**，不是完整roster人數；不同missingness下仍不一定可直接比較。

$$Gini=\frac{2\sum_{i=1}^{n}i s_{(i)}}{n\sum_i s_i}-\frac{n+1}{n},\qquad s_{(1)}\le\cdots\le s_{(n)}.$$

這是有限樣本未校正Gini，最大值為$(n-1)/n$，不是乘$n/(n-1)$後的版本。

令 $w_{ip}\in\{0,1/2,1\}$ 為既有fractional G/F/C allocation，$a_{ip}=s_iw_{ip}$，$S_p=\sum_{i\in K}a_{ip}$。Position Salary Share是$S_p/S_K$；Position-specific HHI則為$\sum_i(a_{ip}/S_p)^2$，二者不是同一變數。球員位置內份額為$a_{ip}/S_p$，不是把mixed-position球員整筆薪資重複放進每個位置。

Actual player-game minutes先限定Regular Season `002` game IDs、驗證(game, team, player)無重複與minutes非負，再依實際team stint加總 $m_{ity}$。

$$MS_{ity}=\frac{m_{ity}}{\sum_j m_{jty}},\qquad PMS_{pty}=\frac{\sum_i w_{ipy}m_{ity}}{\sum_j m_{jty}}.$$

分母含所有實際上場球員，不是final-roster子集。沒有該年final-roster位置映射的球員分鐘進Unknown Position，不排除分母。$PMS_G+PMS_F+PMS_C+PMS_U=1$；模型僅放G/F，保留C/Unknown的組成限制，不能解釋為純粹的Center contrast。

Historical Retention以source year $y-1$ 的minutes是否仍在source year $y$ 的final roster衡量：

$$R_{ty}=\frac{\sum_i m_{it,y-1}\mathbf{1}(i\in roster_{ty})}{\sum_i m_{it,y-1}}.$$

目標季$y+1$使用$R_{ty}$，故不是目標賽季opening-roster實際continuity；缺少最早source的minutes，retention共同樣本從target 2022–23開始，不能與完整F0直接相比。

全部annual features用 $X_{ty}\rightarrow Y_{t,y+1}$；B取home−away差。Scaler/median imputer只fit當次training年份，OLS default、LDA solver=`lsqr`, shrinkage=`auto`、threshold0.5，無Hyperparameter Search。每個block單獨加入F0；position HHI三個各自不是合為1的composition，因此可以一起使用，但仍可能高度相關。Normalized HHI作有限敏感度，不從Test挑主模型。

### Injury and Availability

Primary rule為 `report_timestamp_utc <= scheduled_tipoff_utc - 60min`；source naive Eastern先依America/New_York DST localize後轉UTC；同game+team挑最新已存report。Out、Doubtful、Questionable分別人數，B加入home−away差。Doubtful/Questionable不視確定Out；Out包含non-medical reason。Unknown、Not Yet Submitted、未列示不視Available。

T0外部重播則是嚴格report<tipoff、**每game全體同一最新timestamp**、Out與Doubtful合併；兩套cutoff、來源與樣本不可混比。這能重現外部數字，不表示T0完整team submission或T−60可取得性被證實。

高薪描述使用同季final-roster已知salary reference，非game-date完整roster。設已確認Out為$O$、明確Available為$A$，參考集合內：

$$U_{lower}=\frac{\sum_{i\in K\cap O}s_i}{S_K},\qquad A_{lower}=\frac{\sum_{i\in K\cap A}s_i}{S_K},\qquad A_{upper}=1-U_{lower}.$$

這些僅為reference-cohort上下界，無法推成完整真實Payroll的界。Highest-paid只有Out給True、明列Available給False，其餘NA；Top3確定Out點估計只在三人均Out/Available時給值。完整salary-weighted Availability點估計仍NA，不拿近似下界冒充可靠pregame feature。

### Metrics and Descriptive Statistics

Regression使用RMSE、MAE；B的LogLoss=$-n^{-1}\sum[y\log p+(1-y)\log(1-p)]$，Brier=$n^{-1}\sum(p-y)^2$，threshold固定0.5；Confusion Matrix排列為[[TN,FP],[FN,TP]]。ROC AUC使用未四捨五入機率。Calibration採固定10個equal-width bins，ECE=$\sum_b(n_b/n)|\bar p_b-\bar y_b|$；空bin不畫點，不再擬合校準器。ECE與AUC/LogLoss可能呈現不同方向，不能宣稱全面改善。

Correlation以各season30隊的Pearson與Spearman呈現，不把150 rows或同隊多場比賽當iid產生顯著性結論。改善量定義為Baseline Loss−Extended Loss，relative improvement為該差/Baseline Loss；負值表示惡化。Position blocks、minutes、injury使用相同model family與共同樣本。


## Complete Core Results

所有完整家族結果在[Regression CSV](docs/research_consolidation_20261212_v1/complete_regression_results.csv)及[Classification CSV](docs/research_consolidation_20261212_v1/complete_classification_results.csv)，共348列（含兩個未fit標記），每列保留公式／模型／樣本／基準各指標／改善量／階段／限制與實際來源路徑。不同scope不可跨表排名。下列只節錄同OLS/LDA的正式F0–F7與核心延伸，不排出事後Test winner。

### Experiment A — 2023–24

| feature_block | n_training | n_evaluation | RMSE | MAE | R_squared | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|
| F0 | 60.0 | 30 | 0.13018 | 0.110429 | 0.344606 | 0.0 | 0.0 |
| F1 | 60.0 | 30 | 0.128684 | 0.106726 | 0.359584 | 0.001496 | 0.011493 |
| F2 | 60.0 | 30 | 0.129021 | 0.110812 | 0.35623 | 0.00116 | 0.008907 |
| F3 | 60.0 | 30 | 0.130464 | 0.11027 | 0.341743 | -0.000284 | -0.002182 |
| F4 | 60.0 | 30 | 0.127396 | 0.106672 | 0.372345 | 0.002785 | 0.021391 |
| F5 | 60.0 | 30 | 0.128282 | 0.106226 | 0.363577 | 0.001898 | 0.014579 |
| F6 | 60.0 | 30 | 0.127605 | 0.108766 | 0.370282 | 0.002575 | 0.019784 |
| F7 | 60.0 | 30 | 0.126179 | 0.105729 | 0.384274 | 0.004001 | 0.030735 |
| F0_plus_minutes | 60.0 | 30 | 0.126668 | 0.109133 | 0.3795 | 0.003513 | 0.026984 |
| F0_plus_historical_retention | 30.0 | 30 | 0.131567 | 0.111549 | 0.330571 | -0.000135 | -0.001024 |
| F0_plus_top1_salary_share | 60.0 | 30 | 0.129371 | 0.109546 | 0.352728 | 0.000809 | 0.006216 |
| F0_plus_top3_salary_share | 60.0 | 30 | 0.130522 | 0.110614 | 0.341161 | -0.000342 | -0.002625 |
| F0_plus_top5_salary_share | 60.0 | 30 | 0.130528 | 0.110595 | 0.341097 | -0.000348 | -0.002674 |
| F0_plus_hhi | 60.0 | 30 | 0.130153 | 0.11039 | 0.344886 | 2.8e-05 | 0.000214 |
| F0_plus_normalized_hhi | 60.0 | 30 | 0.130118 | 0.110342 | 0.345238 | 6.3e-05 | 0.000482 |
| F0_plus_gini | 60.0 | 30 | 0.130258 | 0.110473 | 0.343826 | -7.7e-05 | -0.000595 |
| F0_plus_position_salary_concentration | 60.0 | 30 | 0.131312 | 0.111298 | 0.333162 | -0.001132 | -0.008693 |

### Experiment A — 2024–25

| feature_block | n_training | n_evaluation | RMSE | MAE | R_squared | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|
| F0 | 90.0 | 30 | 0.131047 | 0.102279 | 0.3302 | 0.0 | 0.0 |
| F1 | 90.0 | 30 | 0.13307 | 0.101741 | 0.309362 | -0.002023 | -0.015436 |
| F2 | 90.0 | 30 | 0.129017 | 0.101612 | 0.350794 | 0.00203 | 0.015494 |
| F3 | 90.0 | 30 | 0.131747 | 0.103392 | 0.323023 | -0.0007 | -0.005343 |
| F4 | 90.0 | 30 | 0.13001 | 0.100632 | 0.340762 | 0.001037 | 0.007916 |
| F5 | 90.0 | 30 | 0.132973 | 0.102408 | 0.310363 | -0.001926 | -0.0147 |
| F6 | 90.0 | 30 | 0.134483 | 0.106522 | 0.294613 | -0.003436 | -0.026221 |
| F7 | 90.0 | 30 | 0.134273 | 0.104905 | 0.296813 | -0.003226 | -0.02462 |
| F0_plus_minutes | 90.0 | 30 | 0.126639 | 0.098602 | 0.3745 | 0.004408 | 0.033636 |
| F0_plus_historical_retention | 60.0 | 30 | 0.131468 | 0.102228 | 0.325891 | -0.000187 | -0.001423 |
| F0_plus_top1_salary_share | 90.0 | 30 | 0.131526 | 0.103275 | 0.325294 | -0.000479 | -0.003656 |
| F0_plus_top3_salary_share | 90.0 | 30 | 0.132592 | 0.102638 | 0.314312 | -0.001545 | -0.011791 |
| F0_plus_top5_salary_share | 90.0 | 30 | 0.131919 | 0.102437 | 0.321257 | -0.000872 | -0.006653 |
| F0_plus_hhi | 90.0 | 30 | 0.130762 | 0.102279 | 0.333108 | 0.000285 | 0.002173 |
| F0_plus_normalized_hhi | 90.0 | 30 | 0.130748 | 0.102347 | 0.333255 | 0.000299 | 0.002284 |
| F0_plus_gini | 90.0 | 30 | 0.13074 | 0.102336 | 0.333336 | 0.000307 | 0.002344 |
| F0_plus_position_salary_concentration | 90.0 | 30 | 0.130135 | 0.101941 | 0.339495 | 0.000913 | 0.006963 |

### Experiment B — 2023–24

| feature_block | n_training | n_evaluation | Log_Loss | Accuracy | ROC_AUC | Brier_Score | Precision | Recall | F1_score | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F0 | 2460.0 | 1230 | 0.631621 | 0.631707 | 0.702394 | 0.220579 | 0.627824 | 0.790419 | 0.699801 | 0.0 | 0.0 |
| F1 | 2460.0 | 1230 | 0.630991 | 0.635772 | 0.700383 | 0.22037 | 0.631579 | 0.790419 | 0.702128 | 0.00063 | 0.000997 |
| F2 | 2460.0 | 1230 | 0.631158 | 0.639837 | 0.701121 | 0.220391 | 0.634731 | 0.793413 | 0.705256 | 0.000462 | 0.000732 |
| F3 | 2460.0 | 1230 | 0.632134 | 0.631707 | 0.701166 | 0.220803 | 0.628129 | 0.788922 | 0.699403 | -0.000513 | -0.000813 |
| F4 | 2460.0 | 1230 | 0.630402 | 0.638211 | 0.70106 | 0.220105 | 0.63548 | 0.782934 | 0.701543 | 0.001219 | 0.00193 |
| F5 | 2460.0 | 1230 | 0.631117 | 0.626829 | 0.70021 | 0.220436 | 0.626055 | 0.776946 | 0.693387 | 0.000503 | 0.000797 |
| F6 | 2460.0 | 1230 | 0.630614 | 0.637398 | 0.702698 | 0.220131 | 0.634058 | 0.785928 | 0.701872 | 0.001006 | 0.001593 |
| F7 | 2460.0 | 1230 | 0.629941 | 0.636585 | 0.702074 | 0.219891 | 0.634592 | 0.77994 | 0.699799 | 0.001679 | 0.002659 |
| T60_F0_plus_separate_status_counts | 2419.0 | 1198 | 0.61834 | 0.662771 | 0.717187 | 0.214424 | 0.662338 | 0.779817 | 0.716292 | 0.011131 | 0.017683 |
| F0_plus_minutes | 2460.0 | 1230 | 0.629267 | 0.641463 | 0.703939 | 0.219545 | 0.636912 | 0.790419 | 0.705411 | 0.002354 | 0.003727 |
| F0_plus_historical_retention | 1230.0 | 1230 | 0.634966 | 0.629268 | 0.702162 | 0.222311 | 0.616484 | 0.83982 | 0.711027 | -0.000326 | -0.000514 |
| F0_plus_top1_salary_share | 2460.0 | 1230 | 0.631045 | 0.629268 | 0.702642 | 0.220334 | 0.625296 | 0.791916 | 0.698811 | 0.000576 | 0.000911 |
| F0_plus_top3_salary_share | 2460.0 | 1230 | 0.631964 | 0.631707 | 0.701078 | 0.220726 | 0.628435 | 0.787425 | 0.699003 | -0.000344 | -0.000545 |
| F0_plus_top5_salary_share | 2460.0 | 1230 | 0.631886 | 0.634146 | 0.701084 | 0.220714 | 0.629147 | 0.79491 | 0.702381 | -0.000265 | -0.00042 |
| F0_plus_hhi | 2460.0 | 1230 | 0.63158 | 0.633333 | 0.70237 | 0.220561 | 0.628707 | 0.793413 | 0.701522 | 4.1e-05 | 6.5e-05 |
| F0_plus_normalized_hhi | 2460.0 | 1230 | 0.631561 | 0.63252 | 0.702399 | 0.220552 | 0.628266 | 0.791916 | 0.700662 | 5.9e-05 | 9.4e-05 |
| F0_plus_gini | 2460.0 | 1230 | 0.631698 | 0.631707 | 0.701896 | 0.220617 | 0.627824 | 0.790419 | 0.699801 | -7.8e-05 | -0.000123 |
| F0_plus_position_salary_concentration | 2460.0 | 1230 | 0.632293 | 0.630894 | 0.701427 | 0.220885 | 0.626478 | 0.793413 | 0.700132 | -0.000673 | -0.001065 |

### Experiment B — 2024–25

| feature_block | n_training | n_evaluation | Log_Loss | Accuracy | ROC_AUC | Brier_Score | Precision | Recall | F1_score | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F0 | 3690.0 | 1230 | 0.62631 | 0.647154 | 0.700274 | 0.218483 | 0.649301 | 0.763827 | 0.701923 | 0.0 | 0.0 |
| F1 | 3690.0 | 1230 | 0.627624 | 0.646341 | 0.698327 | 0.219049 | 0.648855 | 0.762332 | 0.701031 | -0.001313 | -0.002097 |
| F2 | 3690.0 | 1230 | 0.625381 | 0.647967 | 0.70121 | 0.218087 | 0.651671 | 0.757848 | 0.70076 | 0.000929 | 0.001484 |
| F3 | 3690.0 | 1230 | 0.627028 | 0.647967 | 0.6995 | 0.218753 | 0.65051 | 0.762332 | 0.701996 | -0.000717 | -0.001146 |
| F4 | 3690.0 | 1230 | 0.626117 | 0.649593 | 0.699894 | 0.218398 | 0.651786 | 0.763827 | 0.703372 | 0.000193 | 0.000308 |
| F5 | 3690.0 | 1230 | 0.627709 | 0.64878 | 0.698546 | 0.21903 | 0.650955 | 0.763827 | 0.702889 | -0.001398 | -0.002232 |
| F6 | 3690.0 | 1230 | 0.628485 | 0.652033 | 0.697046 | 0.219365 | 0.656291 | 0.756353 | 0.702778 | -0.002174 | -0.003472 |
| F7 | 3690.0 | 1230 | 0.628417 | 0.65122 | 0.697277 | 0.219332 | 0.653846 | 0.762332 | 0.703934 | -0.002107 | -0.003364 |
| T60_F0_plus_separate_status_counts | 3617.0 | 1218 | 0.622088 | 0.649425 | 0.705786 | 0.216676 | 0.657754 | 0.742081 | 0.697378 | 0.004559 | 0.007276 |
| F0_plus_minutes | 3690.0 | 1230 | 0.623876 | 0.643089 | 0.70198 | 0.217638 | 0.649351 | 0.747384 | 0.694927 | 0.002434 | 0.003887 |
| F0_plus_historical_retention | 2460.0 | 1230 | 0.627641 | 0.650407 | 0.69845 | 0.219096 | 0.648817 | 0.778774 | 0.70788 | -0.000166 | -0.000265 |
| F0_plus_top1_salary_share | 3690.0 | 1230 | 0.626939 | 0.645528 | 0.699081 | 0.21877 | 0.647655 | 0.763827 | 0.70096 | -0.000629 | -0.001004 |
| F0_plus_top3_salary_share | 3690.0 | 1230 | 0.626993 | 0.646341 | 0.699177 | 0.218779 | 0.648855 | 0.762332 | 0.701031 | -0.000682 | -0.00109 |
| F0_plus_top5_salary_share | 3690.0 | 1230 | 0.626762 | 0.64878 | 0.699755 | 0.218661 | 0.650572 | 0.765321 | 0.703297 | -0.000452 | -0.000721 |
| F0_plus_hhi | 3690.0 | 1230 | 0.6262 | 0.647967 | 0.700469 | 0.218436 | 0.649367 | 0.766816 | 0.703221 | 0.000111 | 0.000177 |
| F0_plus_normalized_hhi | 3690.0 | 1230 | 0.626222 | 0.647967 | 0.700371 | 0.218447 | 0.649367 | 0.766816 | 0.703221 | 8.8e-05 | 0.000141 |
| F0_plus_gini | 3690.0 | 1230 | 0.626268 | 0.647967 | 0.700366 | 0.218468 | 0.649367 | 0.766816 | 0.703221 | 4.2e-05 | 6.7e-05 |
| F0_plus_position_salary_concentration | 3690.0 | 1230 | 0.625802 | 0.64878 | 0.701013 | 0.218276 | 0.650572 | 0.765321 | 0.703297 | 0.000509 | 0.000812 |

### Interpretation of Feature Effects

- 原同模型F7在Final Test不優於F0；這個正式結論不被探索性extension推翻，也不重新選main。
- Top1/3/5在2024–25 A/B的primary Loss均惡化；HHI/Gini僅極小觀測改善，跨季不穩定。Position-specific HHI在2024–25小幅改善，但2023–24反向。
- Lagged G/F實際Position Minutes Share在2023–24及2024–25，A/B方向均改善；2024–25 RMSE0.131047→0.126639（約3.36%），LogLoss0.626310→0.623876（約0.39%）。這是已看Test後的探索結果，沒有獨立顯著性證據。B Minutes在2024–25 Accuracy為64.3089%，低於同樣本F0的64.7154%；改善不代表每項指標都變好。
- Retention的matched F0起始訓練季較晚，2024–25 A Train60、B2460，不能直接與完整F0當同一baseline。其兩季A/B皆未改善matched baseline。
- 薪資vs分鐘scatter僅EDA，不是新「薪資/分鐘」predictor。高薪availability僅reference bounds，完整點特徵未fit，不當零效果模型。

## Frozen Model Family Comparison

以下代表設定事前已凍結，不用Test改選。RF在B的Test可低於LDA/F7，因此不能宣稱簡單模型全面優勝；在A，Linear/F7又低於RF/XGB代表，複雜度沒有必勝保證。

| experiment | model | feature_set | phase2_validation_RMSE | test_RMSE | test_MAE | test_R_squared | phase2_validation_Log_Loss | test_Log_Loss | test_Accuracy | test_ROC_AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| A | Mean Baseline | none | 0.160803 | 0.160123 | 0.129268 | 0.0 | NA | NA | NA | NA |
| A | Previous-season WP Baseline | none | 0.128097 | 0.147388 | 0.111382 | 0.152746 | NA | NA | NA | NA |
| A | Linear Regression | F7 | 0.126179 | 0.134273 | 0.104905 | 0.296813 | NA | NA | NA | NA |
| A | Ridge Regression | F7 | 0.1262 | 0.134259 | 0.104897 | 0.296963 | NA | NA | NA | NA |
| A | Lasso Regression | F7 | 0.126605 | 0.133739 | 0.104537 | 0.302401 | NA | NA | NA | NA |
| A | KNN Regression | F1 | 0.133564 | 0.136992 | 0.105 | 0.268049 | NA | NA | NA | NA |
| A | CART Regression | F1 | 0.135615 | 0.130191 | 0.104393 | 0.338927 | NA | NA | NA | NA |
| A | Random Forest Regressor | F5 | 0.132304 | 0.135431 | 0.105344 | 0.28464 | NA | NA | NA | NA |
| A | XGBoost Regressor | F1 | 0.138755 | 0.137054 | 0.107384 | 0.267385 | NA | NA | NA | NA |
| B | Majority Class + Training Prior Baseline | none | NA | NA | NA | NA | 0.690169 | 0.689575 | 0.543902 | 0.5 |
| B | Logistic Regression | F7 | NA | NA | NA | NA | 0.630119 | 0.628584 | 0.65122 | 0.697395 |
| B | KNN Classifier | F7 | NA | NA | NA | NA | 0.63463 | 0.632295 | 0.642276 | 0.691372 |
| B | LDA | F7 | NA | NA | NA | NA | 0.629941 | 0.628417 | 0.65122 | 0.697277 |
| B | QDA | F0 | NA | NA | NA | NA | 0.659553 | 0.647476 | 0.642276 | 0.691975 |
| B | CART Classifier | F0 | NA | NA | NA | NA | 0.63285 | 0.640955 | 0.643089 | 0.6769 |
| B | RBF SVM | F5 | NA | NA | NA | NA | 0.642135 | 0.64103 | 0.633333 | 0.69067 |
| B | Random Forest Classifier | F2 | NA | NA | NA | NA | 0.631428 | 0.625891 | 0.647967 | 0.702694 |
| B | XGBoost Classifier | F2 | NA | NA | NA | NA | 0.632865 | 0.630021 | 0.64065 | 0.702115 |
| B | Linear SVM | F6 | NA | NA | NA | NA | 0.636049 | 0.63128 | 0.647967 | 0.693435 |
| B | Historical Performance Baseline | F0 | NA | NA | NA | NA | 0.631853 | 0.626717 | 0.650407 | 0.699814 |

## T−60 Injury Verification and Calibration

| evaluation_season_end | model | n_evaluation | ece_10_equal_width | log_loss | auc | accuracy | brier | precision | recall | f1 | specificity | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2024 | T60_F0_matched | 1198 | 0.043595 | 0.62947 | 0.704301 | 0.638564 | 0.21958 | 0.635583 | 0.792049 | 0.705242 | 0.454044 | 247 | 297 | 136 | 518 |
| 2024 | T60_F0_plus_separate_status_counts | 1198 | 0.032603 | 0.61834 | 0.717187 | 0.662771 | 0.214424 | 0.662338 | 0.779817 | 0.716292 | 0.522059 | 284 | 260 | 144 | 510 |
| 2025 | T60_F0_matched | 1218 | 0.022125 | 0.626648 | 0.699428 | 0.648604 | 0.218616 | 0.650064 | 0.767722 | 0.704011 | 0.506306 | 281 | 274 | 154 | 509 |
| 2025 | T60_F0_plus_separate_status_counts | 1218 | 0.024806 | 0.622088 | 0.705786 | 0.649425 | 0.216676 | 0.657754 | 0.742081 | 0.697378 | 0.538739 | 299 | 256 | 171 | 492 |

2023–24 Train2419/Eval1198、2024–25 Train3617/Eval1218；同LDA、同common rows、threshold0.5。兩季LogLoss/AUC/Brier改善；2024–25 Accuracy只增加1場，Recall/F1下降、ECE由0.022125升至0.024806，不能宣稱全面改善。少量極端機率bin樣本少，曲線需連同counts閱讀。

傷病source為SportsDataverse/hoopR整理的NBA官方報告；source URL generated filename曾誤標nba_stats_injury_report_YEAR.csv，成功download log實際為injury_report_YEAR.csv。原結果沒有更動，另存correction overlay。報告依Eastern/DST轉UTC，game+team各自取<=T60的最新已存快照；Unknown／Not Yet Submitted／未列示不視Available。所有selected timestamps及兩季最新raw timestamp重查通過，22例官方header/player-status核對是限定抽樣，不代表所有ID或全隊submission完整。

![T60 Calibration](results/extension_completion_20261212_v2/figures/T60_calibration.png)

## External Experiment Reproduction

所謂40組是40個task×feature×evaluation-year結果列，含minutes、retention與injury，不是40種獨立財務模型。全部成功執行；40/40 primary Loss與樣本數吻合，39/40 all-reported metrics吻合。一個2023–24 B/F0_retention_matched AUC原0.702676498、raw-input重播0.7026751656828691（約1.33e−6），LogLoss及Accuracy吻合。近ties敏感性符合差異量級，但平台環境不完整，不能證明唯一根因；不改機率或降低驗收標準。

Minutes4/4與其Coverage可重現；Retention8/8 primary Loss、7/8 full-reported-metric rows。原injury4/4 full metrics重現：2023–24 Train2422/Eval1195，LL0.628970816→0.616945490；2024–25 Train3617/Eval1219，0.626827097→0.620504595。其T0為嚴格report<tipoff、global game timestamp及Out/Doubtful合併，與T60 per-team／separate counts來源、cohort、時間定義不同，不橫比Loss。

Parquet reader已補pyarrow26.0.1 cp314 Windows wheel，8/8檔可讀、pip check通過；其他既有套件未變。原外部CLI未直接執行；審查後只採本地hash相符inputs與受限pure functions。原六檔沒有明確再散布授權，留本地不進建議Commit。重現不代表其所有可用性／財務口徑假設都被接受。

## Salary Concentration and Real Cases

| team_name | payroll_reference_subtotal | salary_player_coverage | top1_salary_share | top3_salary_share | top5_salary_share | hhi | normalized_hhi | gini | winning_percentage |
|---|---|---|---|---|---|---|---|---|---|
| Boston Celtics | 196193787.0 | 0.882353 | 0.250802 | 0.581334 | 0.832819 | 0.155138 | 0.094791 | 0.586369 | 0.743902 |
| Golden State Warriors | 176714384.0 | 0.882353 | 0.315544 | 0.728107 | 0.82946 | 0.205214 | 0.148443 | 0.656613 | 0.585366 |
| Phoenix Suns | 210557299.0 | 0.833333 | 0.243065 | 0.715191 | 0.833924 | 0.182095 | 0.123674 | 0.612794 | 0.439024 |
| Oklahoma City Thunder | 161738475.0 | 0.888889 | 0.221716 | 0.509217 | 0.656815 | 0.119334 | 0.060623 | 0.472638 | 0.829268 |

| player_name | team_name | player_salary | player_team_salary_share | player_guard_salary_share | player_forward_salary_share | minutes_share | winning_percentage |
|---|---|---|---|---|---|---|---|
| Jayson Tatum | Boston Celtics | 34848340.0 | 0.177622 | 0.16885 | 0.247467 | NA | 0.743902 |
| Stephen Curry | Golden State Warriors | 55761216.0 | 0.315544 | 0.668329 | 0.0 | NA | 0.585366 |
| LeBron James | Los Angeles Lakers | 48728845.0 | 0.263637 | 0.0 | 0.371914 | NA | 0.609756 |
| Devin Booker | Phoenix Suns | 49205800.0 | 0.233693 | 0.384491 | 0.0 | NA | 0.439024 |
| Kevin Durant | Phoenix Suns | 51179021.0 | 0.243065 | 0.0 | 0.677928 | NA | 0.439024 |
| Shai Gilgeous-Alexander | Oklahoma City Thunder | 35859950.0 | 0.221716 | 0.341621 | 0.0 | NA | 0.829268 |

2024–25 Curry reference55,761,216，known team subtotal176,714,384，guard allocation83,433,743；team share31.5544%、guard內66.8329%。2023–24同team actual minutes share12.2115%；2024–25缺精確同季Parquet保留NA，不能拿lagged minutes當當季觀測。其他球員若混合位置按fractional allocation，不重複計整筆薪資。

相近payroll案例按同季known subtotal差<=5%、再依HHI差排序，不按勝率挑樣本。2021–22 DAL/HOU皆完整salary coverage：136,757,605／131,267,550，HHI0.110178／0.206123，WP0.634146／0.243902。這不是控制其他混淆因素的causal matching。

2024–25 PHI/GSW/PHX集中度較高；CHI/DET/ORL/OKC較低，但CHI並非高勝率，GSW/PHX亦不同戰績，故不作「分散越好」斷言。五季各30隊的分季相關如下：

| season_end_year | feature | n | pearson | spearman |
|---|---|---|---|---|
| 2021 | top1_salary_share | 30 | -0.330035 | -0.201181 |
| 2021 | top3_salary_share | 30 | 0.070644 | 0.124541 |
| 2021 | top5_salary_share | 30 | 0.175009 | 0.252423 |
| 2021 | hhi | 30 | -0.161727 | 0.022948 |
| 2021 | gini | 30 | 0.151364 | 0.214326 |
| 2022 | top1_salary_share | 30 | -0.206637 | -0.013139 |
| 2022 | top3_salary_share | 30 | 0.094332 | 0.179045 |
| 2022 | top5_salary_share | 30 | 0.121607 | 0.21089 |
| 2022 | hhi | 30 | 0.006504 | 0.138069 |
| 2022 | gini | 30 | 0.126895 | 0.166797 |
| 2023 | top1_salary_share | 30 | -0.056983 | -0.076623 |
| 2023 | top3_salary_share | 30 | 0.251651 | 0.123399 |
| 2023 | top5_salary_share | 30 | 0.375765 | 0.157924 |
| 2023 | hhi | 30 | 0.187752 | 0.081301 |
| 2023 | gini | 30 | 0.420977 | 0.21851 |
| 2024 | top1_salary_share | 30 | 0.239089 | 0.182407 |
| 2024 | top3_salary_share | 30 | 0.498721 | 0.584905 |
| 2024 | top5_salary_share | 30 | 0.420329 | 0.413871 |
| 2024 | hhi | 30 | 0.537489 | 0.62549 |
| 2024 | gini | 30 | 0.484512 | 0.548112 |
| 2025 | top1_salary_share | 30 | 0.050593 | 0.121699 |
| 2025 | top3_salary_share | 30 | -0.096486 | -0.074223 |
| 2025 | top5_salary_share | 30 | -0.067997 | -0.049928 |
| 2025 | hhi | 30 | -0.053742 | -0.008693 |
| 2025 | gini | 30 | 0.00193 | 0.058175 |

2023–24較高集中度的正相關沒有在2024–25重現。相關性、有限樣本模型預測與因果效果是三個問題；不能用同季r證明下一季增量，也不能把探索性下降稱顯著。

![Concentration Correlations](results/extension_completion_20261212_v2/figures/concentration_correlations.png)

## Literature and External Analytics

七個指定DOI皆有對應書目；[完整查證](docs/research_consolidation_20261212_v1/SEVEN_REFERENCES_VERIFICATION.md)列作者／標題／年／Dataset／Method／Findings／讀取範圍與修正。Katayama全文未取得，具體季數與完整結果保持未確認；不能以二手summary補成已讀結論。Mukherjee卷期年2019與線上2018-12-03並存，不是把2019直接改成錯誤。Sarlis完整作者含Vasilis Chatziilias；Gneiting/Raftery採2007卷期而非較晚網頁上架時間。

Mukherjee的pairwise prior shared success與本研究retained minutes不同；Sarlis的injury-performance分析不證明本研究T60 predictive improvement；Gneiting/Raftery支撐proper probability scores，不保證有限sample的改善顯著；Tashman區分更新inputs與重新估計parameters，本研究B在季內只更新歷史而保持模型固定。

新增文獻維持限定範圍：Simmons/Berri expected vs conditional dispersion、Kim等不同minutes cohort、Pradhan/Leshchinskii luxury-tax mixed models、Papadaki/Tsagris salary-share RF、Yeh/Rice/Dubin live probability evaluation、Rios等長序列LSTM。只讀Abstract的研究不補想像的資料切分。Ouyang等quarter/full-game features是in-game/post-game，不與T60直接按Accuracy排名。NBA Continuity Rankings是描述性背景；ESPN文章不是共同樣本benchmark，BPI官方頁受驗證限制，沒有歷史共同預測可比。既有additional sources和差異見[外部比較](docs/research_consolidation_20261212_v1/EXTERNAL_BENCHMARKS.md)。

## Research Limitations and Reproducibility

僅五個source seasons、一個原Final Test季，A僅30隊，B具dyadic/time dependence，沒有可移植的iid CI/p-value。多個探索blocks存在事後比較optimism，未據此改正式main或繼續搜參。缺薪資會改known denominator、final roster非逐場在隊、Unknown status非健康，published salary reference不保證nominal/base/cap/cash。完整salary-weighted availability沒有可靠point features，2024–25同季exact minutes沒有來源，reference bounds不可當完整Payroll界限。此限制不以新增大規模收集修補。

Windows既有.venv-nba、CPU1、seed42，套件精確版本在根目錄requirements；原科學manifest不改。此次630個extension metric cells直接用保存predictions重算，含新整理R-squared，不fit不predict；433份文件／程式／CSV／JSON／圖檔完整讀取或metadata/hash inventory，圖像解讀另以代表圖目視。新的完整結果表348列，原凍結scores／inputs／six external originals均保留。Public scope只含自有文件／程式與aggregate summaries，不散布外部六檔、逐筆預測、個別資料集、cache或教材。

完整數值與公式欄位見[Table Dictionary](docs/research_consolidation_20261212_v1/TABLE_DICTIONARY.md)，圖表逐項見[Figure and EDA Index](docs/research_consolidation_20261212_v1/FIGURE_AND_EDA_INDEX.md)，來源原路徑保留於CSV供本機追溯；來源未授權者不保證乾淨clone可完整重播。AI協助程式、整理、核對與選段查證，不替代實際數值或人類判讀；不公開聊天紀錄或內部指令。本輪不製作任何投影片／講稿，不Commit或Push。

### Original Seven References: Verified Integration

下表為指定七篇的實際書目與研究用途，不以閱讀摘要冒稱全文；完整作者、日期、資料、方法與限制另見[逐篇驗證](docs/research_consolidation_20261212_v1/SEVEN_REFERENCES_VERIFICATION.md)。

| Reference | Year | Method | Finding_and_Limit |
|---|---|---|---|
| [A game-level analysis of salary dispersion and team performance in the national basketball association](https://doi.org/10.1080/00036840802600335) | 2011 | Salary dispersion／NBA game-level不同球員cohorts | 僅出版社摘要片段；完整結果方向與精確賽季未確認，不引用二手結論 |
| [Prior shared success predicts victory in team competitions](https://doi.org/10.1038/s41562-018-0460-y) | 2019 | Prior shared success／NBA等五類競賽；歷史skill與Logit比較 | 論文報告共享成功帶來額外資訊；不是本研究retained-minutes代理，2019卷期／2018線上皆保留 |
| [A Data-Driven Machine Learning Algorithm for Predicting the Outcomes of NBA Games](https://doi.org/10.3390/sym15040798) | 2023 | 6567 NBA games／歷史efficiency與rolling windows | 不同window表現不同；賽後efficiency擬合不得冒充賽前預測 |
| [A Data Science approach analysing the Impact of Injuries on Basketball Player and Team Performance](https://doi.org/10.1016/j.is.2021.101750) | 2021 | 2010–March2020 missed-game records／傷病分類與統計關聯 | 弱整體關係與不同傷病類別；非T60預測或本研究salary-weighted availability驗證 |
| [The Elements of Statistical Learning](https://doi.org/10.1007/978-0-387-84858-7) | 2009 | Supervised learning／風險與模型評估之理論教材 | 提供Conditional Expectation、LDA、regularization與ensemble依據，非NBA特定實證結論 |
| [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437) | 2007 | Proper scoring rules／機率估計理論 | 支持LogLoss及Brier的目標，不能保證有限sample改善顯著；2007卷期年保留 |
| [Out-of-sample tests of forecasting accuracy: an analysis and review](https://doi.org/10.1016/s0169-2070(00)00065-0) | 2000 | Out-of-sample方法回顧／fixed與rolling origins | 更新動態inputs與重新fit參數不同；多個評估period較能揭露不穩定，非授權本研究重調參 |


## Critical Literature Review and Comparative Evaluation — Documentation Amendment

本節補充完成研究的批判性閱讀，不新增模型或獨立驗證。[逐篇14項評論](docs/critical_review_20261212_v1/CRITICAL_LITERATURE_REVIEW.md)、[11欄文獻矩陣](docs/critical_review_20261212_v1/RESEARCH_COMPARISON_MATRIX.md)、[模型假設與實際分數](docs/critical_review_20261212_v1/MODEL_STRENGTHS_AND_LIMITATIONS.md)構成完整分析。Author-stated、Our appraisal、Unknown分開；Abstract-only不推測split、樣本或結果。原七篇及重要七篇增補文獻均列閱讀範圍。此為研究特色比較，不主張首創性。

### Constructs, Horizons and Fair Comparisons

Katayama的active／regular／all-player cohort與Kim的minutes cohorts提醒：改變納入集合即改變dispersion分母與估計問題。我們已知final-roster薪資小計不等於當場在隊資源；Top-k、HHI、Gini未拆expected／conditional薪資，不能宣稱已重做Simmons/Berri。本研究2023–24與2024–25同季相關及lagged loss的不穩定，不足以推翻他們各自的關係分析。

Mukherjee的pairwise prior shared success含成功的隊友關係；我們historical retained minutes僅衡量保留資源，不含逐對關係及成功品質，負結果不是對其理論的否證。該文更長歷史／跨運動／skills與relations，比我們完整；我們補充的是salary配置的共同baseline增量，不是取代其協作構念。

Horvat歷史效率與窗口更新、Rios長序列、Ouyang前2/3節與全場統計具有不同資訊集合。我們固定模型並更新strictly pre-game histories，不等於其所有rolling安排。Ouyang in-game任務合法，只有挪用當場統計聲稱T−60才時間錯置；SHAP預測歸因不等於可干預的勝負效果。Rios Abstract的9,840 games是sequence length，不是已核實Test樣本數；其72.35% Accuracy不可與本研究直接排名。

Sarlis歷史傷病類型與missed-game burden提供較深健康分類；T−60則檢驗發布時間及當時status增量，兩者互補不互證。Out／Doubtful／Questionable分開、Unknown與Not Yet Submitted不當Available；報告列示不完整，完整salary-weighted availability及player-quality weighting仍缺。

### Model Effect versus Feature Effect

相同資料D及凍結估計流程下，增量是 $\Delta=L_D(\hat f_{F0})-L_D(\hat f_{F0+B})$。不同family／hyperparameters／樣本會同時帶入Model或Tuning Effect。新增模型文件逐項列F0與F7的HP是否相同，避免把所有差距歸features。

| Configuration | Validation Primary Loss | Test Primary Loss | Interpretation |
|---|---|---|---|
| OLS/F0 | RMSE0.130180 | RMSE0.131047 | 同模型historical對照 |
| OLS/F7, selected | RMSE0.126179 | RMSE0.134273 | Validation小優勢未延續 |
| RF Regressor/F5 | RMSE0.132304 | RMSE0.135431 | 較OLS/F7差，但F set也不同 |
| XGBoost Regressor/F1 | RMSE0.138755 | RMSE0.137054 | 不代表所有boosting配置必差 |
| LDA/F0 | LL0.631621 | LL0.626310 | 同模型historical對照 |
| LDA/F7, selected | LL0.629941 | LL0.628417 | Test未優於同模型F0 |
| RF Classifier/F2 | LL0.631428 | LL0.625891 | Test低於LDA/F7，不據此改主模型 |

故不能宣稱linear或ensemble普遍最佳。Ridge/Lasso近似OLS不表示正則化無效，QDA gates通過但loss較差不表示未成功執行。SVM額外時間校準、較小base-fit pool亦須納入比較。Training／Validation差距只是診斷，沒有直接估出Bias–Variance分解各項。

### Contributions with Explicit Counterweights

可支持的研究特色是Incremental Predictive Value、Dual Tasks、position-specific concentration、Temporal Evaluation、Matched F0、proper probability metrics、T−60及負結果透明度。原正式主模型不變；新的minutes與injury改善皆為Post-test Exploratory，並非全指標改善或新Confirmatory Test。

主要不足：A小樣本／一個正式Test季；B重複team與dyadic dependence；未知薪資與非cap/cash的reference口徑；historical publication availability未驗證；不完整game-date membership；缺player-quality-weighted availability及pairwise shared success；沒有同場同cutoff外部benchmark。別篇長期cohort、關係網絡、傷病分類、live calibration inference或long sequences做得更深，不因其目標不同而說它有缺點。

ESLII提供風險／正則化／模型比較框架；Gneiting/Raftery支持LogLoss/Brier的strict propriety，不保證有限樣本顯著；Tashman提醒fixed origins、rolling inputs及parameter recalibration需分開。我們未充分實現多季外部origins、dependent uncertainty、完整分布預測或continuous calibration inference。Future Work只作缺口說明，本次不啟動新研究。

### Numerical Correction and Provenance

外部比較文件的Linear/F7 Test RMSE由誤植0.134873修正為正式CSV的0.13427348713386175，展示六位0.134273。完整Correction Ledger與hash amendment見 [Review Manifest](docs/critical_review_20261212_v1/review_manifest.json)。原CSV、模型、predictions及科學manifest不改，舊documentation seal保留作舊版本快照。本輪未重訓、未調參、未Commit／Push。
