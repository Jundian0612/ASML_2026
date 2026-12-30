# Team Payroll and Roster Position Composition: Incremental Predictive Value for NBA Winning Outcomes

球隊薪資與陣容位置組成：對 NBA 勝負結果的增量預測價值

## Abstract

本研究檢驗：在 Historical Performance 之外，球隊薪資、位置薪資配置與陣容組成是否具有增量的 Out-of-sample Predictive Value。整合資料涵蓋 2020–21 至 2024–25 Regular Season，共 2,583 筆 Player-season、150 筆 Team-season 與 6,000 場比賽；78 筆未知薪資保留缺失，Payroll 僅代表已知季末名單年度參考金額的小計，不是完整 Cap／Dead Cap／Cash Payroll。

正式研究採年度 Lagged Features 與時間切分，以 2021–22／2022–23 訓練、2023–24 選模、2024–25 最終評估，分別進行 Next-season Winning Percentage Regression 與 Home Win/Loss Classification。Validation 選出的主模型為 Linear Regression/F7 與 LDA/F7。

最終 Test RMSE 為 **0.134273**、Log Loss 為 **0.628417**，均未優於同模型 F0 的 **0.131047** 與 **0.626310**。Payroll 與 Position Salary Share 未顯示穩定的增量改善；Roster Composition 有小幅觀測改善，但不足以宣稱穩定或統計顯著。

後續 **Post-test Exploratory Extension** 檢查 Top-k Salary Share、HHI、Gini、Position-specific Concentration、Minutes Share、Historical Retention 與 T−60 Injury Information。

2024–25 的 Minutes Features 將 OLS RMSE 從 0.131047 降至 0.126639、LDA Log Loss 從 0.626310 降至 0.623876；在有合格傷病報告的共同樣本，T−60 Log Loss 從 0.626648 降至 0.622088。兩類資訊在兩個評估年度的主要 Loss 均有方向一致的改善，但不是所有指標都改善，也不是新的獨立 Confirmatory Testing。

薪資集中度效果較小且不穩，Retention 未改善共同基準。研究定位為 **Retrospective Out-of-sample Prediction**，不宣稱已驗證真實歷史部署或因果效果。

Experiment C 進一步以既有凍結 F7 模型執行 **Post-test Exploratory Model-based Scenario Analysis**：固定薪資、歷史戰績與其他輸入，只沿合法 G/F/C 組成替換路徑改變陣容。主 Reference 下，OLS 的 +5 pp Forward→Guard 反應為 +1.930291 個勝率百分點，RF／XGBoost 的平衡 cohort 平均反應僅 +0.303701／+0.025882 pp。此為條件模型反應，不是新的預測性能驗證、因果效果或真實最佳陣容。

另以獨立的 **Post-test Exploratory Feature Transformation Experiment** 比較 T0–T5、固定與有限同預算調參，以及 Historical Controls。Frozen OLS 的 T1 Log Transformation 將 Test RMSE 由 0.134273 降至 0.133122；Frozen LDA 的 T1 將 Log Loss 由 0.628417 降至 0.628042，仍未優於各自 F0。完整二階展開有 Overfitting 警訊，Regularization 可部分緩和；時間順序 Learning Curves 不足以確認樣本數為複雜模型表現較差的主要原因。所有新增比較沿用已查看的年度，不構成新的獨立 Confirmatory Testing。

## Contents

- [Chapter 1. Introduction and Research Questions](#chapter-1-introduction-and-research-questions)
- [Chapter 2. Data Collection and Exploratory Data Analysis](#chapter-2-data-collection-and-exploratory-data-analysis)
- [Chapter 3. Statistical Learning and Experimental Design](#chapter-3-statistical-learning-and-experimental-design)
- [Chapter 4. Formal Prediction Models and Results](#chapter-4-formal-prediction-models-and-results)
  - [4.1 Experiment A — Next-season Winning Percentage Prediction](#41-experiment-a--next-season-winning-percentage-prediction)
  - [4.2 Experiment B — Game-level Win/Loss Prediction](#42-experiment-b--game-level-winloss-prediction)
  - [4.3 Final Testing Results](#43-final-testing-results)
- [Chapter 5. Exploratory Extensions and Salary Analysis](#chapter-5-exploratory-extensions-and-salary-analysis)
  - [5.1 Salary Concentration](#51-salary-concentration)
  - [5.2 Position-specific Salary Concentration](#52-position-specific-salary-concentration)
  - [5.3 Superstar Salary and NBA Case Studies](#53-superstar-salary-and-nba-case-studies)
  - [5.4 Minutes Played and Roster Continuity](#54-minutes-played-and-roster-continuity)
  - [5.5 Injury and Player Availability](#55-injury-and-player-availability)
  - [5.6 Extended Experimental Results](#56-extended-experimental-results)
  - [5.7 Experiment C — Roster Composition Scenario Analysis](#57-experiment-c--roster-composition-scenario-analysis)
  - [5.8 Feature Transformation and Learning Curve Analysis](#58-feature-transformation-and-learning-curve-analysis)
- [Chapter 6. Literature Review and Comparative Evaluation](#chapter-6-literature-review-and-comparative-evaluation)
- [Chapter 7. Discussion and Research Limitations](#chapter-7-discussion-and-research-limitations)
- [Chapter 8. Conclusions](#chapter-8-conclusions)
- [Appendix A. ASML Course and ESLII Integration](#appendix-a-asml-course-and-eslii-integration)
- [Appendix B. Reproducibility](#appendix-b-reproducibility)
- [References](#references)

<a name="chapter-1-introduction"></a>

## Chapter 1. Introduction and Research Questions

### 1.1 Research Background and Motivation

NBA 球隊必須在薪資規範、球員能力與陣容配置之間分配有限資源。高薪球隊可能有較多明星球員，但年度薪資同時受到過往表現、合約時間、年資與市場條件影響。本研究不將金錢支出直接等同於當季競技能力，而是詢問：在已知 Historical Performance 後，Payroll、Roster Composition 與 Position Salary Share 是否仍能降低後續賽季的 Out-of-sample Prediction Error？

原始方向是同賽季的描述性分析：薪資與勝率 Scatter Plot、位置人數與薪資占比、Payroll Efficiency，以及以季末勝率是否至少 50% 建立的早期分類。這有助發現問題，但同季季末資訊並不是該季開始前已知的訊息。舊 In-sample AUC 0.812 的 Target 與目前 Home Win 不同，不能作為新版模型的泛化證據。

### 1.2 Does Money Buy Wins? Research Objectives

「高薪是否贏得更多比賽」至少有三種不同問題：同季薪資是否與戰績相關、已知歷史表現後薪資是否改善未來預測、以及增加支出是否會造成更多勝場。本研究聚焦第二項，並用第一項形成研究動機，不從觀察資料直接回答第三項。

原始研究從同季 EDA 發展為兩項正式預測任務。Experiment A 估計球隊下一季勝率，Experiment B 估計下一場 Home Win Probability；兩者均比較 Historical Performance、Payroll、Roster Composition 與 Position Salary Share 的 F0–F7 組合。延伸分析進一步區分「資源總量」、「分配集中程度」與「實際投入／賽前可用資訊」，避免把不同構念視為同一種球星效果。

| ID | Research Question | Main Evidence |
|---|---|---|
| RQ1 | Team Payroll 是否改善下一季或單場預測？ | 同模型 F0/F1 |
| RQ2 | Roster Position Composition 是否有額外資訊？ | 同模型 F0/F2 |
| RQ3 | Position Salary Share 是否改善？ | 同模型 F0/F3 |
| RQ4 | 全部配置資訊是否優於 Historical Performance？ | 同模型 F0/F7 |
| RQ5 | 不同模型的 Generalization 如何？ | 凍結家族代表，不以 Test 重選 |
| RQ6 | Regression 與 Classification 的發現是否一致？ | 分別按 RMSE／Log Loss 解讀 |
| RQ7 | 改善是否具有統計或實務意義？ | Loss 幅度、相依性與不確定性限制 |
| RQ8 | 哪些資料與驗證限制仍影響結論？ | Publication Vintage、Salary Basis、Membership 與單一 Test Season |
| RQ-C | 固定薪資、歷史表現與其餘模型輸入，改變陣容組成時預測如何反應？ | 凍結 F7 的合法 Scenario、Joint Support、Ternary 與 ICE；不是 Causal Effect |

### 1.3 Association versus Prediction versus Causality

Association 是觀測變數之間的共同變動；Prediction 是以已定義資訊集降低未來或保留樣本的 Loss；Causality 則詢問介入所造成的效果。本研究沒有隨機分配薪資、識別工具變數或其他因果設計。即使薪資與勝率有相關，若其訊息已被上一季勝率吸收，加入薪資仍未必改善有限樣本的估計；新增變數也可能增加估計不穩定性。因此「相關」不是「有增量預測價值」，後者也不是「提高薪資會造成更多勝場」。

### 1.4 Research Framework

年度配置先 Lag 一季，再與嚴格賽前的歷史表現整合；模型在 Validation 後凍結，再以 Development Data 重新擬合並評估正式 Test。已看過 Test 後提出的延伸問題另標示 Exploratory，不回頭改主模型。Experiment C 是框架中的另一分支：不重新訓練或評估新模型，只向既有估計器輸入受約束的配置，檢查 Joint Support 與條件反應；它不沿箭頭返回正式 Model Selection。

![Research Framework](results/prediction_phase3_20261207_v2/figures/02_research_framework.png)

**Dataset Split:** Design; no performance estimate. **Axes / Reading:** 箭頭由先前年度特徵／Strict Pregame History 流向凍結設定、Development Refit 與 Test；無數值座標。 區分資料、估計、選擇與評估，不能把框架本身當成效果證據。

<details>
<summary> Research framework: Mermaid source </summary>

```mermaid
flowchart LR
    S[Source season t final reference data] --> L[Lag by team ID]
    L --> X[Features for target season t plus 1]
    P[Strictly earlier completed games] --> B[Pregame history for Experiment B]
    X --> M[Frozen estimator]
    B --> M
    M --> Y[Predicted value or probability]
    Y --> E[Evaluate after outcome occurs]
    M --> C[Post-test frozen-model scenarios]
    Q[Constrained G F C changes with other inputs fixed] --> C
    C --> I[Support diagnostics and ICE - not causal effects]
```

</details>

<a name="chapter-2-data-collection-and-dataset"></a>
<a name="chapter-3-exploratory-data-analysis"></a>

## Chapter 2. Data Collection and Exploratory Data Analysis

研究先界定每筆資料代表什麼，再分析其分布。資料整合與 EDA 並不等同完整合約查核，也不以同季相關性取代後續預測驗證。

### 2.1 Research Evolution and Source Selection

早期程式從公開球隊戰績、球員薪資與位置資訊整合 Team-season 與 Game-level 資料。Salary Validation 發現同一 Season–Team–Player 可能包含多份合約、Two-Way、Buyout 或 Dead Cap，而 Base Salary、Cap Hit、現金支付與年度參考數值不能直接互換。姓名相似也不能證明身分相同。故沒有為提高查核率任意合併衝突金額、將缺薪資補 0 或宣稱舊表已 100% 驗證。

課程研究的重心隨後回到 Feature Engineering 與 Model Evaluation，而非自行重建完整合約交易歷史。A `llimllib/nba_data` 提供已整理的歷史 roster、NBA IDs、positions、team game logs 與 schedule。C `edwinjeon/NBA-Salary-Prediction` 的 annual salary-only CSV 作唯一薪資補充來源。C 的 merged Kaggle/GitHub CSV 在取得時 hash 相同，不是獨立兩票驗證。

B Salary Cap & Contracts 候選當時遇到 403/401，未繞過；D HoopViz 部分賽季 games 不足，且 team salary 是 average，未選為本研究的完整總額。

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

### 2.4 Prediction-oriented EDA and Correlation Analysis

原始 EDA 涵蓋同季 Payroll–Winning Percentage、Roster Composition、Position Salary、Payroll Efficiency、Correlation、Season Comparison。Payroll Efficiency 只是以特定薪資分母計算的觀測比值，不是因果投資報酬。舊 Payroll/Salary Cap Ratio 與新版除以聯盟平均薪資小計的 Payroll Ratio 不同。本報告以新版 Prediction-oriented EDA 為模型相關證據，舊圖僅作研究動機，不混用兩者定義。

新版 Training-only EDA 使用目標季 2021–22、2022–23，包含 Target Distribution、Feature Correlation、VIF、Design Matrix Rank 與 Condition Diagnostics。另有明確標示的 Training/Validation Distribution Diagnostics，展示季節分布、Home/Away Difference 與 Missingness；沒有依 Testing EDA 修改變數。首場 Dynamic Features 有缺值，即使年度已知薪資小計非 NA，其財務內容仍可能不完整。

既有 Training-only Pearson Correlation：A 的 Previous-season WP 與下一季 WP 為 0.602677，Lagged Payroll Ratio 為 0.401413；B 的 Previous-season WP Difference 與 Home Win 為 0.218098，Pre-game Cumulative WP Difference 為 0.228929。這些是 marginal correlations，不代表其他變數固定後的增量效果。相關 Features 也會分攤 Permutation Importance。

G/F/C 份額相加為 1，含 Intercept 全部入模必有完全共線性；Standardization 不會改變線性依賴。省略 Center 可解除這一個精確約束，但不保證其餘 Features 的 VIF 很低。模型保持預先定義的 F0–F7，而非看到相關矩陣後以 Test 挑變數。

本章與結果章的圖均引用既有正式產出。每張重要圖的 axes、split、用途與限制見 [Figure Interpretation](docs/publication/figure_interpretation.md)，完整圖檔見 [Figure Inventory](docs/publication/figure_inventory.csv)。

#### A Training Correlation

![A Training Correlation](results/prediction_phase2_20261206_v3/figures/eda_A_training_correlation.png)

**Dataset Split:** Training-only. **Axes / Reading:** X/Y 是 Training features 與下一季 target；顏色是 Pearson r（−1 到 1）。 60 個 Training team-seasons 的 marginal correlation；Payroll r=.401413 不證明控制歷史後有增量價值。

### 2.5 Descriptive Statistics and Feature Distributions

以下逐季摘要直接取自保存的 EDA，沒有重新從 Test 計算。`target_end_year=2022/2023` 分別是 2021–22/2022–23 targets；年度 Features 來自其前季。Payroll Ratio 的來源季聯盟平均為 1 是定義，不是模型表現。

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

![Training Winning Percentage Distribution](results/prediction_phase2_20261206_v3/figures/eda_A_target_distribution.png)

**Figure — Training Winning Percentage Distribution.** Training-only 的下一季 Winning Percentage 分布；橫軸為勝率、縱軸為頻數。只展示目標尺度與樣本範圍，不是 Test 選模依據。

![Home Win Distribution by Development Split](results/prediction_phase2_20261206_v3/figures/eda_B_target_distribution.png)

**Figure — Home Win Distribution by Development Split.** Training／Validation 的 Home Win 類別分布；顯示類別比例，不是獨立球隊數或季前勝率。

![Annual Features by Target Season](results/prediction_phase2_20261206_v3/figures/eda_A_feature_by_season.png)

**Figure — Annual Features by Target Season.** 橫向比較不同 Target Season 的 Lagged Features 分布；年度標籤屬於 Target，資料內容來自前季。

![Known Player Salary Distribution](docs/research_consolidation_20261212_v1/figures/player_salary_distribution.png)

**Figure — Known Player Salary Distribution.** 五季已知年度薪資參考值的描述性分布；缺薪資沒有補 0。這是全資料 EDA，不用於正式 Test 的 Feature Selection。

### 2.6 Multicollinearity and VIF

 $`VIF_k=1/(1-R_k^2)`$，其中輔助回歸以其餘 predictors 解釋第 k 欄；這只是 Training-only 診斷，不用 Test 刪 Features。兩個 no-history flags 高相關與 composition 特性均需注意，Scaler 不會修復線性依賴。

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

B Training Home Win=1,383/2,460（56.22%）、Validation=668/1,230（54.31%），來自原 Prior Baseline 的 TP/FP 數量；不是該實驗從 Test 做 EDA。

### 2.7 Payroll Efficiency and Historical EDA

舊圖的 Payroll Efficiency、Payroll–Winning Percentage 與位置配置，屬原始同季資料的描述性分析，不與新版年度 Reference Payroll 及 Temporal Prediction 混用。特別是舊 Payroll/Salary Cap Ratio，分母是制度門檻；新版 Payroll Ratio 的分母是來源季聯盟平均已知薪資小計。兩者不能只因名稱近似就互換。

原始九張 EDA 的路徑、資料範圍與口徑限制保留於 [Figure and EDA Index](docs/research_consolidation_20261212_v1/FIGURE_AND_EDA_INDEX.md)。它們並非全部重新公開於當前 Git tree；公開圖表與本地歷史圖的差別見 [完整53項 Inventory](docs/research_consolidation_20261212_v1/complete_figure_inventory.csv)。新版重要圖與實際統計表在本章及 Chapter 5 呈現，不把舊 In-sample AUC 當成新研究的泛化證據。

<a name="chapter-4-statistical-machine-learning-framework"></a>
<a name="chapter-5-feature-engineering"></a>
<a name="chapter-6-lagged-prediction-and-temporal-data-leakage"></a>
<a name="chapter-7-feature-set-experiments"></a>
<a name="chapter-8-experimental-design"></a>
<a name="chapter-11-evaluation-metrics"></a>
<a name="chapter-12-hyperparameter-tuning-and-model-selection"></a>

## Chapter 3. Statistical Learning and Experimental Design

本章由理論決策規則推進到可實作的資料與評估流程。理論最優函數、實際估計模型，以及有限賽季上的觀測分數是三個不同層次。

### 3.1 Statistical Learning, Conditional Risk and Bias–Variance

令  $`D=\lbrace (X_i,Y_i)\rbrace _{i=1}^n`$  為 Training observations， $`\hat f_D`$  為估計函數。Regression 輸出連續勝率；Classification 估計機率  $`p(x)=P(Y=1\mid X=x)`$  與類別。一般風險為

$$
R(f)=\mathbb E[L(Y,f(X))],\qquad R^*=\inf_f R(f).
$$

Expected Prediction Error 是在指定未來資料分布下的預期 Loss；有限 Test 平均只是特定後續賽季的觀測估計。Bayes Risk 取決於未知真分布，不能把本研究最低分數直接稱 Bayes Risk。

<a name="41-conditional-expectation-under-squared-error"></a>

#### 3.1.1 Conditional Expectation under Squared Error

固定  $`X=x`$，令  $`m(x)=E[Y\mid X=x]`$，任何常數決策  $`a`$  皆滿足

$$
E[(Y-a)^2\mid x]=E[(Y-m(x))^2\mid x]+(m(x)-a)^2,
$$

因  $`E[Y-m(x)\mid x]=0`$  使交叉項消失。第一項不隨  $`a`$  改變，故  $`a^*=m(x)`$。此為所有可測函數中的理論最優規則；Linear Regression 只在有限線性函數類別內估計，並不保證恢復真實  $`m(x)`$。

<a name="42-bayes-classifier-and-probability-losses"></a>

#### 3.1.2 Bayes Classifier and Probability Losses

Binary 0–1 Loss 下，預測 1 的 conditional risk 為  $`1-p(x)`$，預測 0 為  $`p(x)`$，故等成本 Bayes Rule 為  $`1\lbrace p(x)\ge 1/2\rbrace`$，Bayes conditional risk 為  $`\min(p,1-p)`$。不對稱成本時 threshold 可不同，但本研究事前固定 0.5，未以 Test 調 threshold。

若以機率  $`q`$  作決策，conditional Log Loss 為  $`-p\log q-(1-p)\log(1-q)`$；導數為  $`-p/q+(1-p)/(1-q)`$，在  $`q=p`$  達最低值（邊界取極限）。同理 conditional Brier Loss 為  $`p(1-q)^2+(1-p)q^2=p(1-p)+(q-p)^2`$，最優亦為  $`p`$。這說明估計 Posterior Probability 不等同僅追求分類正確率。

<a name="43-biasvariance-tradeoff"></a>

#### 3.1.3 Bias–Variance Tradeoff

若  $`Y=f^*(x)+\epsilon`$，固定  $`x`$、 $`E[\epsilon\mid x]=0`$、Variance 有限且未來 Noise 與 Training sample 獨立，則

$$
E_{D,Y}[(Y-\hat f_D(x))^2\mid x]=\sigma^2(x)+\lbrace E_D[\hat f_D(x)]-f^*(x)\rbrace ^2+\mathrm{Var}_D(\hat f_D(x)).
$$

加減  $`E_D\hat f_D(x)`$  後，零均值交叉項消失，得到 Noise、Squared Bias 與 Variance。這是標準條件下的恆等式；本研究沒有獨立重複抽樣估計三個分量，不能以一條 Training/Validation 曲線直接量出它們。NBA 比賽有球隊、對手及時間相依，季節分布亦可能不同。

過簡模型可能 Underfit；高複雜度模型能降低 Training Error，卻可能擬合 Noise 而 Overfit。Regularization、較大 K、限制 Tree Depth/Leaf Size、Boosting Learning Rate 是控制自由度的方法，不保證每次都降低 Test Error。Generalization 必須以未用於選模的後續資料評估，而非看 Training fit。

### 3.2 Feature Engineering and Mathematical Definitions

令  $`R_{jt}`$  為 Team  $`j`$  在 Source Season  $`t`$  的 unique final-roster players， $`K_{jt}\subseteq R_{jt}`$  為薪資已知者； $`s_{it}`$  為年度參考 Salary， $`w_{ip}\ge0`$  是 Position  $`p\in\lbrace G,F,C\rbrace`$  權重且合計 1。

$$
P^{obs}_{jt}=\sum_{i\in K_{jt}}s_{it},\quad \bar P_t=\frac1{30}\sum_{j=1}^{30}P^{obs}_{jt},\quad PR_{jt}=P^{obs}_{jt}/\bar P_t.
$$

$$
RC_{jtp}=\frac{\sum_{i\in R_{jt}}w_{ip}}{\lvert R_{jt}\rvert},\quad PS_{jtp}=\sum_{i\in K_{jt}}w_{ip}s_{it},\quad SS_{jtp}=PS_{jtp}/P^{obs}_{jt}.
$$

Roster Composition 衡量「人數位置配置」，Position Salary Share 衡量「已知薪資的位置配置」；薪資高的少數 Guard 可有低人數比例但高薪資比例。分子分母採同 cohort 與薪資口徑，不把 Dead Cap 混入位置分母。未知薪資不填 0，故  $`P^{obs}`$  與  $`SS`$  都可能受缺漏影響；Unknown Position 目前為零不代表未知 Salary 為零。

Payroll Ratio 用 Source Season 聯盟平均作 contextual normalization；例如（**示意值，非實驗資料**）小計 120、聯盟平均 100，Ratio 為 1.2。這不等於 Salary Cap Ratio，也不代表超過 Tax Threshold 20%。來源期聯盟平均是變數定義，不是在 Target Test 上估計 StandardScaler。

$$
WP_{jt}=W_{jt}/G_{jt},\qquad \Delta Z_g=Z_{home,t}-Z_{away,t}.
$$

對 Experiment A，Features 是上述 Season  $`t`$  變數、Target 為  $`WP_{j,t+1}`$。對 B，年度 predictors 均為 Home–Away Difference。動態資料以  $`H_j(g)=\lbrace h:date(h)<date(g),\ h\text{ is a completed same-season regular game of }j\rbrace`$  定義：

$$
CWP_j(g)=\frac{\sum_{h\in H_j(g)}Win_{jh}}{\lvert H_j(g)\rvert},\quad R_kWP_j(g)=\frac{\sum_{h\in Last_k(H_j(g))}Win_{jh}}{\min(k,\lvert H_j(g)\rvert)},\ k=5,10.
$$

無同季歷史時分母為零，保留 NA，並設  $`N_j(g)=1\lbrace \lvert H_j(g)\rvert=0\rbrace`$；不把首場當 0% 勝率。Rest Days 為比賽日期減前次同季 Regular Season 比賽日期再減 1；首場仍 NA，不假裝含季前、季後及傷病的完整休息。兩隊 Difference 只要任一方無歷史便可為 NA，交給當前 fit pool median 處理，兩個 flags 保留。未發現同隊同日多場的模糊排序；若有，date-only 不能以 ID 猜時間。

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

完整  $`RC_G+RC_F+RC_C=1`$，且薪資 Share 在該已知 cohort 亦加總 1，因此含 Intercept 只用 G/F，省略 C；C 的分量仍保存作稽核。不能將提高 G 但其他兩類完全不變當作合法 composition intervention。原資料中有 Salary Cap Ratio 等欄位，但不在凍結 Features 中，未宣稱做過該 ablation。

每個 Pipeline 依序 `SimpleImputer(strategy='median', keep_empty_features=True)`、`StandardScaler`、Estimator。 $`z_{ik}=(\tilde x_{ik}-\mu_k)/\sigma_k`$，median、 $`\mu_k`$  及  $`\sigma_k`$  只由當前 Training pool 估計，Validation/Test 只 transform。StandardScaler 採 fit pool 的 population-standard-deviation convention。Trees 不必 scaling，但沿用相同 deterministic preprocessing。Player Salary 本身未被 median 補值；補的是模型 Feature matrix 的 NA。實作見 [Phase 1](prepare_prediction_stage1.py) 與 [Phase 2](run_prediction_phase2.py)。

### 3.3 Lagged Prediction and Temporal Data Leakage

Contemporaneous Analysis 以當季完整年度配置解釋同季戰績；如果名單或薪資已包含季中調整與季末資訊，這不是季前 Prediction。新版以  $`X_{jt}\to Y_{j,t+1}`$，B 再加入嚴格賽前的當季已完成結果。

例如預測 2024–25 使用 2023–24 年度 Features，不使用 2024–25 季末 Salary 或勝率。2024–25 的 74 筆缺薪資因此不是這次 Test 的年度 predictor 缺漏；Test 來源期只有一個有缺薪資的 Team-season，影響其 82 場，而非依當季缺薪資刪除 Detroit。

Temporal Data Leakage 包含 Target-season final standings、當場／未來比分、未 Shift 的 rolling mean、以全部資料估 Scaler/Imputer，以及拿 Test 選 Features/Hyperparameters。以先開全表再事後過濾也不如分檔白名單嚴格；Phase 2 透過讀取白名單隔離 Test Features/Labels。

然而 Source Season 標籤較早，只證明 economic-time alignment，不證明該檔案在當年已公開。Roster 來源快照於 2026 取得，歷史修訂／publication-vintage gate 仍未證實。因此研究只能稱 **Retrospective Out-of-sample Prediction**，不是已驗證的真實賽前部署。B 是 rolling game-day forecast：已完成 Test 比賽可更新下一場 history state，但不更新模型、前處理、校準器或 threshold，亦非季初一次預測整季。

### 3.4 F0–F7 and Incremental Predictive Value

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

對同家族  $`m`$，定義  $`\Delta_{m,F}=Loss(m,F)-Loss(m,F0)`$；負值表示觀測改善。Historical Performance Baseline 防止把已反映在歷史實力的薪資訊息誤認成獨立新增價值。跨家族比較（例如 Linear/F0 與 RF/F7）同時更改模型與變數，不能單獨歸因 Feature Effect。

本研究重點同家族 F0/F7。Primary Linear 與 LDA 的 Hyperparameters 在各 F sets 相同，該對照較直接；其他家族原本可各自選不同 Hyperparameters，`same_hyperparameters_as_F0` 已標示，此時比較的是不同特徵下的凍結估計流程，不是保持所有學習設定不變的純變數效應，更非因果作用。

**Improvement Sign Convention.** 原正式 Feature-set 討論採以下定義，負值表示改善：

$$
\Delta_{-}=L_{extended}-L_{baseline}.
$$

彙整結果 CSV 的 `absolute_improvement` 則定義如下，正值表示改善：

$$
\Delta_{+}=L_{baseline}-L_{extended}=-\Delta_{-},
\qquad I_{relative}=\frac{\Delta_{+}}{L_{baseline}}.
$$

本報告結果表沿用 CSV 的 `absolute_improvement`，不翻轉任何來源數值。RMSE Improvement 是兩個 pooled RMSE 相減，不是逐筆「RMSE」平均；同樣本 Log Loss／Brier 的差才可直接表示為平均逐場 Loss 差。

### 3.5 Temporal Train, Validation, Testing and Refit

| Role | Season | A Rows | B Games |
|---|---|---|---|
| Initial history | 2020–21 | 0 | 0 |
| Training targets | 2021–22 / 2022–23 | 60 | 2460 |
| Validation target | 2023–24 | 30 | 1230 |
| Development refit | 2021–22 to 2023–24 | 90 | 3690 |
| Final Test target | 2024–25 | 30 | 1230 |

Training 用於估計參數、median 與 scaler；Validation 比較有限候選、選擇 Hyperparameters/Model/Feature Set；Testing 在凍結後僅評估。Season-based split 比 Random Split 更符合「較早資料預測後季」目標，也避免同一年度配置跨 train/test 的不實便利，但不能消除 team/time dependence 或 snapshot-vintage 問題。

Phase 2 固定 Seed 42、CPU 單執行緒與有限 grid；A 以 Validation RMSE、B 以 Validation Log Loss 選擇。差距不超過  $`10^{-6}`$  視為 numerical tie，B 輔以 AUC 及較簡模型。預先給定 absolute loss difference ≤0.005 的 competitive rule 是簡潔性偏好，不是 equivalence test。

凍結檔保存 132 組 model×Feature Set 設定，主模型 A Linear/F7、B LDA/F7 不再改動。Phase 3 一般模型以 90/3,690 development rows 重估 preprocessing 與模型參數；SVM 例外依原流程，base/imputer/scaler fit 前兩季 2,460、sigmoid calibration fit 2023–24 的 1,230，然後固定評估 Test。

所有主模型與預定 sensitivity fits 在 Test 解鎖前完成。Test 不用於 Feature Selection、Preprocessing Parameter Estimation、調參、Threshold 或 Model Selection。更早描述性研究曾檢視 2024–25 outcomes，因此不宣稱這是整個專案絕對從未看過的 pristine Test；Phase 2 未用其選模的工作流限制仍成立。

<a name="fig-01--temporal-train--validation--test-timeline"></a>

#### 3.5.1 Fig-01 — Temporal Train / Validation / Test Timeline

![Temporal Train / Validation / Test Timeline](results/prediction_phase3_20261207_v2/figures/01_train_validation_test_timeline.png)

**Dataset Split:** Design; no performance estimate. **Axes / Reading:** 時間向右，方塊為初始歷史、Training、Validation、Test；無數值 Y-axis。 展示年度角色與 final development refit，不是模型績效；時間較早不證明資料當年已發布。

### 3.6 Evaluation Metrics

<a name="regression-metrics"></a>

#### 3.6.1 Regression Metrics

令  $`r_i=y_i-\hat y_i`$， $`\bar y_{eval}`$  為 evaluation targets 的平均：

$$
SSE=\sum_i r_i^2,\quad MSE=\frac{SSE}{n},\quad RMSE=\sqrt{MSE},\quad MAE=\frac1n\sum_i\lvert r_i\rvert,
$$

$$
R^2=1-\frac{SSE}{\sum_i(y_i-\bar y_{eval})^2},\quad MPE=\frac1n\sum_i(\hat y_i-y_i).
$$

SSE 隨樣本數改變；MSE 對大誤差平方懲罰；RMSE 回到勝率尺度，故作 A 的主要 Validation 指標。MAE 較不放大極端誤差。 $`R^2<0`$  表示 SSE 超過 evaluation-mean constant 的誤差，不是計算錯誤；其分母使用 evaluation mean 是 metric 定義，不代表模型拿 Test mean 作 predictor。若 targets 全相同，分母為零須另記不可用情況。

**示意值，非實驗結果：** targets (0.4,0.6)、predictions (0.5,0.5)，SSE=.02、MSE=.01、RMSE=.1、MAE=.1、 $`R^2=0`$。

<a name="classification-metrics-and-worked-confusion-matrix"></a>

#### 3.6.2 Classification Metrics and Worked Confusion Matrix

實際主模型的 Confusion Matrix 與計算例見 [Section 4.3](#43-final-testing-results)。

$$
Accuracy=\frac{TP+TN}{n},\quad Precision=\frac{TP}{TP+FP},\quad Recall=TPR=\frac{TP}{TP+FN},
$$

$$
Specificity=\frac{TN}{TN+FP},\quad FPR=\frac{FP}{TN+FP},\quad F1=\frac{2TP}{2TP+FP+FN}.
$$

Accuracy 的實際數值另於結果節列示。Precision 是預測 Home Win 者中實際勝利比例；Recall 是實際 Home Win 被抓到比例；Specificity 是實際 Away Win 被判對比例。Precision/Recall/F1 零分母依程式為 0，Specificity 無分母留 NA。

ROC Curve 改變 threshold 繪  $`(FPR,TPR)`$；AUC 可寫  $`P(S^+>S^-)+\tfrac12P(S^+=S^-)`$，衡量 ranking，不固定單一分類 threshold，也不是 probability calibration。

$$
LogLoss=-\frac1n\sum_i[y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)],\quad Brier=\frac1n\sum_i(y_i-\hat p_i)^2.
$$

Log Loss 對錯誤且極有信心的預測懲罰較大，故 B 用它選 probability model；數值計分固定  $`\epsilon=10^{-15}`$，不改 raw probabilities。Brier 有界並衡量整體 probability quality，但非純 calibration 指標。

**示意值：** 真值為 1，p=.51 與 p=.99 都分類正確，但 Log Loss 約 .673 與 .010，不是同等機率品質。AUC 對保持排序的單調變換可不變，變換後的機率卻可能更不校準。

Calibration Curve 使用預先固定五個 probability bins，橫軸  $`\bar p_b=\sum_{i\in B_b}p_i/\lvert B_b\rvert`$、縱軸  $`\bar y_b=\sum_{i\in B_b}y_i/\lvert B_b\rvert`$，並保留每 bin count。接近 identity line 僅為該有限樣本的診斷，不能證明真實 posterior；bins 稀疏及 team dependence 亦限制判讀。

### 3.7 Hyperparameter Tuning and Frozen Model Selection

Phase 2 共 300 次有限候選評估（A 138、B 162），成功 300、skipped 0；132 個 model×F 組合選出各自設定，沒有反覆擴大 grid、Test early stopping 或 threshold search。

候選 grid 如下，數值直接從保存的 search CSV 擷取，列出的不同參數 dict 是有限組合，而不是任意 Cartesian Product。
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

各家族完整 Validation 代表結果已在 Sections 4.1／4.2 四分割表呈現；所有 model×F 的完整 Validation 結果另外提供 [Regression](results/prediction_phase2_20261206_v3/regression_train_val_results.csv) 與 [Classification](results/prediction_phase2_20261206_v3/classification_train_val_results.csv)。主 A Linear/F7 Validation RMSE 0.126179，Persistence 0.128097；主 B LDA/F7 Log Loss 0.629941，固定 Historical Logistic/F0/C1 為 0.631853。其差異不自動達統計顯著。

不要混淆經選參的 Logistic/F0 與固定 C1 Historical Baseline；它們可能不同。Validation winner 經多候選篩選可能有 selection optimism，只有一個 Validation season 也限制穩定性。因此保留主模型，Phase 3 僅 refit 已凍結設定；Test 排序改變不授權重選。

完整 132 組 Training／Validation 分數保留於 [Appendix B](#appendix-b-reproducibility) 的可展開表。它們是凍結紀錄，不是新的搜尋或額外獨立驗證。

<a name="chapter-9-experiment-a--next-season-winning-percentage-prediction"></a>
<a name="chapter-10-experiment-b--game-level-winloss-prediction"></a>
<a name="chapter-13-final-testing-results"></a>
<a name="frozen-model-family-comparison"></a>

## Chapter 4. Formal Prediction Models and Results

正式比較使用 Chapter 3 的同一 Temporal Split。以下先說明實際模型，再呈現不同 Fit Pools 的結果。主模型仍為 **Linear Regression/F7** 與 **LDA/F7**；不因 Test 排名改變而替換。

### 4.1 Experiment A — Next-season Winning Percentage Prediction

目標  $`Y_{j,t+1}=W_{j,t+1}/G_{j,t+1}`$，估計  $`E[Y_{j,t+1}\mid X_{jt}]`$，以 Training 擬合並用 Validation RMSE 比較。以下逐一說明九種實際方法；全數成功，沒有以缺失方法補造分數。模型使用同一 temporal split；全部實際設定見 [Selected Models](results/prediction_phase2_20261206_v3/selected_models.json)。

<a name="a1-mean-baselinea2-previous-season-wpweeks24esl27"></a>

#### 4.1.1 A1 Mean Baseline／A2 Previous-season WP

 $`\hat f(x)=\bar y_{fit}`$  最小化 constant function class 的 empirical SSE；persistence 為  $`\hat y_{j,t+1}=WP_{jt}`$，沒有 fitted slope。前者無 features，後者使用歷史勝率但不估 slope，不能與 Linear/F0 視為相同模型。優點是透明、低 variance；限制是未捕捉變動、persistence 可能延續前季 noise。沒有 hyperparameters。

<a name="a3-linear-regressionweek3esl3"></a>

#### 4.1.2 A3 Linear Regression

$$
\hat\beta=\arg\min_{\beta_0,\beta}\sum_i(y_i-\beta_0-z_i^T\beta)^2,\quad
\hat f(x)=\hat\beta_0+z(x)^T\hat\beta.
$$

線性 conditional mean 是 working approximation；Gaussian/homoscedasticity 不是計算 OLS point predictions 的必要條件，本研究不做傳統 iid 係數 p-values。優點是小樣本可解釋；限制是非線性、相關 features 及 extrapolation，預測可能超出[0,1]。主設定 F7 含 6 個 predictors、intercept，共 7 個線性參數，非 60/90 個「獨立薪資效果」。

<a name="a4-ridgea5-lassoweek3esl3-34"></a>

#### 4.1.3 A4 Ridge／A5 Lasso

$$
\hat\beta_R=\arg\min\lbrace \mathrm{SSE}+\alpha\lVert \beta\rVert_2^2\rbrace ,\quad
\hat\beta_L=\arg\min\lbrace \tfrac1{2n}\mathrm{SSE}+\alpha\lVert \beta\rVert_1\rbrace .
$$

intercept 不 penalize；features 先用 fit pool StandardScaler。Ridge shrinkage 降低不穩定性但增加 bias；Lasso 可產生 sparsity，相關 predictors 可能互相替代，不等於選出真因果變數。兩套 objective scaling 不同，不直接比較 alpha 數值大小。家族代表 F7：Ridge alpha=.1；Lasso alpha=.001,max_iter=10000；所有 F sets 實際設定見凍結 CSV。

<a name="a6-knn-regressionweeks2b7esl213"></a>

#### 4.1.4 A6 KNN Regression

$$
\hat f(x)=k^{-1}\sum_{i\in N_k(z(x))}y_i.
$$

uniform weights，距離為 fit-scaled Euclidean；需要局部鄰近代表性。小 k 較靈活但 variance 可能高，維度增加鄰域稀疏；不外推出 observed neighbor targets 範圍。代表 F1/k10；其他 F sets k5/10/20 由原 Validation 凍結，不能把不同 k 的 F0/F7 差全當純 feature 改變。

<a name="a7-cart-regressionweek8esl9-92"></a>

#### 4.1.5 A7 CART Regression

$$
\hat f(x)=\sum_{m=1}^M c_m\mathbf1(x\in R_m),\quad
c_m=\mathrm{mean}_{i:x_i\in R_m}y_i.
$$

greedy recursive splits 降低 child SSE，不是全域最優 tree 搜尋；leaf mean 最小化該 leaf 的 SSE。代表 F1 depth3/min_samples_leaf5。可捕捉 interaction、不需線性均值假設；限制是小樣本不穩定、piecewise constant 及 boundary 跳躍。使用 depth/leaf 限制，沒有執行額外 cost-complexity pruning 或新 alpha search，不把教材介紹等同實際實作。

<a name="a8-random-forest-regressorweek1213esl1516"></a>

#### 4.1.6 A8 Random Forest Regressor

$$
\hat f_{RF}(x)=B^{-1}\sum_{b=1}^B T_b(x).
$$

bootstrap Training rows、平均弱樹，通常降低 variance 但不保證較低 Test loss。代表 F5：200 trees,depth3,leaf5。**本實作 Regression max_features=1.0，每次 split 可用全部 features；不能宣稱這個 Regression 版本使用 sqrt feature subsampling。** 樹的差異主要來自 bootstrap 及可能的 tie 隨機性。年資料僅 90 development rows、相依及 weak incremental signal 可能限制收益，這是可能解釋，不是已識別機制。

<a name="a9-xgboost-regressorweek1213esl1016的延伸實作"></a>

#### 4.1.7 A9 XGBoost Regressor

$$
\hat y_i=F_0+\sum_{b=1}^B\eta f_b(z_i),\quad
\mathcal L=\sum_i\ell(y_i,\hat y_i)+\sum_b\Omega(f_b),\quad
\Omega(f)=\gamma T+\tfrac\lambda2\sum_{j=1}^T w_j^2.
$$

$$
\tilde{\mathcal L}_b=\sum_i[g_i f_b(x_i)+\tfrac12h_i f_b(x_i)^2]+\Omega(f_b),\qquad
w_j^*=-G_j/(H_j+\lambda)\quad(\text{fixed tree; zero L1 penalty}).
$$

reg:squarederror 對應平方 loss；hist 是近似 split search，不聲稱全域最優。代表 F1：100 trees,depth1,eta=.03,lambda10,CPU hist。優點是逐步改善 additive fit 及 interaction；限制是樣本不足、overfitting／hyperparameter sensitivity。無 early stopping。XGBoost 不是 2009 ESL 原書的具體套件；陳述 general boosting 原理，閱讀界線限於已記錄的部分。

<a name="actual-training-validation-and-final-testing"></a>

#### 4.1.8 Actual Training, Validation and Final Testing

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

主 Linear/F7 的六個 predictors 為 lag WP、Payroll Ratio、G/F Roster Proportions、G/F Salary Shares；另有 Intercept。以標準化資料作 OLS，未估傳統 iid p-values。最終 RMSE 0.134273、MAE 0.104905、 $`R^2=0.296813`$，Mean Prediction Error（predicted−actual）為 −0.005230。預先規則保留 raw predictions 不 clip；所有凍結 A 配置 Test 預測均沒有超出 [0,1]，不是事後 clipping 得到的結果。

RMSE 約為勝率 13.43 percentage points，不表示每隊都偏差此值；MAE 約 10.49 percentage points。Mean Error 接近零也不保證個別誤差小，因正負可抵銷。家族代表 RF/XGB 的 Test RMSE 高於 Linear，但不能推廣為所有非線性方法都較差。

<a name="saved-development-standardized-coefficients"></a>

#### 4.1.9 Saved Development-standardized Coefficients

| feature | standardized_coefficient |
|---|---|
| lag_winning_percentage | 0.072852 |
| lag_payroll_ratio | 0.018444 |
| lag_guard_roster_proportion | 0.009931 |
| lag_forward_roster_proportion | -0.015152 |
| lag_guard_salary_share | -0.024031 |
| lag_forward_salary_share | -0.008094 |

令  $`Z`$  含 Intercept 與標準化 Features，OLS 的梯度為  $`-2Z^T(y-Z\beta)`$，normal equations 為  $`Z^TZ\hat\beta=Z^Ty`$；full-column-rank 時  $`\hat\beta=(Z^TZ)^{-1}Z^Ty`$。實際數值解由套件穩定線性代數計算，不表示直接對矩陣作不穩定反矩陣。上表是在 Development90 重新擬合後的 slope；例如 lag WP 係數約 .07285 是增加一個該 fit-pool SD 的條件預測變化，不是增加一單位勝率的 raw-scale 效果。Intercept 與 Scaler 須從完整 pipeline 重建預測，不能只拿這張 slope 表代替模型。

### 4.2 Experiment B — Game-level Win/Loss Prediction

Target  $`Y_g=1`$  表示 Home-designated Team 贏球；每個模型輸出  $`\hat p_g`$  與  $`\hat y_g=1\lbrace \hat p_g\ge0.5\rbrace`$。Decision Boundary 決定機率達 threshold 的區域，Decision Score 則未必為 Posterior Probability。以下十一項方法（Historical Baseline 與同規格 Logistic 的證據不重複計算）均為實際執行，QDA 的 Training sample/rank/condition gates 通過。

<a name="b1-majority-class--priorb2-historical-performance-baselineweeks45esl24"></a>

#### 4.2.1 B1 Majority Class + Prior／B2 Historical Performance Baseline

 $`\hat p_0=\sum y_i/n`$，class 以 0.5 判定，不能用 hard class 0/1 當唯一 probability 輸出。Historical baseline 是固定 Logistic/F0,C=1，不是 raw previous-WP difference 直接等於 win probability；與同規格 Logistic candidate 不是獨立兩項證據。constant prior 假設無 feature effect；historical 模型仍受線性 log-odds 限制。

<a name="b3-logistic-regressionweek8esl4-44"></a>

#### 4.2.2 B3 Logistic Regression

$$
p_\beta(x)=\frac1{1+e^{-(\beta_0+z^T\beta)}},\quad
\hat\beta=\arg\min\left\lbrace \sum_i\ell_{log}(y_i,p_\beta(x_i))+\frac1{2C}\lVert \beta\rVert_2^2\right\rbrace .
$$

此為 scikit-learn1.7.2/lbfgs、等權重的等價 objective，亦可除以 n 寫 average loss 加  $`1/(2Cn)`$  penalty；intercept 不 penalize。代表 F7/C10,max_iter2000；historical 基準 C1。模型假設線性 log-odds，不要求 features marginally Gaussian。可解釋及有界機率，限制為 misspecification 與相關 features；estimated posterior 不是已知真值。

<a name="b4-ldab5-qdaweeks58esl4-43"></a>

#### 4.2.3 B4 LDA／B5 QDA

$$
P(Y=k\mid z)=\frac{\pi_k\phi(z;\mu_k,\Sigma_k)}{\sum_l\pi_l\phi(z;\mu_l,\Sigma_l)}.
$$

$$
\delta_k^{LDA}(z)=z^T\Sigma^{-1}\mu_k-\tfrac12\mu_k^T\Sigma^{-1}\mu_k+\log\pi_k,
$$

$$
\delta_k^{QDA}(z)=-\tfrac12\log\lvert \Sigma_k\rvert-\tfrac12(z-\mu_k)^T\Sigma_k^{-1}(z-\mu_k)+\log\pi_k.
$$

LDA 共用 covariance→linear boundary；QDA 各類 covariance→quadratic boundary。屬 Gaussian generative density estimation 後的 Bayes rule，不是直接以 Validation Log Loss fit 參數。

LDA/F7 solver=lsqr、shrinkage=auto，可能以 regularized covariance 改善穩定性；QDA 代表 F0/reg_param=.5，scaled 空間近似  $`\hat\Sigma_{k,\alpha}=(1-\alpha)\hat\Sigma_k+\alpha I`$。Gaussian／shared-covariance 是 working assumptions；LDA 可能欠擬合，QDA 參數多、covariance 不穩。

QDA 各類 n>d+5、full rank 及 condition≤1e8 的 fit-pool gates 皆通過，不用 Test covariance 決定可否執行。

<a name="b6-knn-classifierweek7esl13"></a>

#### 4.2.4 B6 KNN Classifier

 $`\hat p(x)=k^{-1}\sum_{i\in N_k(z(x))}\mathbf1(y_i=1)`$，class 用固定.5。代表 F7/k75、uniform weights；所有已凍結 B F sets k75。無 parametric density 假設，但依賴局部平滑及 distance definition，可能有 curse of dimensionality 與不校準的 local class fractions。不是新 fit 的 probability calibrator。

<a name="b7-cart-classifierweek8esl9"></a>

#### 4.2.5 B7 CART Classifier

leaf probability 為該 leaf 的 Training class fraction，split criterion 為 Gini  $`G(R)=1-\sum_k\hat p_{k,R}^2`$，選 split 減少 weighted child impurity；**不是直接最小化 Test/Validation Log Loss**。代表 F0/depth3/leaf50。優點 interaction 與規則可視化；缺點 variance 及 piecewise probabilities。評估仍按凍結 Log Loss 規則，未增加 pruning。

<a name="b8-linear-svmb9-rbf-svmweek9esl12"></a>

#### 4.2.6 B8 Linear SVM／B9 RBF SVM

以  $`u_i=2y_i-1\in\lbrace -1,1\rbrace`$：

$$
\min_{w,b,\xi}\frac12\lVert w\rVert^2+C\sum_i\xi_i,\quad
u_i(w^T\varphi(z_i)+b)\ge1-\xi_i,\quad\xi_i\ge0.
$$

Linear kernel  $`K(z,z')=z^Tz'`$；RBF  $`K(z,z')=e^{-\gamma\lVert z-z'\rVert^2}`$。gamma=scale 從 base-fit 資料估計  $`1/(d\mathrm{Var}(Z))`$。代表 Linear/F6 C1；RBF/F5 C.1,gamma=scale；SVC probability=False。Margin score 不是 posterior。

$$
\hat p(s)=\frac1{1+e^{as+b}},\quad
\min_{a,b}\sum_{i\in calibration}\ell_{log}(\tilde y_i,\hat p(s_i)).
$$

sigmoid calibration 使用 scikit-learn 的 Platt-style smoothed targets：positive  $`(n_1+1)/(n_1+2)`$、negative  $`1/(n_0+2)`$。這點由 local source 核對，沒有宣稱閱讀原 Platt 論文。Phase2 base2021–22、calibration2022–23、Validation2023–24；Phase3 base 前兩季、calibration2023–24、Test2024–25。

FrozenEstimator 確保校準不 refit base/imputer/scaler。非線性／margin 控制是優點；概率需校準、calibration 角色使用不同樣本數、RBF 解釋困難是限制。

<a name="b10-random-forest-classifierweek1213esl1516"></a>

#### 4.2.7 B10 Random Forest Classifier

 $`\hat p_{RF}(x)=B^{-1}\sum_b\hat p_b(x)`$  是 tree probability 平均，不一定等於 hard tree votes 的比例。代表 F2：200 trees,depth5,leaf30,max_features=sqrt；classification 此處確實有 random feature subsets。bootstrap 與 subsampling 降低 tree correlation，但平均不保證 probability calibration。較低 Training loss 不必然更低 Final Test。

<a name="b11-xgboost-classifierweek1213esl1016延伸"></a>

#### 4.2.8 B11 XGBoost Classifier

additive margin  $`F_B(x)=F_0+\sum_b\eta f_b(x)`$， $`p(x)=\sigma(F_B(x))`$，以 binary:logistic 之 Bernoulli log loss 及上述 tree regularization 訓練。代表 F2：100 trees,depth2,eta.03,lambda10,CPU hist；max_depth／C 等只沿用 Phase2，沒有額外搜尋。可捕捉非線性／interaction 但可能受小訊號、sample／shift 限制，不因套件名稱預設優於 LDA。

<a name="lda-versus-logistic-regression-estimation-details"></a>

#### 4.2.9 LDA versus Logistic Regression: Estimation Details

Logistic 對  $`P(Y\mid X)`$  直接建線性 log-odds，Bernoulli likelihood 為  $`\prod_i p_i^{y_i}(1-p_i)^{1-y_i}`$，負 log 後得到 Log Loss 加 penalty；以數值最佳化估計。LDA 先估  $`\pi_k`$、 $`\mu_k`$  與 shared covariance，再由 Bayes theorem 得 posterior。標準 pooled estimator 可寫  $`\sum_k\sum_{i:y_i=k}(z_i-\hat\mu_k)(z_i-\hat\mu_k)^T/(n-K)`$；本實作 `lsqr/shrinkage=auto` 使用套件的 class covariance weighting 與自動 shrinkage，而非假裝直接套此無收縮公式。

LDA 的 class conditional Gaussian 與 shared covariance 是 working assumptions；Logistic 不要求 marginal X Gaussian。當 LDA 假設近似成立時兩者皆有線性 log-odds，但有限樣本估計方式不同。QDA 每類估不同 covariance，boundary 可二次，參數與不穩定性更多；reg_param=.5 的家族代表較保守，但不因此保證勝過 LDA。

主 LDA/F7 使用 12 predictors、`solver='lsqr', shrinkage='auto'`，以 development data 估 priors/means/covariance。它不需要對 probability 再用 Validation 擬合額外校準器。SVM 的 sigmoid calibration 則有明確獨立時間 block，不能將 SVM margin 當機率或把 `probability=True` 的隨機內部 CV 冒充該流程。

<a name="actual-training-validation-and-final-testing-1"></a>

#### 4.2.10 Actual Training, Validation and Final Testing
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

<a name="saved-development-standardized-coefficients-1"></a>

#### 4.2.11 Saved Development-standardized Coefficients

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

LDA 表為標準化空間的線性 discriminant/log-odds 係數；對應 shared/shrunk covariance 與 Development priors，不是每個變數獨立的因果效果。需同時保留 intercept 及 preprocessing 才能重建機率。與 OLS 係數單位不同，不能直接比較大小。

### 4.3 Final Testing Results

完整全部凍結比較見 [Final Regression Results](results/prediction_phase3_20261207_v2/final_regression_results.csv)、[Final Classification Results](results/prediction_phase3_20261207_v2/final_classification_results.csv) 與 [Generalization Gap](results/prediction_phase3_20261207_v2/generalization_gap.csv)。Sections 4.1／4.2 列出 20 個預先凍結的家族代表，不代表所有 132 組的 Test 最佳。沒有按 Test 更新模型。

#### 4.3.1 Same-model F0–F7 Comparison

下表分別保留 OLS 與 LDA 的正式 Validation／Final Test 全部 F0–F7 分數。兩家族各 F Set 的 Hyperparameters 均相同；`absolute_improvement` 為 Baseline Loss−Extended Loss，正值表示改善。這與 Section 3.4 的負向 Loss Difference 定義互為相反數。

##### Experiment A — 2023–24 — Validation

| Feature Block | Training N | Evaluation N | Baseline RMSE | RMSE | MAE | R_squared | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|
| F0 | 60 | 30 | 0.130180 | 0.130180 | 0.110429 | 0.344606 | 0.000000 | 0.000000 |
| F1 | 60 | 30 | 0.130180 | 0.128684 | 0.106726 | 0.359584 | 0.001496 | 0.011493 |
| F2 | 60 | 30 | 0.130180 | 0.129021 | 0.110812 | 0.356230 | 0.001160 | 0.008907 |
| F3 | 60 | 30 | 0.130180 | 0.130464 | 0.110270 | 0.341743 | -0.000284 | -0.002182 |
| F4 | 60 | 30 | 0.130180 | 0.127396 | 0.106672 | 0.372345 | 0.002785 | 0.021391 |
| F5 | 60 | 30 | 0.130180 | 0.128282 | 0.106226 | 0.363577 | 0.001898 | 0.014579 |
| F6 | 60 | 30 | 0.130180 | 0.127605 | 0.108766 | 0.370282 | 0.002575 | 0.019784 |
| F7 | 60 | 30 | 0.130180 | 0.126179 | 0.105729 | 0.384274 | 0.004001 | 0.030735 |

##### Experiment A — 2024–25 — Final Test

| Feature Block | Training N | Evaluation N | Baseline RMSE | RMSE | MAE | R_squared | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|
| F0 | 90 | 30 | 0.131047 | 0.131047 | 0.102279 | 0.330200 | 0.000000 | 0.000000 |
| F1 | 90 | 30 | 0.131047 | 0.133070 | 0.101741 | 0.309362 | -0.002023 | -0.015436 |
| F2 | 90 | 30 | 0.131047 | 0.129017 | 0.101612 | 0.350794 | 0.002030 | 0.015494 |
| F3 | 90 | 30 | 0.131047 | 0.131747 | 0.103392 | 0.323023 | -0.000700 | -0.005343 |
| F4 | 90 | 30 | 0.131047 | 0.130010 | 0.100632 | 0.340762 | 0.001037 | 0.007916 |
| F5 | 90 | 30 | 0.131047 | 0.132973 | 0.102408 | 0.310363 | -0.001926 | -0.014700 |
| F6 | 90 | 30 | 0.131047 | 0.134483 | 0.106522 | 0.294613 | -0.003436 | -0.026221 |
| F7 | 90 | 30 | 0.131047 | 0.134273 | 0.104905 | 0.296813 | -0.003226 | -0.024620 |

##### Experiment B — 2023–24 — Validation

| Feature Block | Training N | Evaluation N | Baseline Log_Loss | Log_Loss | Accuracy | ROC_AUC | Brier_Score | Precision | Recall | F1_score | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F0 | 2460 | 1230 | 0.631621 | 0.631621 | 0.631707 | 0.702394 | 0.220579 | 0.627824 | 0.790419 | 0.699801 | 0.000000 | 0.000000 |
| F1 | 2460 | 1230 | 0.631621 | 0.630991 | 0.635772 | 0.700383 | 0.220370 | 0.631579 | 0.790419 | 0.702128 | 0.000630 | 0.000997 |
| F2 | 2460 | 1230 | 0.631621 | 0.631158 | 0.639837 | 0.701121 | 0.220391 | 0.634731 | 0.793413 | 0.705256 | 0.000462 | 0.000732 |
| F3 | 2460 | 1230 | 0.631621 | 0.632134 | 0.631707 | 0.701166 | 0.220803 | 0.628129 | 0.788922 | 0.699403 | -0.000513 | -0.000813 |
| F4 | 2460 | 1230 | 0.631621 | 0.630402 | 0.638211 | 0.701060 | 0.220105 | 0.635480 | 0.782934 | 0.701543 | 0.001219 | 0.001930 |
| F5 | 2460 | 1230 | 0.631621 | 0.631117 | 0.626829 | 0.700210 | 0.220436 | 0.626055 | 0.776946 | 0.693387 | 0.000503 | 0.000797 |
| F6 | 2460 | 1230 | 0.631621 | 0.630614 | 0.637398 | 0.702698 | 0.220131 | 0.634058 | 0.785928 | 0.701872 | 0.001006 | 0.001593 |
| F7 | 2460 | 1230 | 0.631621 | 0.629941 | 0.636585 | 0.702074 | 0.219891 | 0.634592 | 0.779940 | 0.699799 | 0.001679 | 0.002659 |

##### Experiment B — 2024–25 — Final Test

| Feature Block | Training N | Evaluation N | Baseline Log_Loss | Log_Loss | Accuracy | ROC_AUC | Brier_Score | Precision | Recall | F1_score | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F0 | 3690 | 1230 | 0.626310 | 0.626310 | 0.647154 | 0.700274 | 0.218483 | 0.649301 | 0.763827 | 0.701923 | 0.000000 | 0.000000 |
| F1 | 3690 | 1230 | 0.626310 | 0.627624 | 0.646341 | 0.698327 | 0.219049 | 0.648855 | 0.762332 | 0.701031 | -0.001313 | -0.002097 |
| F2 | 3690 | 1230 | 0.626310 | 0.625381 | 0.647967 | 0.701210 | 0.218087 | 0.651671 | 0.757848 | 0.700760 | 0.000929 | 0.001484 |
| F3 | 3690 | 1230 | 0.626310 | 0.627028 | 0.647967 | 0.699500 | 0.218753 | 0.650510 | 0.762332 | 0.701996 | -0.000717 | -0.001146 |
| F4 | 3690 | 1230 | 0.626310 | 0.626117 | 0.649593 | 0.699894 | 0.218398 | 0.651786 | 0.763827 | 0.703372 | 0.000193 | 0.000308 |
| F5 | 3690 | 1230 | 0.626310 | 0.627709 | 0.648780 | 0.698546 | 0.219030 | 0.650955 | 0.763827 | 0.702889 | -0.001398 | -0.002232 |
| F6 | 3690 | 1230 | 0.626310 | 0.628485 | 0.652033 | 0.697046 | 0.219365 | 0.656291 | 0.756353 | 0.702778 | -0.002174 | -0.003472 |
| F7 | 3690 | 1230 | 0.626310 | 0.628417 | 0.651220 | 0.697277 | 0.219332 | 0.653846 | 0.762332 | 0.703934 | -0.002107 | -0.003364 |

兩個主家族 F7 皆未優於 F0。Linear 的 Test RMSE 增加約 .003226；LDA 的 Test Log Loss 增加約 .002107。反之 Validation F7 分別改善約 .004001 與 .001679。Payroll-only F1、Salary-Share F3 在 Test 亦未改善；Roster-only F2 有約 .002030 RMSE / .000929 Log Loss 的觀測下降，但沒有改選 F2，也沒有顯著性聲明。

A 主模型雖優於 Mean/Persistence，仍輸給 Linear/F0；「贏過某個 Baseline」不能直接證明薪資有額外訊息。B 主模型也未優於固定 Historical Logistic Baseline。CART/F1 與 RF Classifier/F2 等家族代表 Test 排序較好僅描述，不事後改主模型。

#### 4.3.2 Frozen Family Representatives and Final Metrics

這些是事前凍結的家族代表，不是 Test Winner。Training、Validation 與 Development Apparent 分數已列在 Sections 4.1／4.2；這裡補列各代表的完整 Final Metrics。不同代表的 Feature Sets 不同，不能把所有差距視為純 Model Effect。

| Model | Feature Set | Test RMSE | Test MAE | Test R_squared |
|---|---|---|---|---|
| Mean Baseline | none | 0.160123 | 0.129268 | 0.000000 |
| Previous-season WP Baseline | none | 0.147388 | 0.111382 | 0.152746 |
| Linear Regression | F7 | 0.134273 | 0.104905 | 0.296813 |
| Ridge Regression | F7 | 0.134259 | 0.104897 | 0.296963 |
| Lasso Regression | F7 | 0.133739 | 0.104537 | 0.302401 |
| KNN Regression | F1 | 0.136992 | 0.105000 | 0.268049 |
| CART Regression | F1 | 0.130191 | 0.104393 | 0.338927 |
| Random Forest Regressor | F5 | 0.135431 | 0.105344 | 0.284640 |
| XGBoost Regressor | F1 | 0.137054 | 0.107384 | 0.267385 |

| Model | Feature Set | Test Log_Loss | Test Accuracy | Test ROC_AUC | Test Brier_Score | Test Precision | Test Recall | Test F1_score |
|---|---|---|---|---|---|---|---|---|
| Majority Class + Training Prior Baseline | none | 0.689575 | 0.543902 | 0.500000 | 0.248215 | 0.543902 | 1.000000 | 0.704581 |
| Logistic Regression | F7 | 0.628584 | 0.651220 | 0.697395 | 0.219388 | 0.654242 | 0.760837 | 0.703525 |
| KNN Classifier | F7 | 0.632295 | 0.642276 | 0.691372 | 0.220962 | 0.634548 | 0.807175 | 0.710526 |
| LDA | F7 | 0.628417 | 0.651220 | 0.697277 | 0.219332 | 0.653846 | 0.762332 | 0.703934 |
| QDA | F0 | 0.647476 | 0.642276 | 0.691975 | 0.222977 | 0.652870 | 0.730942 | 0.689704 |
| CART Classifier | F0 | 0.640955 | 0.643089 | 0.676900 | 0.224715 | 0.652116 | 0.736921 | 0.691930 |
| RBF SVM | F5 | 0.641030 | 0.633333 | 0.690670 | 0.224597 | 0.627635 | 0.801196 | 0.703874 |
| Random Forest Classifier | F2 | 0.625891 | 0.647967 | 0.702694 | 0.218172 | 0.643552 | 0.790732 | 0.709591 |
| XGBoost Classifier | F2 | 0.630021 | 0.640650 | 0.702115 | 0.219868 | 0.634002 | 0.802691 | 0.708443 |
| Linear SVM | F6 | 0.631280 | 0.647967 | 0.693435 | 0.220510 | 0.661202 | 0.723468 | 0.690935 |
| Historical Performance Baseline | F0 | 0.626717 | 0.650407 | 0.699814 | 0.218632 | 0.650314 | 0.772795 | 0.706284 |

#### 4.3.3 Confusion Matrix and Probability Interpretation

| Actual / Predicted | Away Win (0) | Home Win (1) |
|---|---:|---:|
| Away Win (0) | TN = 291 | FP = 270 |
| Home Win (1) | FN = 159 | TP = 510 |

以上為 **實際 LDA/F7 Final Test**，不是示意。 $`n=1230`$、positive=Home Win、threshold=.5，rows actual、columns predicted。

因此 Accuracy=(291+510)/1230=65.12%。固定 threshold 0.5 下，較高 Recall 與較低 Specificity 顯示兩類錯誤不對稱。Log Loss 與 Brier 衡量整體機率品質，AUC 衡量排序；不能以其中一項較佳就宣稱全面改善。

<a name="generalization-importance-and-sensitivity"></a>

#### 4.3.4 Generalization, Importance and Sensitivity

原 Training/Validation 來自 Phase 2 estimator；Development apparent/Test 來自重新擬合的 Phase 3 estimator。Test−Validation 同時混合 refit 與季節變動，不是同一估計器的純 Generalization Gap。Test−Development apparent 是有限單季診斷，不是已估計 EPE 分解。

Validation Block Permutation Importance 於選模凍結後計算；B 的年度 block 在 Team-season 一致置換，再重建 Home−Away，而非將同隊年度值逐場獨立洗牌。Final Test Importance 僅作 post-assessment exploratory interpretation，不回選 Features。相關 Features、composition 約束及 off-manifold 組合限制歸因；擾動 SD 不是泛化誤差 CI。標準化 Linear/LDA 係數亦不是 causal effect。

預定完整 Source Salary sensitivity 的 Development A87/B3448，保持相同 full Test A30/B1230。A RMSE .134641（主 .134273），B LDA Log Loss .627609（主 .628417）；不補未知薪資。Complete-source Test subset A29/B1148 須與主模型同 rows 比較，而非拿不同樣本分數直接相減。

Lag-only Logistic C10 Log Loss .655603，rolling 對照 .626752，是不同資訊時點，不能說是薪資獨立效果。排除五場已知中立場後 LDA Log Loss .628375，亦有樣本改變。完整情境見 [Sensitivity Results](results/prediction_phase3_20261207_v2/sensitivity_results.csv)。不同 Base/Cap/Cash、Salary Cap Ratio、完全無 Historical Performance 的新 ablation 沒有凍結設定，未執行，不能補寫成已做。

重要結果圖與逐圖完整閱讀方式列於 [Figure Interpretation](docs/publication/figure_interpretation.md)；保留原英文 titles、split 標記、PNG/PDF，不重畫更有利版本。

<a name="fig-04--regression-frozen-family-representatives"></a>

#### 4.3.5 Fig-04 — Regression: Frozen Family Representatives

![Regression: Frozen Family Representatives](results/prediction_phase3_20261207_v2/figures/A_final_model_comparison.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** Y 為已凍結家族代表模型／Feature Set，X 為 Final Test RMSE；橘色是原主模型。 bar 越短 loss 越低；排列沿原 Validation 而非重新 Test 選模，CART 較低不改主模型。

<a name="fig-05--classification-frozen-family-representatives"></a>

#### 4.3.6 Fig-05 — Classification: Frozen Family Representatives

![Classification: Frozen Family Representatives](results/prediction_phase3_20261207_v2/figures/B_final_model_comparison.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** Y 為已凍結家族代表，X 為 Final Test Log Loss；橘色為 LDA/F7。 不是 Accuracy；RF/F2 較低不改事前選定 LDA，也不能把跨家族差異稱 Feature Effect。

<a name="fig-06--actual-vs-predicted-winning-percentage-and-residuals"></a>

#### 4.3.7 Fig-06 — Actual vs Predicted Winning Percentage and Residuals

![Actual vs Predicted Winning Percentage and Residuals](results/prediction_phase3_20261207_v2/figures/A_actual_predicted_residual.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** 左 X actual WP、Y predicted WP；右 X predicted WP、Y residual=actual−predicted。 2024–25 的 30 隊與主 Linear/F7。左接近 identity 較好；右接近零較好；預測向中間集中，不能單憑圖證明誤差機制。

<a name="fig-07--final-test-roc-curves"></a>

#### 4.3.8 Fig-07 — Final Test ROC Curves

![Final Test ROC Curves](results/prediction_phase3_20261207_v2/figures/B_final_ROC.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** X 為 False Positive Rate，Y 為 True Positive Rate；legend 是各凍結家族 AUC。 2024–25 的 1,230 場；LDA/F7 AUC=.697277，ROC 量 ranking 不量 calibration；曲線密集宜全寬閱讀。

<a name="fig-08--final-test-confusion-matrices"></a>

#### 4.3.9 Fig-08 — Final Test Confusion Matrices

![Final Test Confusion Matrices](results/prediction_phase3_20261207_v2/figures/B_final_confusion_matrices.png)

**Dataset Split:** Final Test 2024–25; threshold 0.5. **Axes / Reading:** 橫軸 predicted、縱軸 actual Home Win；左主 LDA/F7、右固定 Historical Logistic。 threshold=.5，主矩陣[[291,270],[159,510]]；Recall 高不代表兩類同樣容易判對，不能拿本圖調 threshold。

<a name="fig-09--probability-calibration-five-fixed-bins"></a>

#### 4.3.10 Fig-09 — Probability Calibration: Five Fixed Bins

![Probability Calibration: Five Fixed Bins](results/prediction_phase3_20261207_v2/figures/B_final_calibration.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** X 為每 bin 平均預測機率、Y 為觀測 Home Win 率；虛線為 identity。 2024–25 五個固定 uniform bins；需同讀 bin counts，稀疏點或接近對角線不證明 perfect calibration。

<a name="fig-10--regression-same-family-f0-vs-f7"></a>

#### 4.3.11 Fig-10 — Regression: Same-family F0 vs F7

![Regression: Same-family F0 vs F7](results/prediction_phase3_20261207_v2/figures/A_F0_vs_F7.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** X 為同家族 F0 Test RMSE、Y 為 F7 Test RMSE；虛線 identity。 對角線下才 F7 較好；Linear/F7 較 F0 差。其他家族可能 Hyperparameters 不同；labels 密集時同讀 Chapter13 表格。

<a name="fig-11--classification-same-family-f0-vs-f7"></a>

#### 4.3.12 Fig-11 — Classification: Same-family F0 vs F7

![Classification: Same-family F0 vs F7](results/prediction_phase3_20261207_v2/figures/B_F0_vs_F7.png)

**Dataset Split:** Final Test 2024–25. **Axes / Reading:** X 為同家族 F0 Test Log Loss、Y 為 F7 Test Log Loss。 LDA/F7 高於 F0，不能把 Test 中較有利的 F set 改為原主模型。

<a name="fig-12--prespecified-missing-salary-sensitivity"></a>

#### 4.3.13 Fig-12 — Prespecified Missing Salary Sensitivity

![Prespecified Missing Salary Sensitivity](results/prediction_phase3_20261207_v2/figures/final_missing_salary_sensitivity.png)

**Dataset Split:** Final Test; unchanged evaluation rows. **Axes / Reading:** X 為主模型／預定 Logistic，Y 為 Final Test Loss；bar 區分全 Development 及完整 Source Salary Development。 同 full Test rows 比較；A 變化小幅較差、B 小幅較好，不等同完整金額不確定性或等效檢定。

<a name="integrated-extension-research-and-final-consolidation"></a>
<a name="research-scope-and-evidence-levels"></a>
<a name="complete-core-results"></a>
<a name="t60-injury-verification-and-calibration"></a>
<a name="external-experiment-reproduction"></a>
<a name="salary-concentration-and-real-cases"></a>

## Chapter 5. Exploratory Extensions and Salary Analysis

正式評估後，研究進一步區分總額、分配、投入時間與可用資訊。所有本章新增分析均為 **Post-test Exploratory Extension**：2024–25 已被檢視，不是新的獨立 Confirmatory Test。模型沿用固定 OLS／LDA、相同時間切分及共同樣本，不修改正式主模型。

### 5.1 Salary Concentration

對已知年度薪資集合  $`K`$，令  $`s_i>0`$、 $`S_K=\sum_{i\in K}s_i`$、 $`q_i=s_i/S_K`$， $`n=\lvert K\rvert`$。未知金額不參與小計，但保留缺失標記，並非視為 0。Top-k 描述少數高薪者占比，HHI 著重份額平方，Gini 則描述整體分配差異；它們均不是球員品質的直接量測。

$$
Top_k=\sum_{i=1}^{\min(k,n)}q_{[i]},\qquad k\in\lbrace 1,3,5\rbrace .
$$

$$
HHI=\sum_{i\in K}q_i^2.
$$

$$
HHI_N=\frac{HHI-1/n}{1-1/n},\qquad n=\lvert K\rvert>1.
$$

 $`q_{[i]}`$  依薪資降序；Normalized HHI 的等薪基準使用已知薪資人數，不是完整名單人數。因此缺失程度不同時，數值仍不一定可直接比較。

$$
Gini=\frac{2\sum_{i=1}^{n}i s_{(i)}}{n\sum_i s_i}-\frac{n+1}{n},\qquad s_{(1)}\le\cdots\le s_{(n)}.
$$

此為未校正有限樣本 Gini，最大值為  $`(n-1)/n`$，不是乘上  $`n/(n-1)`$  的版本。各年度 30 隊的 Pearson／Spearman 是描述性統計，不將 150 個 Team-season 當成完全獨立樣本推導顯著性。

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

2023–24 較高集中度的正相關沒有在 2024–25 重現。相關性、有限樣本模型預測與因果效果是三個問題；不能用同季 r 證明下一季增量，也不能把探索性下降稱顯著。

![Concentration Correlations](results/extension_completion_20261212_v2/figures/concentration_correlations.png)

![Gini and Winning Percentage](docs/research_consolidation_20261212_v1/figures/gini_vs_winning_percentage.png)

**Figure — Gini and Winning Percentage.** 依來源季呈現 Gini 與同季勝率；橫軸為已知薪資的 Gini、縱軸為勝率。分季方向不穩，不推論提高或降低集中度會造成勝場變化。

### 5.2 Position-specific Salary Concentration

令  $`w_{ip}\in\lbrace 0,1/2,1\rbrace`$  為既有 G/F/C Fractional Allocation， $`a_{ip}=s_iw_{ip}`$、 $`S_p=\sum_{i\in K}a_{ip}`$。Position Salary Share 是「全部已知薪資中，多少配置給該位置」；Position-specific HHI 是「該位置的薪資是否集中在少數球員」。

$$
PositionSalaryShare_p=\frac{S_p}{S_K},\qquad PlayerPositionShare_{ip}=\frac{a_{ip}}{S_p}.
$$

$$
HHI_p=\sum_{i\in K}\left(\frac{a_{ip}}{S_p}\right)^2.
$$

Mixed-position 球員按同一權重配置，不把整筆薪資重複加到每個位置。當位置分母無法定義時保留 NA，不任意補 0。三個位置內 HHI 並不合計為 1，因此不同於 G/F/C Salary Shares 的精確 Composition 約束；三者仍可能高度相關。

相同 OLS／LDA 的 Position-concentration Block 在 2024–25 有小幅 Loss 改善，但 2023–24 方向相反，故不宣稱穩定增量。完整數值在 Section 5.6。

![Position-specific Salary Concentration](docs/research_consolidation_20261212_v1/figures/position_specific_hhi.png)

**Figure — Position-specific Salary Concentration.** 分別呈現 Guard／Forward／Center 的位置內 HHI；這不是該位置的總薪資占比。缺失與位置分配口徑仍影響比較。

### 5.3 Superstar Salary and NBA Case Studies

以下案例均使用 2024–25 來源的同一薪資參考口徑；不混用名目合約、稅額或實際付款。Salary Coverage 是球員人數覆蓋率，不代表已知總金額占真實 Payroll 的比例。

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

2024–25 Curry reference55,761,216，known team subtotal176,714,384，guard allocation83,433,743；team share31.5544%、guard 內 66.8329%。2023–24 同 team actual minutes share12.2115%；2024–25 缺精確同季 Parquet 保留 NA，不能拿 lagged minutes 當當季觀測。其他球員若混合位置按 fractional allocation，不重複計整筆薪資。

相近 payroll 案例按同季 known subtotal 差 <=5%、再依HHI差排序，不按勝率挑樣本。2021–22 DAL/HOU皆完整salary coverage：136,757,605／131,267,550，HHI0.110178／0.206123，WP0.634146／0.243902。這不是控制其他混淆因素的causal matching。

2024–25 PHI/GSW/PHX集中度較高；CHI/DET/ORL/OKC較低，但CHI並非高勝率，GSW/PHX亦不同戰績，故不作「分散越好」斷言。五季各30隊的分季相關見 Section 5.1。

![Team Known-salary HHI](results/extension_completion_20261212_v2/figures/team_hhi_2025.png)

**Figure — Team Known-salary HHI.** 2024–25各隊已知薪資 HHI；較高代表該已知集合更集中，不直接表示球隊更強或更弱。球隊比較須連同 Salary Coverage 閱讀。

### 5.4 Minutes Played and Roster Continuity

Actual player-game minutes先限定Regular Season `002` game IDs、驗證(game, team, player)無重複與minutes非負，再依實際team stint加總  $`m_{ity}`$ 。

$$
MS_{ity}=\frac{m_{ity}}{\sum_j m_{jty}},\qquad PMS_{pty}=\frac{\sum_i w_{ipy}m_{ity}}{\sum_j m_{jty}}.
$$

分母含所有實際上場球員，不是final-roster子集。沒有該年final-roster位置映射的球員分鐘進Unknown Position，不排除分母。 $`PMS_G+PMS_F+PMS_C+PMS_U=1`$ ；模型僅放G/F，保留C/Unknown的組成限制，不能解釋為純粹的Center contrast。

Historical Retention以source year  $`y-1`$  的minutes是否仍在source year  $`y`$  的final roster衡量：

$$
R_{ty}=\frac{\sum_i m_{it,y-1}\mathbf{1}(i\in roster_{ty})}{\sum_i m_{it,y-1}}.
$$

目標季 $`y+1`$ 使用 $`R_{ty}`$ ，故不是目標賽季opening-roster實際continuity；缺少最早source的minutes，retention共同樣本從target 2022–23開始，不能與完整F0直接相比。

全部annual features用  $`X_{ty}\rightarrow Y_{t,y+1}`$ ；B取home−away差。Scaler/median imputer只fit當次training年份，OLS default、LDA solver=`lsqr`, shrinkage=`auto`、threshold0.5，無Hyperparameter Search。每個block單獨加入F0；position HHI三個各自不是合為1的composition，因此可以一起使用，但仍可能高度相關。Normalized HHI作有限敏感度，不從Test挑主模型。

Salary Share 與 Minutes Share 使用不同分母：前者限薪資已知的 Reference Cohort，後者含所有實際上場分鐘。若缺少球員位置映射，其分鐘仍留在分母並歸 Unknown Position。2024–25缺少精確同季分鐘來源，因此同季球員案例保留 NA，不拿前季分鐘冒充當季觀測。

Minutes Block 在兩年、兩項主要 Loss 有方向一致的改善；Retention 的兩年共同樣本比較均未改善。Retention 是保留舊球員分鐘的代理，不是 Pairwise Prior Shared Success，也不是目標季已確認的 Opening Roster Continuity。

![Salary Share versus Exact Minutes Share](results/extension_completion_20261212_v2/figures/salary_vs_minutes_share.png)

**Figure — Salary Share versus Exact Minutes Share.** 橫軸與縱軸比較同一球員／球隊年度已知薪資占比及實際分鐘占比，精確可用年份依既有來源。差距是描述性資源配置，不等於球員貢獻、效率或因果報酬。

### 5.5 Injury and Player Availability

傷病資料以 [SportsDataverse／hoopR](https://github.com/sportsdataverse/hoopR-nba-stats-data) 整理的官方報告為主，並以 [NBA Official Injury Reports](https://www.nba.com/players/injury-report) 作限定抽樣核對。Coverage Summary 與 Model Metrics 不是原始 Injury Dataset；來源與模型重現分開驗證。

Primary rule為 `report_timestamp_utc <= scheduled_tipoff_utc - 60min`；source naive Eastern先依America/New_York DST localize後轉UTC；同game+team挑最新已存report。Out、Doubtful、Questionable分別人數，B加入home−away差。Doubtful/Questionable不視確定Out；Out包含non-medical reason。Unknown、Not Yet Submitted、未列示不視Available。

T0外部重播則是嚴格report<tipoff、**每game全體同一最新timestamp**、Out與Doubtful合併；兩套cutoff、來源與樣本不可混比。這能重現外部數字，不表示T0完整team submission或T−60可取得性被證實。

高薪描述使用同季final-roster已知salary reference，非game-date完整roster。設已確認Out為 $`O`$ 、明確Available為 $`A`$ ，參考集合內：

$$
U_{lower}=\frac{\sum_{i\in K\cap O}s_i}{S_K},\qquad A_{lower}=\frac{\sum_{i\in K\cap A}s_i}{S_K},\qquad A_{upper}=1-U_{lower}.
$$

這些僅為reference-cohort上下界，無法推成完整真實Payroll的界。Highest-paid只有Out給True、明列Available給False，其餘NA；Top3確定Out點估計只在三人均Out/Available時給值。完整salary-weighted Availability點估計仍NA，不拿近似下界冒充可靠pregame feature。

#### 5.5.1 T−60 Validation, Coverage and Calibration

| evaluation_season_end | model | n_evaluation | ece_10_equal_width | log_loss | auc | accuracy | brier | precision | recall | f1 | specificity | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2024 | T60_F0_matched | 1198 | 0.043595 | 0.62947 | 0.704301 | 0.638564 | 0.21958 | 0.635583 | 0.792049 | 0.705242 | 0.454044 | 247 | 297 | 136 | 518 |
| 2024 | T60_F0_plus_separate_status_counts | 1198 | 0.032603 | 0.61834 | 0.717187 | 0.662771 | 0.214424 | 0.662338 | 0.779817 | 0.716292 | 0.522059 | 284 | 260 | 144 | 510 |
| 2025 | T60_F0_matched | 1218 | 0.022125 | 0.626648 | 0.699428 | 0.648604 | 0.218616 | 0.650064 | 0.767722 | 0.704011 | 0.506306 | 281 | 274 | 154 | 509 |
| 2025 | T60_F0_plus_separate_status_counts | 1218 | 0.024806 | 0.622088 | 0.705786 | 0.649425 | 0.216676 | 0.657754 | 0.742081 | 0.697378 | 0.538739 | 299 | 256 | 171 | 492 |

2023–24 Train2419/Eval1198、2024–25 Train3617/Eval1218；同LDA、同common rows、threshold0.5。兩季LogLoss/AUC/Brier改善；2024–25 Accuracy只增加1場，Recall/F1下降、ECE由0.022125升至0.024806，不能宣稱全面改善。少量極端機率bin樣本少，曲線需連同counts閱讀。

傷病source為SportsDataverse/hoopR整理的NBA官方報告；來源檔案與有效報告時間依原Manifest核對。原數值與來源版本分開記錄。報告依Eastern/DST轉UTC，game+team各自取<=T60的最新已存快照；Unknown／Not Yet Submitted／未列示不視Available。所有selected timestamps及兩季最新raw timestamp重查通過，22例官方header/player-status核對是限定抽樣，不代表所有ID或全隊submission完整。

![T60 Calibration](results/extension_completion_20261212_v2/figures/T60_calibration.png)

![T−60 Injury ROC Curves](results/extension_completion_20261212_v2/figures/T60_roc.png)

**Figure — T−60 Injury ROC Curves.** 僅比較各年有合格報告的共同樣本；橫軸為 FPR、縱軸為 TPR。排序改善不等於機率已校準。

![T−60 Injury Confusion Matrices](results/extension_completion_20261212_v2/figures/T60_confusion_matrices.png)

**Figure — T−60 Injury Confusion Matrices.** 固定 threshold 0.5，列為真值、欄為預測。2024–25只多判對一場，Recall／F1未改善，不能只按 Log Loss 推論所有分類表現進步。

Calibration 延伸分析固定使用10個 Equal-width Bins，與正式研究的5個 Bins 不同；沒有為使圖較好看而重選 Bin 或另擬合 Calibration Model。

$$
ECE=\sum_b\frac{n_b}{n}\left\lvert \bar p_b-\bar y_b\right\rvert.
$$

空 Bin 不畫點；ECE 受 Binning 與有限樣本影響，也不是純粹的獨立顯著性證據。2024–25 ECE 變差，即使 Log Loss／Brier 改善，仍須如實保留。

#### 5.5.2 External Experiment Reproduction

所謂40組是40個task×feature×evaluation-year結果列，含minutes、retention與injury，不是40種獨立財務模型。全部成功執行；40/40 primary Loss與樣本數吻合，39/40 all-reported metrics吻合。一個2023–24 B/F0_retention_matched AUC原0.702676498、raw-input重播0.7026751656828691（約1.33e−6），LogLoss及Accuracy吻合。近ties敏感性符合差異量級，但平台環境不完整，不能證明唯一根因；不改機率或降低驗收標準。

Minutes4/4與其Coverage可重現；Retention8/8 primary Loss、7/8 full-reported-metric rows。原injury4/4 full metrics重現：2023–24 Train2422/Eval1195，LL0.628970816→0.616945490；2024–25 Train3617/Eval1219，0.626827097→0.620504595。其T0為嚴格report<tipoff、global game timestamp及Out/Doubtful合併，與T60 per-team／separate counts來源、cohort、時間定義不同，不橫比Loss。

原始輸入的8份 Parquet 在鎖定的 Windows 環境可由 pyarrow 26.0.1 讀取，套件相依檢查通過。重現採 SHA-256 相符的資料與已審查函式；來源版本及極小 tied-score 差異仍是限制。第三方提供的原始六檔與原始傷病資料沒有明確再散布授權，公開研究只提供方法、彙整結果與來源，不提供該原始套件。

### 5.6 Extended Experimental Results

每個 Block 單獨加入 F0，使用固定 OLS／LDA、Training-only Preprocessing 與其共同樣本；沒有大範圍搜尋。Retention、T−60 的樣本與完整正式 F0 不同，下表列出各自實際 Baseline，不能跨 Cohort 排名。`absolute_improvement` 與 `relative_improvement` 均採 Section 3.4 的正向改善定義。

#### Experiment A — 2023–24 — Post-test Exploratory

| Feature Block | Training N | Evaluation N | Baseline RMSE | RMSE | MAE | R_squared | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|
| F0_plus_minutes | 60 | 30 | 0.130180 | 0.126668 | 0.109133 | 0.379500 | 0.003513 | 0.026984 |
| F0_plus_historical_retention | 30 | 30 | 0.131432 | 0.131567 | 0.111549 | 0.330571 | -0.000135 | -0.001024 |
| F0_plus_top1_salary_share | 60 | 30 | 0.130180 | 0.129371 | 0.109546 | 0.352728 | 0.000809 | 0.006216 |
| F0_plus_top3_salary_share | 60 | 30 | 0.130180 | 0.130522 | 0.110614 | 0.341161 | -0.000342 | -0.002625 |
| F0_plus_top5_salary_share | 60 | 30 | 0.130180 | 0.130528 | 0.110595 | 0.341097 | -0.000348 | -0.002674 |
| F0_plus_hhi | 60 | 30 | 0.130180 | 0.130153 | 0.110390 | 0.344886 | 0.000028 | 0.000214 |
| F0_plus_normalized_hhi | 60 | 30 | 0.130180 | 0.130118 | 0.110342 | 0.345238 | 0.000063 | 0.000482 |
| F0_plus_gini | 60 | 30 | 0.130180 | 0.130258 | 0.110473 | 0.343826 | -0.000077 | -0.000595 |
| F0_plus_position_salary_concentration | 60 | 30 | 0.130180 | 0.131312 | 0.111298 | 0.333162 | -0.001132 | -0.008693 |

#### Experiment A — 2024–25 — Post-test Exploratory

| Feature Block | Training N | Evaluation N | Baseline RMSE | RMSE | MAE | R_squared | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|
| F0_plus_minutes | 90 | 30 | 0.131047 | 0.126639 | 0.098602 | 0.374500 | 0.004408 | 0.033636 |
| F0_plus_historical_retention | 60 | 30 | 0.131281 | 0.131468 | 0.102228 | 0.325891 | -0.000187 | -0.001423 |
| F0_plus_top1_salary_share | 90 | 30 | 0.131047 | 0.131526 | 0.103275 | 0.325294 | -0.000479 | -0.003656 |
| F0_plus_top3_salary_share | 90 | 30 | 0.131047 | 0.132592 | 0.102638 | 0.314312 | -0.001545 | -0.011791 |
| F0_plus_top5_salary_share | 90 | 30 | 0.131047 | 0.131919 | 0.102437 | 0.321257 | -0.000872 | -0.006653 |
| F0_plus_hhi | 90 | 30 | 0.131047 | 0.130762 | 0.102279 | 0.333108 | 0.000285 | 0.002173 |
| F0_plus_normalized_hhi | 90 | 30 | 0.131047 | 0.130748 | 0.102347 | 0.333255 | 0.000299 | 0.002284 |
| F0_plus_gini | 90 | 30 | 0.131047 | 0.130740 | 0.102336 | 0.333336 | 0.000307 | 0.002344 |
| F0_plus_position_salary_concentration | 90 | 30 | 0.131047 | 0.130135 | 0.101941 | 0.339495 | 0.000913 | 0.006963 |

#### Experiment B — 2023–24 — Post-test Exploratory

| Feature Block | Training N | Evaluation N | Baseline Log_Loss | Log_Loss | Accuracy | ROC_AUC | Brier_Score | Precision | Recall | F1_score | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T60_F0_plus_separate_status_counts | 2419 | 1198 | 0.629470 | 0.618340 | 0.662771 | 0.717187 | 0.214424 | 0.662338 | 0.779817 | 0.716292 | 0.011131 | 0.017683 |
| F0_plus_minutes | 2460 | 1230 | 0.631621 | 0.629267 | 0.641463 | 0.703939 | 0.219545 | 0.636912 | 0.790419 | 0.705411 | 0.002354 | 0.003727 |
| F0_plus_historical_retention | 1230 | 1230 | 0.634640 | 0.634966 | 0.629268 | 0.702162 | 0.222311 | 0.616484 | 0.839820 | 0.711027 | -0.000326 | -0.000514 |
| F0_plus_top1_salary_share | 2460 | 1230 | 0.631621 | 0.631045 | 0.629268 | 0.702642 | 0.220334 | 0.625296 | 0.791916 | 0.698811 | 0.000576 | 0.000911 |
| F0_plus_top3_salary_share | 2460 | 1230 | 0.631621 | 0.631964 | 0.631707 | 0.701078 | 0.220726 | 0.628435 | 0.787425 | 0.699003 | -0.000344 | -0.000545 |
| F0_plus_top5_salary_share | 2460 | 1230 | 0.631621 | 0.631886 | 0.634146 | 0.701084 | 0.220714 | 0.629147 | 0.794910 | 0.702381 | -0.000265 | -0.000420 |
| F0_plus_hhi | 2460 | 1230 | 0.631621 | 0.631580 | 0.633333 | 0.702370 | 0.220561 | 0.628707 | 0.793413 | 0.701522 | 0.000041 | 0.000065 |
| F0_plus_normalized_hhi | 2460 | 1230 | 0.631621 | 0.631561 | 0.632520 | 0.702399 | 0.220552 | 0.628266 | 0.791916 | 0.700662 | 0.000059 | 0.000094 |
| F0_plus_gini | 2460 | 1230 | 0.631621 | 0.631698 | 0.631707 | 0.701896 | 0.220617 | 0.627824 | 0.790419 | 0.699801 | -0.000078 | -0.000123 |
| F0_plus_position_salary_concentration | 2460 | 1230 | 0.631621 | 0.632293 | 0.630894 | 0.701427 | 0.220885 | 0.626478 | 0.793413 | 0.700132 | -0.000673 | -0.001065 |

#### Experiment B — 2024–25 — Post-test Exploratory

| Feature Block | Training N | Evaluation N | Baseline Log_Loss | Log_Loss | Accuracy | ROC_AUC | Brier_Score | Precision | Recall | F1_score | absolute_improvement | relative_improvement |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T60_F0_plus_separate_status_counts | 3617 | 1218 | 0.626648 | 0.622088 | 0.649425 | 0.705786 | 0.216676 | 0.657754 | 0.742081 | 0.697378 | 0.004559 | 0.007276 |
| F0_plus_minutes | 3690 | 1230 | 0.626310 | 0.623876 | 0.643089 | 0.701980 | 0.217638 | 0.649351 | 0.747384 | 0.694927 | 0.002434 | 0.003887 |
| F0_plus_historical_retention | 2460 | 1230 | 0.627475 | 0.627641 | 0.650407 | 0.698450 | 0.219096 | 0.648817 | 0.778774 | 0.707880 | -0.000166 | -0.000265 |
| F0_plus_top1_salary_share | 3690 | 1230 | 0.626310 | 0.626939 | 0.645528 | 0.699081 | 0.218770 | 0.647655 | 0.763827 | 0.700960 | -0.000629 | -0.001004 |
| F0_plus_top3_salary_share | 3690 | 1230 | 0.626310 | 0.626993 | 0.646341 | 0.699177 | 0.218779 | 0.648855 | 0.762332 | 0.701031 | -0.000682 | -0.001090 |
| F0_plus_top5_salary_share | 3690 | 1230 | 0.626310 | 0.626762 | 0.648780 | 0.699755 | 0.218661 | 0.650572 | 0.765321 | 0.703297 | -0.000452 | -0.000721 |
| F0_plus_hhi | 3690 | 1230 | 0.626310 | 0.626200 | 0.647967 | 0.700469 | 0.218436 | 0.649367 | 0.766816 | 0.703221 | 0.000111 | 0.000177 |
| F0_plus_normalized_hhi | 3690 | 1230 | 0.626310 | 0.626222 | 0.647967 | 0.700371 | 0.218447 | 0.649367 | 0.766816 | 0.703221 | 0.000088 | 0.000141 |
| F0_plus_gini | 3690 | 1230 | 0.626310 | 0.626268 | 0.647967 | 0.700366 | 0.218468 | 0.649367 | 0.766816 | 0.703221 | 0.000042 | 0.000067 |
| F0_plus_position_salary_concentration | 3690 | 1230 | 0.626310 | 0.625802 | 0.648780 | 0.701013 | 0.218276 | 0.650572 | 0.765321 | 0.703297 | 0.000509 | 0.000812 |

![Single-block Incremental Loss](results/extension_completion_20261212_v2/figures/feature_block_improvements.png)

**Figure — Single-block Incremental Loss.** 橫軸為 Baseline Loss−Extended Loss，正值表示改善，與本節表格 absolute_improvement 相同；負值表示惡化。這不是 Section 3.4 的反向 Loss Difference，不改變原圖符號。

兩年方向一致的主要 Loss 改善出現在 Minutes 與 T−60，並非每個分類指標同步改善；例如2024–25 Minutes 的 Accuracy 由64.72%降至64.31%。Top-k 在2024–25未改善；HHI／Gini變動很小、Position HHI跨年不一致。全部結果可由 [348列完整彙整](docs/research_consolidation_20261212_v1/all_research_results.csv) 追溯，其中兩列為未擬合的狀態記錄，不把 NA 當成功模型。

### 5.7 Experiment C — Roster Composition Scenario Analysis

#### 5.7.1 Research Question and Fixed-budget Scenario Design

正式採用 v2。本分析不問「哪一配置已證實能多贏球」，而問：固定指定模型、Payroll Ratio、Position Salary Shares、Historical Performance 與其他 Features 後，改變名單位置比例，模型預測如何反應？A 輸出下一季 Winning Percentage；B 固定實際比賽的對手與其他資訊，重算 Home−Away Composition Differences，輸出 Home Win Probability。

七個 A/F7 與九個 B/F7 Phase3 模型全部重用，不用家族代表 F1／F5 冒充 F7。SVM 沿用原 chronological calibration；Minutes 原先無儲存 artifact，僅按既有 F0＋Minutes 規格以 Development90／3690 必要擬合兩個模型，v2 直接重用。沒有新 Hyperparameter Search、Test 擬合或根據情境結果重選模型。

令配置為 $`q=(RC_G,RC_F,RC_C)`$，固定其餘輸入 $`z`$，要求

$$
RC_G+RC_F+RC_C=1,\qquad RC_G,RC_F,RC_C\geq0.
$$

$$
\Delta\hat y(q;q_0,z)=\hat f(q,z)-\hat f(q_0,z),\qquad \Delta_{pp}=100\Delta\hat y.
$$

此處採 Scenario−Reference：正值為較高模型輸出，不是 Loss Improvement，也不是因果收益。15個位置槽的 A=6/6/3、B=8/4/3、C=4/8/3、D=6/4/5；另有6.5/5.5/3與5.5/6.5/3的 Fractional Allocation。這些不是實際球員交易名單。固定財務輸入不保證真有一組球員能同時滿足薪資、能力、合約與配置。

Reference A 是 Pacers Source2020–21／Target2021–22 的實際 Development row；Reference B 是2022-10-24 MIA–TOR的實際輸入。四隊案例使用 Source2022–23／Target2023–24，不混合球季。2% Simplex、15-slot整數與半slot網格合併去重後每Profile共1,756點，全部通過原Pipeline預測。

#### 5.7.2 Historical Support and Version Correction

共同Mask要求合法Simplex、觀測G/F/C範圍、Composition Convex Hull、Composition NN與完整Feature NN；B另查Home年度六維Joint Support。Diagnostic Standardization與模型Scaler分開，門檻為Development中不同支持向量之LOO NN距離P95，不依模型預測調整。Mask相同不代表簽約可行性已確認。

v1把同一年度配置的重複逐場列當不同支持位置，導致B的Composition LOO P95=0。v2以不同向量估Diagnostic Scaler與距離門檻，12位小數只吸收CSV浮點噪音。五類配對輸出（A/B Scenario、Grid、Roster ICE、Minutes ICE）的預測與差值最大差均為0；只訂正支持標記、支持域摘要與圖表。v1僅保留本機歷史，不作正式結果。

主Reference在1,756點中，A有192點通過所有Gate，B有174點。Regression A/B支持、C超Hull、D不符範圍與Hull；Classification只有A支持，B未通過Home年度Joint Support，C超Hull，D不符範圍與Hull。外插仍保存模型輸出，但不作建議。

#### 5.7.3 Cross-model Prediction Comparison

表中為百分比，`*`為Extrapolation；不能將B的單場Probability稱為下一季勝率。

**Experiment A — Next-season Winning Percentage**

| model | A | B | C | D |
|---|---|---|---|---|
| Linear Regression | 48.457579 | 53.605023 | 43.310135 * | 51.717111 * |
| Random Forest Regressor | 50.253522 | 50.552158 | 48.332141 * | 50.418354 * |
| XGBoost Regressor | 49.234182 | 49.234182 | 49.128932 * | 49.234182 * |

**Experiment B — Home Win Probability**

| model | A | B | C | D |
|---|---|---|---|---|
| LDA | 60.255992 | 63.940162 * | 56.451778 * | 62.903106 * |
| Logistic Regression | 60.070276 | 63.698239 * | 56.328321 * | 62.593106 * |
| Random Forest Classifier | 59.348670 | 59.913638 * | 56.854163 * | 59.666006 * |
| XGBoost Classifier | 57.567072 | 57.567072 * | 56.742078 * | 57.567072 * |

完整16個家族／F7設定的抽象情境值見 [Public Scenario Results](results/roster_scenario_analysis_20261214_v2/public_results/aggregate_scenario_results.csv)，不是逐場實際比賽Predictions。相同支持域內，A的OLS/RF Spearman=0.940470，OLS/XGB=0.758236；B的Logistic/LDA=0.999453，但LDA/XGB=0.412148。排名近似不代表幅度相同，Across-model Spread也不是Confidence Interval。

#### 5.7.4 Ternary Plot and Budget-level Analysis

Guard左下、Forward右下、Center頂點。每個格點顏色來自真實模型輸出，三模型使用共同尺度、方向與Profile支持Mask；灰色是不支持，不是低勝率。沒有對Tree Response插值或平滑。A的支持域內OLS/RF/XGB預測範圍分別約43.3359%–56.6168%、48.3321%–50.5522%、49.1289%–49.2342%。

![Experiment C Regression Ternary Comparison](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_regression_comparison.png)

**Figure — Frozen F7 Regression Response.** 固定Reference歷史表現、Payroll與Position Salary Shares，只改G/F/C；OLS變化較大，RF與XGB較平。星號情境不代表可靠實際配置。

Budget使用Development Payroll Ratio的P25/P50/P75=0.863291/1.021448/1.098683。固定其餘同一Reference，OLS的B−A皆+5.147444pp，RF約+0.451995/+0.298636/+0.298636pp，XGB均0。OLS是加法模型；XGB/F7 depth1是stump加法結構，不能假設所有Ensemble皆學到交互作用。共同191點中，RF跨預算的最大Scenario−Reference反應差為0.365596pp，跨History三層級為1.553046pp；這是條件模型差異，非因果互動。

![Experiment C Budget-level Ternary Comparison](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_budget_comparison.png)

**Figure — Payroll Levels and Roster Response.** Rows是三模型、Columns是Payroll分位數；固定歷史與位置薪資占比，只改預算及G/F/C。色階相同，但Joint Support可隨預算改變，不能把支持域大小變化當效果。

![Experiment C Classification Ternary Comparison](results/roster_scenario_analysis_20261214_v2/figure_label_review/figures/ternary_classification_comparison.png)

**Figure — Fixed-game Home Win Probability.** 對手與其他逐場資訊固定，只改Home Composition。Logistic/LDA的反應幅度大於RF/XGB；只有Scenario A通過全部支持Gate，不能按外插最高Probability選真實陣容。

#### 5.7.5 ICE and Sensitivity Analysis

三條守恆路徑為F→G、C→G、C→F，delta為−15至+15pp、步長1pp；只展示合法且有支持的點。A用90個Development Profiles，B依seed42每Home Team×Season抽一個完整輸入，共90個。Balanced Mean使用整段±5pp都支持的固定cohort，避免每點換樣本造成假反應。

OLS原尺度係數由Standardized係數除以原Scaler尺度取得：Guard=0.141593346748、Forward=−0.244464928747。

$$
\Delta\widehat{WP}=\beta_G^{raw}\Delta RC_G+\beta_F^{raw}\Delta RC_F.
$$

F→G固定C，斜率為 $`\beta_G^{raw}-\beta_F^{raw}`$。+5pp F→G/C→G/C→F，OLS分別+1.930291/+0.707967/−1.222325pp；解析式與Pipeline最大差9.0205621e−17。以下為平衡cohort實際平均，不是每支球隊均同方向：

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

![Experiment C Composition-preserving ICE](results/roster_scenario_analysis_20261214_v2/figures/roster_composition_ice.png)

**Figure — Individual and Balanced Conditional Response.** X為重新分配的Composition百分點、Y為相對各自Reference的預測變化pp；灰點是個別Profile、紅點是固定cohort平均。OLS具有固定斜率，RF/XGB有平台與跳躍；不是傳統破壞Composition的單變數PDP，也沒有估計ALE。

#### 5.7.6 Roster versus Minutes

Roster F7與既有F0＋Minutes是不同規格，Minutes不含Payroll或Position Salary Shares。保留原Unknown質量 $`U`$，Minutes三元座標條件化於non-Unknown，原始模型輸入回轉為

$$
PMS_p=(1-U)q_p,\qquad \sum_{p\in\lbrace G,F,C\rbrace}q_p=1,\qquad PMS_G+PMS_F+PMS_C+U=1.
$$

同Profile與支持交集的+5pp F→G：A Roster/Minutes為+1.930291/+1.753967pp（N65），B為+1.304382/+1.253459pp（N67）。C→F則A為−1.222325/+0.067618pp、B為−0.942978/+0.091832pp（各N65）。分母、模型與控制Features不同，不是純Feature Effect或性能排名。

![Experiment C Roster versus Minutes](results/roster_scenario_analysis_20261214_v2/figures/roster_vs_minutes_comparison.png)

**Figure — Matched-profile Sensitivity.** 相同替換方向下比較各自模型輸出反應，不把Minutes說成控制薪資。不同路徑的共同樣本數也不同。

#### 5.7.7 Interpretation, Public Results and Reproducibility

兩任務的主要模型在受支持cohort平均上大致呈F→G正、C→F負，但幅度差異大、個別Profile可能不同，XGB Regression的C→G為0。此不支持所有模型一致的真實最適陣容，也不證明Guard普遍比其他位置重要。四隊GSW/PHX/OKC/BOS使用同Source2022–23，不同起點使OLS相對Reference變化不同，並非各隊有不同OLS斜率。

本次共854情境列、214,232 Grid預測、133,920 Roster ICE及16,740 Minutes ICE；沒有新增Test評估或改選主模型。6項Protocol Tests及原模型Hash／Preprocessing核對通過。公開只發表抽象情境與彙總，不上傳逐筆Grid／ICE或原始資料；完整重播需要合法來源與本機相符模型。

完整方法見 [Experiment C Report](results/roster_scenario_analysis_20261214_v2/ROSTER_SCENARIO_ANALYSIS.md)，每張圖的實際解釋與PNG/PDF見 [Figure Index](results/roster_scenario_analysis_20261214_v2/FIGURE_INDEX.md)，可直接引用的研究成果見 [Research Handoff](EXPERIMENT_C_PRESENTATION_HANDOFF.md)。


### 5.8 Feature Transformation and Learning Curve Analysis

#### 5.8.1 Research Question and Controlled Design

本延伸問題是：保留原 F7 與 Historical Performance 後，有限的薪資／陣容非線性轉換是否改善預測，以及較高複雜度是否穩定泛化？這不是新增正式主模型，也不是用 Test 重新選模。資料、Target、年度切分與原 A/B 相同；Frozen Stage 保留原 F7 Hyperparameters，Tuned Stage 在同一模型家族的各 T 使用完全相同有限 Grid，依 Validation RMSE／Log Loss 選擇。SVM 保留時間順序校準，Imputation／Scaling 只 fit 當階段 Training／Development。完整方法與 320 組結果見 [獨立實驗報告](experiments/feature_transformation_20261225_v1/FEATURE_TRANSFORMATION_REPORT.md)、[RQ1–RQ10](experiments/feature_transformation_20261225_v1/RQ_ANSWERS.md) 及 [Protocol](experiments/feature_transformation_20261225_v1/configs/predeclared_protocol.json)。

| Transformation | Added terms over original F7 | A columns | B columns |
|---|---|---:|---:|
| T0 | None | 6 | 12 |
| T1 | Log payroll ratio | 7 | 13 |
| T2 | Five financial/composition squares | 11 | 17 |
| T3 | Eight selected financial/composition interactions | 14 | 20 |
| T4 | T2 and T3 terms | 19 | 25 |
| T5 | All second-order continuous-input monomials | 27 | 67 |

A 的 T1 新增 $`\log(PR)`$；B 的 T1 新增 $`\log(PR_H)-\log(PR_A)`$，不是對可能為負的 Difference 直接取 Log。B 的 T1–T4 先在各隊原始欄位做轉換再取 Home−Away；T5 則對模型原有 10 個連續輸入（包含差值）作二階展開，保留兩個 Binary Flags，不平方 Flags、不加入額外 Intercept。確切欄位見 [Feature Definitions](experiments/feature_transformation_20261225_v1/configs/feature_definitions.json)。轉換產生的 NA 保留到 fit-only Median Imputation，不將 Unknown Salary 改為 0。

#### 5.8.2 Matched Results and Selection Boundaries

下表均為各自 Stage／同模型 T0 對照；正向 Improvement 定義為 Baseline Loss − Extended Loss。原 CSV 若記錄 Extended − Baseline 的 Delta，改善方向相反，不可混用。來源：[Validation-selected comparison](experiments/feature_transformation_20261225_v1/results/validation_selected_model_comparison.csv)、[完整結果](experiments/feature_transformation_20261225_v1/results/all_selected_train_validation_test_results.csv)。

| Stage / Model | Validation-selected T | T0 Validation | Selected Validation | T0 Test | Selected Test | Positive Test Improvement |
|---|---|---:|---:|---:|---:|---:|
| Frozen / OLS, RMSE | T1 | 0.126179 | 0.125119 | 0.134273 | 0.133122 | 0.001152 |
| Frozen / Logistic, Log Loss | T1 | 0.630119 | 0.629465 | 0.628584 | 0.627791 | 0.000792 |
| Frozen / LDA, Log Loss | T1 | 0.629941 | 0.629910 | 0.628417 | 0.628042 | 0.000375 |
| Tuned / LDA, Log Loss | T2 | 0.629529 | 0.629233 | 0.627820 | 0.627179 | 0.000641 |

Tuned LDA 的 T0 也已重新依有限 Grid 選擇，不等同 Frozen LDA T0；不得跨 Stage 歸因於 Transformation。Frozen／Tuned OLS 都在 Validation 選 T1；雖 OLS/T4 的觀測 Test RMSE 為 0.120066，其 Validation RMSE 為 0.167000，不能根據較低 Test 改選。所有正式主模型及 Chapter 4 結果不變。

在 Validation 選非 T0 的家族中，Test 改善比例為 Frozen A 2/5、Tuned A 3/6、Frozen B 2/4、Tuned B 3/5；這不是獨立顯著性檢定。RF／XGBoost Regressor 在兩階段均選 T5，但 Test 都比各自 T0 差。對非線性薪資與陣容增量，不存在跨家族、年度與控制組的一致正向證據。H0–H7 的 [Historical Controls](experiments/feature_transformation_20261225_v1/results/historical_baseline_control.csv) 另檢查歷史平方；部分僅在 Test 改善而未獲 Validation 支持，不能宣稱穩定增量。

![Frozen regression transformation comparison](experiments/feature_transformation_20261225_v1/figures/frozen_A_original_transformed_and_complexity.png)

圖中同一模型的原 F7、Validation 所選轉換與完整二階展開分開比較；跨模型名次不直接代表 Feature Effect。

![Tuned classification transformation comparison](experiments/feature_transformation_20261225_v1/figures/tuned_B_original_transformed_and_complexity.png)

#### 5.8.3 Complexity, Regularization and Numerical Diagnostics

OLS/T0 Training／Validation／Test RMSE 為 0.099960／0.126179／0.134273，T5 為 0.078593／0.180174／0.145450。Training 改善、Validation 與 Test 惡化符合 Overfitting 警訊；不是所有 Polynomial 模型必然較差。Tuned Ridge/T5 的 $`\alpha=10`$ 將三者改為 0.098677／0.127401／0.131808，可部分緩和，但其 Validation 仍不如 T1。B 的所有九個家族在兩個 Stage 的 T5 Test Log Loss 均比各自 T0 差。矩陣滿秩不代表估計穩定；A T5 只有 60 筆 Training 與 27 個欄位。QDA/T5 通過數值 Gate，但泛化較差，不能稱為訓練失敗。

276 列有限調參候選保留所有結果；其中一個 Lasso/T5 候選未收斂並排除選擇，未擴增搜尋或修改迭代以追分。96 Frozen、96 Tuned 與 128 Controls 共 320 組選定／控制結果完成。T0 的 16 家族與原研究核心指標在 $`10^{-10}`$ 容許誤差內吻合；先前保存的逐筆預測已獨立重算 1,860 個 Test Metric Cells。本次公開整理不重訓或改變原 CSV。

#### 5.8.4 Chronological Learning Curves and Response Curves

A 僅以完整歷史年度累積 Training N=30、60 兩點；RF/T0 Validation RMSE 由 0.132405 變成 0.132853，並未改善。B 的 Training 前綴為 533／1,230／1,779／2,460，亦非單調。樣本量與時期／球隊組成同時改變，且 Validation 已用於模型選擇；因此不能識別小樣本是複雜模型較差的主要原因，也不能外推更多資料一定改善。來源：[Learning Diagnostics](experiments/feature_transformation_20261225_v1/results/learning_curves.csv)。

![Chronological learning curves](experiments/feature_transformation_20261225_v1/figures/chronological_learning_curves.png)

![Nonlinear prediction relationships](experiments/feature_transformation_20261225_v1/figures/nonlinear_prediction_relationships.png)

Response Curves 僅使用 Training-fit 模型與 Training Reference／Support；Roster 沿 Guard↔Forward 路徑保持 Center 與總和 1。此處與 Experiment C 同樣只是模型敏感度，不是因果效果或真實最佳陣容。全部 14 張圖見 [Figure Index](experiments/feature_transformation_20261225_v1/figures/figure_index.csv)。公開包僅包含合法自有程式、Aggregate Results、設定與 PNG；逐筆 Predictions、Grid、Models 與 Machine-specific Manifests 不公開。

<a name="literature-and-external-analytics"></a>
<a name="critical-literature-review-and-comparative-evaluation--documentation-amendment"></a>

## Chapter 6. Literature Review and Comparative Evaluation

本章比較 Construct、資料範圍、Prediction Horizon 與 Validation Protocol，而不是把不同論文的 Accuracy 排成公平榜單。**Author-stated** 只指實際讀到的作者自述；**Our appraisal** 是對本研究問題的適用性評論；**Unknown** 表示證據不足，不代表作者沒有做。

### 6.1 Related Literature

原七篇書目以 DOI／出版社及原文核對；新增重要研究保持既有閱讀界線。部分全文只讀選段，部分只取得 Abstract，不推測未取得的樣本、門檻、參數或 Split。完整 14 項逐篇記錄見 [Critical Literature Review](docs/critical_review_20261212_v1/CRITICAL_LITERATURE_REVIEW.md)。

#### Original Seven References

| Study | Research Objective | Dataset / Sample | Method / Horizon |
|---|---|---|---|
| [Katayama & Nuch (2011)](https://doi.org/10.1080/00036840802600335) | 比較薪資分散與 NBA 球隊單場表現，並改變球員納入集合。 | NBA game-level；精確賽季、有效比賽數及各模型 N 未由可讀片段確認，不以聯盟場數推算。 | 以不同 cohort 研究 salary dispersion／performance；完整控制變數及估計式未核實，不補寫特定 estimator。 Game-level 關係；片段不足以證明 salary snapshot 在賽前可得，不能直接稱可部署預測。 |
| [Mukherjee et al. (2019; online 2018)](https://www.kellogg.northwestern.edu/faculty/uzzi/htm/papers/Prior-Team-Skill-NHB-2018.pdf) | 評估隊友過去共同成功是否提供超出個人技能的競賽資訊。 | 跨 NBA、EPL、MLB、IPL、Dota2；Reporting Summary NBA 15,382 matches／1,800 players，屬資料庫總量而非單一 holdout N。NBA 過去 2002–03..2012–13 建構 2013–14 所需歷史。 | 關係／個人技能模型、勝負 Logit 與模型適配比較；不把 BIC 當成外部 Log Loss。 以過去成功預測後續競賽；actual participant-based 特徵與可部署的事前名單是不同問題。 |
| [Horvat et al. (2023)](https://www.mdpi.com/2073-8994/15/4/798) | 用歷史效率指標及時間窗預測單場結果。 | 2013–14..2017–18，共 6,567 場；賽事納入與本研究 Regular Season 不同，不假定完全同類。 | 自訂 efficiency-based 預測及多種比較方法；不是我們固定 OLS/LDA 加薪資 block。 Next game；另有當場效率解釋 outcome 的結果，兩者 horizon 不同。 |
| [Sarlis et al. (2021)](https://thenbsca.com/media/A-data-science-approach-analyzing-the-impact-of-injuries-on-basketball-player-and-team-performance.pdf) | 研究傷病類型、缺賽及球員／球隊表現的歷史關係。 | 2010..March 2020；11,225 missed-game records，其中 8,667 injury/pathology、2,558 other；不是 11,225 個獨立傷病或測試比賽。 | 描述性、Pearson／multivariate 關聯及加權指標；文獻回顧提到 ML 不代表全部演算法已作其正式預測實驗。 歷史傷病與表現分析；不作已驗證的 T−60 home-win probability forecast。 |
| [Hastie, Tibshirani & Friedman (2009)](https://link.springer.com/book/10.1007/978-0-387-84858-7) | 統一 Statistical Learning、Prediction、Model Assessment 的理論架構。 | 教科書，多種範例；NBA 單一 sample size 不適用。 | 線性／正則化、LDA/QDA、KNN、trees、SVM、bagging／RF／boosting。 一般 supervised learning；具體時序 horizon 必須由本研究定義。 |
| [Gneiting & Raftery (2007)](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) | 建立鼓勵誠實發布機率分布的 scoring-rule 理論。 | 理論與機率預報例子；不是 NBA dataset，NBA N 不適用。 | Strict propriety、logarithmic／quadratic scores 及分布預報評估。 適用各 probability forecast horizon；本研究另定 next-game cutoff。 |
| [Tashman (2000)](https://www.researchgate.net/publication/223319987_Out-of-sample_tests_of_forecasting_accuracy_An_analysis_and_review) | 比較 forecasting evaluation 的設計與適用條件。 | 方法分析／回顧與例子；沒有單一 NBA N。 | Fixed-origin、rolling-origin、視窗與多時段比較。 Time-series future forecasts；須明確哪個時間點發預測。 |

#### Additional Related Literature

| Study | Research Objective | Dataset / Sample | Method / Horizon |
|---|---|---|---|
| [Kim, Oh, Andrew & Zheng (2020)](https://researchportal.northumbria.ac.uk/en/publications/pay-dispersion-and-team-performance-in-the-national-basketball-as/) | 檢查不同 playing-time cohort 的薪資分散與球隊表現。 | 1995–96..2017–18 共 23 季、NBA 球隊薪資；各模型有效 N／缺失刪除數未由 Abstract 確認。 | Pay-dispersion／performance 分析；完整 estimator／controls 未核。 薪資與表現的研究；不能只憑 Abstract 認定具 next-season holdout。 |
| [Ouyang et al. (2024)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0307478) | 在比賽不同階段分析 outcome 與技術指標。 | 2020–21..2022–23，清理後 3,710 valid data points（Section4.1.1）；不直接認為皆 Regular Season。 | XGBoost、多模型比較、Bayesian/grid search、SHAP。 Halftime／third-quarter end 與 post-game；不是 T−60 pre-game。 |
| [Rios, Han, Baimagambetov & Polatidis (2025 preprint)](https://arxiv.org/abs/2512.08591) | 用長序列模型捕捉跨季球隊動態。 | 資料年代 2004–05..2024–25；9,840 games 為 Abstract 宣稱的序列長度（八季），不是已確認的全部資料量或 Test N。 | LSTM 與 Logistic／RF／MLP／CNN 比較。 Game outcome；具體 prediction cutoff 未由 Abstract 確認。 |
| [Simmons & Berri (2010 working paper)](https://www.lancaster.ac.uk/media/lancaster-university/content-assets/documents/lums/economics/working-papers/PayPerformance.pdf) | 區分薪資差異的可解釋及條件成分與表現關係。 | NBA1990–2008；精確各模型有效 N 本次未核。 | 薪資分解、team／individual performance 觀察分析與制度變動。 關係與機制分析，不是我們 lagged home-win forecast。 |
| [Pradhan & Leshchinskii (2025)](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2025.1625458/full) | 研究球隊財務門檻與表現關聯。 | 2011–12..2023–24，390 team-seasons；Spotrac／Basketball-Reference。 | Team／season random-effects mixed models 及敏感度安排。 Team-season financial／performance association，不是我們下一季 forecast loss。 |
| [Papadaki & Tsagris (2020 preprint)](https://arxiv.org/abs/2007.14694) | 由場上表現預測球員 salary share。 | 2017–2019 三期；有效 player N 未由 Abstract 確認。 | Feature selection 與 non-linear RF。 預測薪資，與本研究以薪資預測表現方向相反；精確資料可得 cutoff 未核。 |
| [Yeh, Rice & Dubin (2020 preprint)](https://arxiv.org/abs/2010.00781) | 評估 continuously updated home-win probabilities 的 calibration 與 relative skill。 | 模擬與 ESPN live forecasts；Abstract 未列實際 games N／季數。 | Calibration surface、relative-skill inference、Logistic comparator。 In-game continuous forecast，不是固定 T−60。 |

### 6.2 Strengths and Limitations of Previous Studies

薪資分散取決於納入哪些球員，健康分析取決於是否使用事前狀態，序列模型則取決於哪些歷史資訊真正可得。這些差異先於模型名稱；研究問題不同本身不是缺陷。下表保留每篇的優點及限制來源。

| Study | Strengths | Limitations and Evidence Boundary |
|---|---|---|
| Katayama & Nuch (2011) | 不同 cohort 的設計直接面對 roster salary 不等於當場投入資源的 measurement 問題。 | **Author-stated:** 未讀限制段，不能歸因給作者。**Our appraisal:** cohort 不同可能估不同 estimand；不能用其 association 證明 lagged incremental prediction。 |
| Mukherjee et al. (2019; online 2018) | Relational construct 與多類競賽資料，比單純 payroll／roster count 更接近球員間協作。 | **Author-stated:** Discussion 指宏觀互動無法刻畫傳球等細節，資料不足以量化微觀正向互動。**Our appraisal:** 觀察資料及 selection 仍不直接識別因果，顯著係數亦非我們的共同樣本預測改善。 |
| Horvat et al. (2023) | Basketball-specific efficiency 與明確歷史窗口，較只有年度薪資更貼近近期競技資訊。 | **Author-stated:** Section 6 指 OTW、稀少對戰歷史、指標係數及 reward points 尚可改善。**Our appraisal:** 多種 arrangements 的最高值可能樂觀；本次未完成其選窗 nesting 稽核，不斷言已有 leakage。 |
| Sarlis et al. (2021) | 長期傷病分類與球員／球隊兩層健康分析，比我們僅 status counts 更完整。 | **Author-stated:** Section 6.2 指傷病預測不確定，提出 ontology 及 biometric 等方向。**Our appraisal:** realized missed games 對 T−60 任務屬未來資訊；這是任務適用性，不是其歷史分析犯錯。 |
| Hastie, Tibshirani & Friedman (2009) | 共同的 risk 與模型比較語言，避免把套件名稱當研究方法。 | **Author-stated:** 本文不聲稱已核對全書所有限制論述。**Our appraisal:** 理論公式各有條件，不能把一般 iid 推論不加調整套用 team-dependent observations。 |
| Gneiting & Raftery (2007) | 可評估 probability quality，補足 Accuracy／AUC 不處理數值機率品質的限制。 | **Author-stated:** 未將未讀部分的限制歸給作者。**Our appraisal:** 使用 proper loss 不會自動給出 calibration、因果識別或 team-dependent inference。 |
| Tashman (2000) | 明確區分新資訊更新與參數重新估計，對 rolling pre-game history 特別重要。 | **Author-stated:** 本次已讀選段不足以列出作者所有自述限制。**Our appraisal:** 一次 season holdout 無法代表所有 future regimes；這是對本研究的適用性評論。 |
| Kim, Oh, Andrew & Zheng (2020) | 直接展示 cohort definition 對薪資分散解釋的重要性，且歷史長。 | **Author-stated:** 未讀限制段。**Our appraisal:** 需分開 allocation、minutes cohort 與 lagged prediction；不能說其問不同問題就是缺陷。 |
| Ouyang et al. (2024) | 分階段與可視化解釋比僅報單一 score 豐富。 | **Author-stated:** Section7 指目前僅 technical indicators，未含 tactics／injuries 等。**Our appraisal:** SHAP 是模型歸因非因果；改變輸入得到反事實預測，不能單獨證明改戰術必能贏。 |
| Rios, Han, Baimagambetov & Polatidis (2025 preprint) | 長歷史與 sequence modeling 的潛力超過短期摘要特徵。 | **Author-stated:** Abstract 指出領域有 concept drift／context 問題；不是本次已讀其自我限制段。**Our appraisal:** 長 context 不保證有效獨立 N 更大，需核實窗口與時序評估。 |
| Simmons & Berri (2010 working paper) | 把薪資差異背後的人才結構與剩餘差異分開，比純 concentration 更有經濟意涵。 | **Author-stated:** 未讀完整限制段。**Our appraisal:** 分解依賴薪資模型，residual 不自動等於不公平或外生處置。 |
| Pradhan & Leshchinskii (2025) | 財務制度與較多 team-seasons，模型處理重複 team／season 結構。 | **Author-stated:** 本次不從未完整讀取的限制段轉述。**Our appraisal:** random effects 不自動清除內生性；預算與 roster quality 同時選擇仍需識別。 |
| Papadaki & Tsagris (2020 preprint) | 關注相對薪資與非線性績效訊號，有 external-evaluation 意識。 | **Author-stated:** 未讀限制段。**Our appraisal:** 能由表現預測薪資不代表薪資會在 F0 以外預測未來勝負。 |
| Yeh, Rice & Dubin (2020 preprint) | 把 forecasting probability 與 statistical inference 明確結合。 | **Author-stated:** 未讀完整限制段。**Our appraisal:** live horizon 與 team dependence 不同，不能直接搬其 CI 或顯著性。 |

### 6.3 Comparison with Our Study

Katayama／Kim 的 Cohort 比較，比我們單一 Final-roster Known-salary 集合更深入；Simmons／Berri 的 Expected／Conditional Dispersion 也不是 Top-k／HHI 可直接替代。Mukherjee 的 Pairwise Shared Success 包含隊友共同成功品質，Historical Retention 只有保留分鐘，因此我們的負結果不構成對其理論的否證。

Horvat 的 Efficiency Windows 與我們固定模型／動態輸入不同；Ouyang 的比賽中技術統計有合法新增訊號，但不能移作 T−60 預測；Rios 的 9,840 場是 Abstract 所述 Sequence Length，不是已核實的 Test N。Sarlis 提供更完整的長期傷病分類，我們則補充報告時間與共同 Baseline 的機率 Loss 問題，兩者互補而非互證。

本研究的應用特色是：在同一可追溯資料中，使用 Dual Tasks、F0 Incremental Comparison、Temporal Freeze 與 Proper Probability Scores，保留負結果。這不是經系統性文獻查證的首創性；我們也沒有補足他人的全部協作、傷病、即時或長序列分析。完整比較見 [Research Comparison Matrix](docs/critical_review_20261212_v1/RESEARCH_COMPARISON_MATRIX.md)。

| Study | What Our Study Addresses | What Their Study Does Better |
|---|---|---|
| Katayama & Nuch (2011) | 以同 OLS/LDA 的 F0 加單一 block、共同樣本 loss 檢驗增量，保留負結果。不是重做或否定其研究。 | 直接區分參賽／常用／全名單，有助診斷被薪資彙總掩蓋的 cohort effect；我們沒有同等完整 cohort 比較。 |
| Mukherjee et al. (2019; online 2018) | 清楚分開預測損失、時間可得性與共同 F0；但沒有補足其 pairwise relational measurement。 | 更長歷史、多運動、個人技能與隊友關係；本研究不含 pairwise success，也無 player-quality-weighted availability。 |
| Horvat et al. (2023) | 用 freeze、共同 F0 和 proper probability loss 區分 financial feature effect；不宣稱這能取代其效率工程。 | 更細的效率特徵、窗口與不同歷史安排；本研究僅固定 5/10-game summaries，未系統評估 adaptation。 |
| Sarlis et al. (2021) | 共同樣本、固定 LDA/F0、事前 cutoff 的 incremental loss；延伸已看過 Test，仍為 exploratory。 | 傷病原因、長期類型與健康分析深度；本研究未建立醫學 taxonomy／severity／recovery model。 |
| Hastie, Tibshirani & Friedman (2009) | 將理論落實在兩個 NBA targets 與凍結 F0–F7；這是應用，不是理論創新。 | 理論範圍、推導與方法廣度遠超本研究；我們沒有完整估計 sampling variance 或泛化風險。 |
| Gneiting & Raftery (2007) | 有明確資料／cutoff 的實作案例；只是應用 scoring 理論。 | 處理完整 predictive distribution／interval scores 的廣度；本研究 A 只有 point forecasts。 |
| Tashman (2000) | 清楚記錄 fixed estimators、freeze／refit／Test 職責與動態 inputs。 | 對多 origins／視窗／競賽評估的系統性分析；本研究僅一個正式 Test season。 |
| Kim, Oh, Andrew & Zheng (2020) | 補充同模型共同 F0 的樣本外增量比較與 salary-known denominator 註記。 | 長期資料及 playing-time cohort 比較比我們完整；不能以本研究 Gini 小增量推翻其研究。 |
| Ouyang et al. (2024) | 明確 pre-game cutoff／annual lag、baseline 增量、proper probability loss。 | In-game resolution、technical signals 與 SHAP case interpretation；我們沒有即時序列或同場外部 head-to-head。 |
| Rios, Han, Baimagambetov & Polatidis (2025 preprint) | 明示 F0 incremental value、formal／post-test 分界與凍結的 probability protocol。不能說其未做，僅 Abstract 未證實。 | 資料年限、時序表示及 deep/traditional comparisons 比我們廣。 |
| Simmons & Berri (2010 working paper) | 增量預測而非機制估計、共同 F0 與兩個 targets。 | 較長資料及經濟構念分解；我們不解釋薪資決定機制。 |
| Pradhan & Leshchinskii (2025) | Explicit incremental prediction 對照而非稅額機制估計。 | Repeated-team modeling 與制度財務口徑；我們沒有完整 tax ledger 或 mixed-effect forecasting。 |
| Papadaki & Tsagris (2020 preprint) | 補充反向問題的時間外增量檢驗，而非以此評斷其研究優劣。 | Salary determination／player-level nonlinear modeling 不是本研究已完成的工作。 |
| Yeh, Rice & Dubin (2020 preprint) | Financial／position／availability block 的 pre-game 增量問題。 | Calibration surfaces 與統計比較方法比我們的描述性 bins 更完整。 |

Experiment C 補充的是固定估計器的條件敏感度，而不是更好的 Out-of-sample Score。Katayama／Kim 的 Cohort、Mukherjee 的 Shared Success 與 Sarlis 的 Availability 仍是不同構念，不能因本模型偏好某配置就宣稱驗證或否證其機制。[Goldstein et al., ICE](https://arxiv.org/abs/1309.6392) 的 Abstract 說明個別反應可揭露平均曲線遮蔽的異質性；[Apley & Zhu, ALE](https://arxiv.org/abs/1612.08468) 的 Abstract 提醒相依Features下PDP外插風險。這兩份補充只讀Abstract；本研究實作受Composition與Joint Support約束的Scenario／ICE，沒有宣稱已估計ALE、因果效應或該文獻全部方法。

### 6.4 External Model Benchmarks

所有外部數字是作者 reported results，除 nba_followup 本地重播以外均未在此資料重現。不以跨資料集 Accuracy 排序。

| Study / System | Dataset / Features | Prediction Horizon | Validation Protocol | Metrics / Finding | Comparability |
|---|---|---|---|---|---|
| Original frozen NBA study | Five seasons; lagged salary/roster and shifted performance | Next-season WP; sequential pre-game win | Train21–22/22–23, Val23–24, Test24–25; frozen before Test | Main Linear/F7 RMSE0.134273; LDA/F7 LL0.628417 | Formal original result, unchanged |
| Current single-block extension | Same annual/game cohorts; F0+one block | Lagged annual / pre-game | Fixed OLS/LDA, two fixed evaluation years, no search | 2025 minutes RMSE0.126639 / LL0.623876 | Post-test exploratory; not new confirmatory Test |
| Original external injury | NBA Data Parquet, global-latest T0, Out-or-Doubtful/Q counts | Strictly before tipoff, not fixed T60 | 2024 Train2422/Eval1195; 2025 Train3617/Eval1219 | LL0.616945490 /0.620504595;4/4 model rows reproduced | Only compare against own matched F0; partial listings not complete team availability |
| New T60 | hoopR-derived official rows, latest per team; separate Out/Doubtful/Q | ≤scheduled tipoff−60min | 2024 Train2419/Eval1198;2025 Train3617/Eval1218 | LL0.618340 /0.622088 | Cannot subtract from original external LL as if common sample |
| [Horvat et al.2023](https://www.mdpi.com/2073-8994/15/4/798) | 6567 games2013–14..2017–18; efficiency history/windows | Next game; rolling update | Season segmentation and optimal windows; evaluated games subsequently added to history | Author overallAccuracy65.9%±3.0% | Not same cohort, period, update mechanism or loss; no claim superior/inferior |
| [Ouyang et al.2024](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0307478) | Quarter/full-game technical statistics | In-game / post-game | Ten-fold tuned comparison | XGBoost best under their protocol | Contains information forbidden at our T60; not a fair pre-game benchmark |
| [Yeh et al.2020](https://arxiv.org/abs/2010.00781) | ESPN live probability, evolving score/relative strength | Continuously updated live game | Abstract describes simulation, calibration and relative-skill tests; full protocol not read | No significant skill improvement vs simple live Logit in abstract | Different horizon and dependency tests; not portable evidence of our significance |
| [Rios et al.2025](https://arxiv.org/abs/2512.08591) | 2004–05..2024–25; long sequences | Game outcomes; exact cutoff not verified from abstract | Full split/tuning not audited; Abstract only | ReportedAccuracy72.35%, AUC0.7613 | More data/different inputs; no direct head-to-head conclusion |
| [Papadaki & Tsagris](https://arxiv.org/abs/2007.14694) | Player performance/experience, RF | Salary share target | Abstract says external evaluation; exact split not inspected | Salary prediction, not game win | Opposite target direction |
| [ESPN BPI](https://www.espn.com/nba/bpi) | Official page currently inaccessible behind JS verification | Exact accessible methodological evidence not obtained this run | No common historical prediction file | NA | Do not fabricate benchmark or use unofficial mirror as official evidence |

詳細已讀範圍、薪資 dispersion 研究、NBA/ESPN 背景與完整來源見 [Literature Review](docs/research_consolidation_20261212_v1/ADDITIONAL_LITERATURE.md)。本地外部 40 組為 40/40 primary Loss、39/40 full-reported-metric rows 吻合；一個 Retention AUC 差異保留，不描述為全部數字完全一致。

ESPN BPI 未取得同場、同 Cutoff、可稽核的歷史預測，不編造 Accuracy 或宣稱已超越它。NBA Continuity Rankings 與 ESPN 編輯文章只作背景，不是本研究的共同樣本外部 Benchmark。

### 6.5 Model Strengths and Limitations

模型優缺點必須連同實際結果解讀。A 的 OLS/F7 優於兩個 Ensemble 代表，B 的 RF/F2 卻低於 LDA/F7 的 Test Log Loss，因此不能說簡單或複雜模型普遍最佳。完整假設、複雜度、解釋性、Hyperparameters、20 個代表及 16 組同家族 F0/F7 比較見 [Model Strengths and Limitations](docs/critical_review_20261212_v1/MODEL_STRENGTHS_AND_LIMITATIONS.md)。

| Model | Assumptions / Objective | Strengths | Limitations / Sample Requirements |
|---|---|---|---|
| Linear Regression |  $`\hat y=\beta_0+x^T\beta`$；最小 SSE。要把條件均值視線性需 working linearity；OLS 數值擬合不要求 X 常態。 | 少參數、係數／方向清楚，基準容易重現。 | 外插、異方差／相關誤差及 misspecification；不把傳統 iid p-values 套入此資料。 約 d+1 係數；相關 X 可不穩，A60 對 6 predictors 仍不等於可放心高自由度。 |
| Ridge |  $`SSE+\alpha\lVert \beta\rVert_2^2`$ （截距不罰）；在 scaled X 收縮。 | 共線時穩定、連續收縮。 | 有 bias；線性結構限制，alpha 取決於 scale 及 objective convention。 effective df 低於 OLS 但不等於所有 case variance 都已量出；適合 small n。 |
| Lasso |  $`SSE/(2n)+\alpha\lVert \beta\rVert_1`$；線性稀疏 working model。 | 壓縮與零係數、簡化模型。 | 相關 feature 可替代／選擇不穩；不把零係數稱該 feature 無效。 可降 effective complexity，但 A60 不足以保證 support recovery。 |
| Logistic Regression |  $`p=\sigma(\beta_0+x^T\beta)`$；penalized Bernoulli negative log-likelihood。不要求 X 常態。 | 有界 p、線性 log-odds、可直接評 proper loss。 | 非線性／交互作用遺漏、依賴觀測及係數解釋需小心。 約 d+1，正則化可穩；B 場數多但有效獨立資訊少於 2460。 |
| LDA |  $`X\mid Y=k\sim N(\mu_k,\Sigma)`$；共用 covariance，Bayes formula 估 posterior。 | 共用 covariance 減少參數，linear boundary，auto shrinkage 穩定。 | Gaussian/shared-covariance 可能不符、posterior 未必校準；未以實驗證明所有分布假設。 2d 均值加 shared d(d+1)/2 與 priors；shrinkage；相關／比例 X 需設計。 |
| QDA |  $`X\mid Y=k\sim N(\mu_k,\Sigma_k)`$；各 class covariance。 | Quadratic boundary，能容許 covariance 不同。 | 較多 covariance 參數，估計不穩／機率極端；不是該實驗執行失敗。 各類皆需足夠樣本及 rank；本研究 Training gates 通過，reg_param 仍必要。 |
| KNN | 標準化距離鄰近 k 筆；A 平均 y，B 平均 class indicator。局部平滑／distance relevance。 | 直覺、少 distribution assumptions。 | 維度災難、距離／scale 敏感，k 大可能欠擬合，p 可不校準。 保存全部 training，複雜度由 k 與維度控制；A60 下 k=20 已很平滑。 |
| CART | 遞迴 axis-aligned splits；A 降低 squared error，B 降低 Gini impurity。 | Interactions、不需線性，可視規則。 | 不穩、階梯式預測；Gini 不是直接最小化 Log Loss。 葉數／depth 與 leaf size 控制；稀少葉機率高變動。 |
| Linear SVM | 最小  $`\lVert w\rVert^2/2+C\sum\xi_i`$；margin score 不是 p；實作 SVC(linear)，非 LinearSVC。 | Margin regularization、linear boundary。 | 需要額外機率校準；校準季分布可能漂移。 support vectors／C 影響複雜度，base 與 calibration 時間 pool 分離。 |
| RBF SVM |  $`K(x,x^\prime)=e^{-\gamma\lVert x-x^\prime\rVert^2}`$；kernel margin，另校準。 | 平滑非線性 boundary。 | C/gamma/scale 敏感；小資料或錯誤校準可 generalize 差。 可隨 support vectors 增加，非單以 features 數等同自由度。 |
| Random Forest | Bootstrap trees average；B 平均樹的 class probability。分類 max_features=sqrt；本研究 Regression=1.0。 | 降低單樹 variance、學 interaction、不要求 Gaussian。 | 有限樣本／弱訊號可無增量；impurity importance 偏誤，相關特徵會分散 importance。 200 樹不是 200 個獨立樣本；depth／leaf 控制，仍需足夠獨立 teams/seasons。 |
| XGBoost |  $`f_M=\sum_m\eta h_m`$；regularized additive trees，以 gradient/Hessian 近似 objective。 | 正則化 boosting、interaction、CPUhist 可重現。 | 更多 HP 與誤設風險；shallow 有限 grid 僅代表此配置，不等同 boosting 所有潛力。 100trees、depth1/2、eta.03、lambda10 限制 complexity；A60 難估多 interaction。 |

<a name="chapter-14-discussion"></a>
<a name="research-limitations-and-reproducibility"></a>

## Chapter 7. Discussion and Research Limitations

### 7.1 Interpretation and Incremental Predictive Value

<a name="evidence-versus-explanatory-hypotheses"></a>

#### 7.1.1 Evidence versus Explanatory Hypotheses

直接證據是同模型 F7 的 Validation 改善在單季 Final Test 未延續；F1/F3 未見穩定新增價值，F2 有小幅觀測改善。可能原因包含弱增量訊號、Historical Performance 已吸收部分實力、年度薪資代理量測不完整、相關變數造成不穩、小樣本、Validation selection optimism、跨季分布改變。但本研究沒有識別實驗分辨各項機制，不能把其中一項寫成已證事實。

複雜模型可降低 Training Error，但 Training A60 相對模型自由度很小；即使 final refit A90，仍非大量獨立年度。RF/XGB 不能憑名稱保證優於 OLS。A 的主 Linear Test 優於兩個 Ensemble 家族代表，B 的 RF/F2 則優於 LDA/F7，因此也不能宣稱簡單模型普遍優越。Prediction Loss 比較是模型與資料條件共同結果。

<a name="uncertainty-and-practical-relevance"></a>

#### 7.1.2 Uncertainty and Practical Relevance

A Test 僅 30 隊，彼此對戰與聯盟勝敗約束使其不獨立；B 同隊反覆出賽且每場涉及兩隊，有 dyadic/time dependence。未將 1,230 場當 iid 計算漂亮 CI/p-values，也未建立可靠 Prediction Intervals。已保存的 paired loss、team/month influence 是描述，不是獨立群集檢定。

觀測差值應同時報量級。勝率 RMSE 差乘 82 只是在比賽數尺度的誤差換算，不是多贏球或薪資因果收益；Log Loss 差也不能直接轉成經濟收益。未預先定義部署成本效益門檻，故不能宣稱具部署實用性。無顯著證據不代表已證「無任何效果」，微小觀測改善也不是已證穩定。

Snapshot-vintage 未證、final roster 非每場 Available Payroll、Unknown Salary 與多份合約口徑限制，均不能藉單次 sensitivity 完全修復。研究最有價值的部分是區分理論目標、可用資料代理、有限模型、選擇與最終評估，並如實呈現負面或不穩定結果。

### 7.2 Model Effect, Feature Effect and Practical Relevance

同模型、相同 Hyperparameters、相同樣本的 F0/F7 比較較接近 Financial／Roster Block 的增量；若 Family、參數或 Cohort 也改變，差異同時含 Model、Tuning 或 Sample Effect。即使完全相同流程，觀測 Loss 改善仍不等於因果效果或統計顯著。

從薪資到球員品質、從名單到實際上場、從傷病列示到完整可用資源，都有 Measurement Gap。Minutes 與 T−60 的探索結果比較一致，只能說這些觀測代理在本資料的有限流程中有較穩定的方向，不能證明它們是唯一機制或已可部署。

Experiment C 將「Feature加入後Loss有無改善」與「固定模型改輸入的反應」分開。OLS在支持域內較敏感，RF/XGB較平，不表示OLS更接近真實干預效果；樹深、資料訊號與切分規則只解釋模型結構，不能用Scenario圖重新選正式模型。固定其他Features也沒有控制所有真實混淆因素，改名單人數與固定薪資占比可能無實際球員組合對應。

### 7.3 Contributions with Explicit Counterweights

| Research Characteristic | What Is Actually Supported | Counterweight / Remaining Limitation |
|---|---|---|
| Incremental Predictive Value | 同 OLS/LDA、共同 F0 的 block 比較，保留負面結果 | 非所有 family/F 都固定相同 hyperparameters；不能把差異全歸 features |
| Dual Prediction Tasks | Next-season WP 與 pre-game home win | A30 支測試隊、B 重複同隊觀測；不是兩套完全獨立證據 |
| Position-specific Concentration | 位置內 HHI 與總體／位置 salary share 分開 | 高相關、salary-known cohort；未證明相對文獻首創 |
| Temporal Evaluation | 一季 lag、shifted game histories、freeze→refit→Test | 只有一個正式 Test 季，historical publication vintage 未驗證 |
| Matched Baseline | 同樣本 loss delta，retention／injury 另用各自 baseline | 缺報告樣本選擇、cohort 異質仍存在；不能跨樣本排名 |
| Probability Evaluation | Log Loss、Brier、AUC、threshold 及分箱診斷 | ECE 依 bin、未作完整 dependent calibration inference |
| T−60 Information | 固定 cutoff、時間區與 status 語義、共同樣本 | 部分報告列示，不保證全 roster；未完整 game-date membership |
| Transparency | 原主模型不換、外部 40 個 primary loss 吻合但 39/40 全 metrics | 外部來源再散布／clean-clone replay 有限；全部 extension 均 post-test |
| Constrained Scenario Analysis | 凍結F7、同預算／歷史條件、共同支持Mask與ICE；揭露跨模型幅度差異 | 非因果或真實最適化；v1支持門檻技術訂正透明保留，無新confirmatory性能驗證 |

### 7.4 Data, Statistical and Model Limitations

1. **Small Sample Size／Single Formal Test Season:** A 每季 30 隊；正式 Test 只有 2024–25。更早 EDA 已查看部分該季 Outcomes，不能聲稱整個專案從未看過。
2. **Missing Salary／Salary Definition:** 78 筆 Unknown 不填 0。Reference Subtotal 不是完整 Base、Cap、Dead Cap、Cash 或 Luxury-tax Ledger；同源 CSV 不是獨立驗證。
3. **Historical Feature Availability:** Lag 只證明所屬期間較早，不證明當年已發布或沒有後來修訂。結論限 Retrospective Out-of-sample Prediction。
4. **Game-date Membership:** Final Roster 不等於逐場在隊、上場名單或負擔薪資。未建完整交易／合約期間資料庫。
5. **Team Dependence:** Team-season 及 Home/Away Dyads 重複觀測，不能把全部 Games 當 iid 套用一般 CI／p-values。
6. **Selection and Complexity:** 300 候選與單一 Validation 季可能產生選擇樂觀；Tree／Kernel 配置只是有限搜尋，不代表所有 Nonlinear Models 的上限。
7. **Post-test Exploratory Extension:** 後續 Blocks 沒有新的未見 Test，改善可能受事後比較影響。正式主模型不改。
8. **Incomplete Availability:** Partial Listings、Unknown／Not Yet Submitted 及未列示不等於健康；完整 Salary-weighted Availability 仍無可靠 Point Estimate。
9. **Missing Quality and Relational Signals:** 沒有 Player-quality-weighted Availability、Pairwise Shared Success 或完整微觀協作資訊。
10. **Lack of Same-game External Benchmark:** 未取得同場、同 Cutoff 的 BPI／ESPN 歷史預測，不作跨研究 Accuracy 排名。
11. **Practical Relevance:** 未事前定義部署成本效益門檻；Loss 微小下降不是薪資報酬、醫療效果或球隊決策收益。

12. **Scenario Support and Feasibility:** Composition Hull與NN門檻僅為Development資料支持診斷，不保證合約、能力、輪替或NBA簽約可行；Model Spread不是CI，Minutes規格未控制Payroll。

#### 7.4.1 Feature Transformation Interpretation

有限 Log Transformation 的小幅改善不是一般性非線性優勢。OLS／LDA 的原 F0 Test Loss 仍低於 Validation 所選轉換；完整二階展開會提高 Variance，Regularization 可以緩和但不是保證。這項證據補充 Chapter 6 的 Model Complexity／Validation Protocol 比較，不能以不同 Dataset 的文獻 Accuracy 排名本研究，也不宣稱首創性。時間順序 Learning Curves 同時改變資料時期與 N，尚不足以將 Ensemble 表現歸因於小樣本。

### 7.5 Future Work

合理的後續方向是事前規劃未見賽季與 Rolling Evaluation、保存 Publication Vintages、驗證 Game-date Membership，再視合法資料可得性研究 Quality-weighted Availability 與 Pairwise Shared Success。Dependence-aware Uncertainty、完整分布預測及同場外部機率比較也仍不足。這些是尚待解決的研究缺口，不是本研究已完成的分析，也不保證更多模型能逆轉目前負結果。

<a name="chapter-15-research-conclusions"></a>

## Chapter 8. Conclusions

| Research Question / Block | Evidence-based Conclusion | Relevant Section |
|---|---|---|
| RQ1 — Team Payroll | F1 相對同家族 F0 在正式 Test 未改善；不推論所有未來賽季都無用。 | 4.3 |
| RQ2 — Roster Composition | F2 在 OLS／LDA 有小幅觀測改善，尚不足以宣稱穩定或顯著。 | 4.3 |
| RQ3 — Position Salary Share | F3 未優於 F0；沒有穩定額外預測證據。 | 4.3 |
| RQ4 — All Features | OLS F7 RMSE0.134273 高於 F0 的 0.131047；LDA F7 Log Loss0.628417 高於 F0 的 0.626310。 | 4.3 |
| RQ5 — Model Generalization | A 的 OLS 優於兩個 Ensemble 代表，B 的 RF/F2 較 LDA/F7 低 Loss；沒有普遍最佳家族，不以 Test 重選。 | 4.1–4.3、6.5 |
| RQ6 — Dual Tasks | F7 相對 F0 在兩項正式 Test 皆較差；兩種 Targets 與 Loss 不直接比較量級。 | 4.3 |
| RQ7 — Practical Significance | 僅能報觀測幅度；未建立可靠顯著性或部署收益結論。 | 7.1–7.4 |
| RQ8 — Research Limits | 口徑／缺失、Vintage、Membership、相依性及單一正式 Test 季仍限制推廣。 | 7.4 |
| Salary Concentration | Top-k 在 2024–25 未改善；HHI／Gini 很小，Position HHI 跨年不一致。 | 5.1、5.2、5.6 |
| Minutes Played | 兩年 A／B 主要 Loss 方向一致改善；2024–25 B Accuracy 反向，不是全指標改善。 | 5.4、5.6 |
| Roster Continuity | Historical Retention 未改善其共同 F0；不等於否定 Pairwise Shared Success。 | 5.4、6.3 |
| Injury Information | T−60 共同樣本的 Log Loss／AUC／Brier 兩年改善；2024–25 Recall／F1／ECE 未同步改善。 | 5.5、5.6 |
| Literature Comparison | Cohort、Construct、Horizon 與 Protocol 不同，不以跨資料集 Accuracy 判勝負。 | 6 |
| RQ-C — Fixed-budget Roster Scenarios | 固定其他輸入後模型對配置有不同反應；OLS較RF/XGB敏感，部分平均方向一致但無共同真實最佳陣容。不是因果效果或新Test性能改善。 | 5.7 |

總結而言，薪資總量與位置薪資配置沒有顯示穩定的增量預測改善；可用資訊、實際投入時間與薪資分配不是同一構念。Minutes 與賽前傷病狀態的探索性發現值得在真正未見資料中再驗證，但不取代原先由 Validation 選定的 **Linear Regression/F7** 與 **LDA/F7**。Experiment C 進一步顯示相同薪資與歷史條件下的模型內部配置敏感度，但沒有識別真實陣容調整的效果。Ablation、Scenario與Causality回答不同問題。本研究保留負結果及方法限制，不把 Predictive Association 解釋為 Causality，也不宣稱已驗證真實賽前部署能力。

<a name="chapter-16-asml-course-and-eslii-integration"></a>
<a name="official-article-links-and-reading-boundaries"></a>

Feature Transformation 的最終答案是：部分簡單模型在有限轉換後有小幅觀測改善，但金融與陣容資訊仍未呈現穩定增量；完整 Polynomial 可能 Overfit，Regularization 僅部分緩和。Learning Curves 無法證明小樣本是主因。這些結果保留負面證據，不更換原 A/B 主模型、不追加獨立 Confirmatory Testing 的主張。

## Appendix A. ASML Course and ESLII Integration

課程對應使用已記錄的實際文章連結，不假設所有週次 URL 格式相同。Week 2 分 a／b，Week 10–11 及 12–13 為合併文章；以下對應的是文章正文與選讀教材，不是宣稱已讀全部影片、講義或全書。

<a name="course-mapping-overview"></a>

### A.1 Course Mapping Overview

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

### A.2 Official Course Articles and Reading Scope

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
| Week 7 | [Week 7. Project and Data](https://chtsao.gitlab.io/asml26/posts/w07/) | 問題－資料－EDA－模型迭代、KNN 與維度災難 | 2,7,13 | 先做可行性／不改追完美薪資資料庫 |
| Week 8 | [Week 8. Elementary Machines](https://chtsao.gitlab.io/asml26/posts/w08/) | Logistic、LDA／QDA、CART 與 pruning | 4; 9 §9.2 | Elementary machines、loss＋complexity；實驗比較 |
| Week 9 | [Week 9. Separating hyperplane and SVM](https://chtsao.gitlab.io/asml26/posts/w09/) | Separating hyperplane、SVM；明列 ESL 4.5／12.1–12.4 | 4 §4.5;12 | SVM margin／C／kernel；機率校準另參考官方文件 |
| Week 10–11 | [Week 10-11.  Scores to prob; ROC, AUC and pAUC](https://chtsao.gitlab.io/asml26/posts/w10/) | Scores→probability、posterior、ROC／AUC／threshold | 4,7 | 以 log loss 選模，ROC／confusion matrix 另作評估 |
| Week 12–13（該實驗對應 Week 12） | [Week 12-13. Ensemble Learning](https://chtsao.gitlab.io/asml26/posts/w12/) | Ensemble、base learners／combination、XGBoost 相關連結 | 10,15,16 | RF／boosting；課文提及 XGBoost 不等於已讀其連結全部內容 |

Only the recorded article bodies and selected ESLII sections were consulted; this does not claim reading every video, slide deck, book chapter or the full XGBoost paper. References are linked, not redistributed.

<a name="chapter-17-reproducibility"></a>

## Appendix B. Reproducibility

### B.1 Environment and Deterministic Settings

研究使用 Windows CPython 3.14.0 與專用 `.venv-nba`；核心版本為 pandas2.3.3、numpy2.3.5、scipy1.16.3、scikit-learn1.7.2、statsmodels0.14.6、matplotlib3.10.7、seaborn0.13.2、XGBoost3.4.1、pyarrow26.0.1。完整版本以 [requirements-nba.txt](../requirements-nba.txt) 為準。Random Seed42；CPU 單執行緒；RF／XGBoost 的 `n_jobs=1`，XGBoost 使用 CPU／hist。固定 Seed 不保證跨平台逐位元相同。

以下為 Repository 根目錄的環境建立範例，不會在閱讀或重編文件時自動執行：

```powershell
py -3.14 -m venv .venv-nba
.\.venv-nba\Scripts\python.exe -m pip install -r requirements-nba.txt
```

### B.2 Sources, Data and Experiment Versions

- [Dataset Manifest](docs/publication/dataset_manifest.json) 記錄資料來源、版本與 SHA-256；[Data Dictionary](docs/publication/data_dictionary.md) 界定欄位口徑。
- [Experiment Design](docs/publication/experiment_design.md)、[Feature Sets](docs/publication/feature_sets.json)、[Availability Audit](docs/publication/feature_availability_audit.csv) 與 [Split Summary](docs/publication/dataset_split_summary.csv) 保存正式設計。
- [完整結果與來源索引](docs/RESULTS_INDEX.md)、[348列彙整](docs/research_consolidation_20261212_v1/all_research_results.csv) 及 [53項圖表／EDA Inventory](docs/research_consolidation_20261212_v1/complete_figure_inventory.csv) 提供可追溯路徑。
- [原正式 Artifact Manifest](docs/publication/artifact_manifest.json)、[Consolidation Manifest](docs/research_consolidation_20261212_v1/consolidation_manifest.json) 及 [Critical-review Amendment](docs/critical_review_20261212_v1/review_manifest.json) 是各自版本快照；報告文字重編不改科學檔案，舊文件 Hash 不應被解讀為新報告 Hash。

### B.3 Reproduction Scripts and Verification Boundaries

正式流程的入口依序為 [prepare_prediction_stage1.py](prepare_prediction_stage1.py)、[run_prediction_phase2.py](run_prediction_phase2.py)、[run_prediction_phase3.py](run_prediction_phase3.py)；延伸資料與重現入口見 [Reproducibility Guide](docs/REPRODUCIBILITY.md) 及 [彙整文件](docs/research_consolidation_20261212_v1/CONSOLIDATED_RESEARCH.md)。各入口的完整重現須滿足下述來源版本與資料授權條件。

公開版本保留程式、候選分數、凍結設定、正式 Test Metrics 及允許公開的圖表／彙整；不再散布授權不明的原始／整合逐列資料、第三方外部套件、教材、逐筆 Predictions 或 Models。完整逐位元重現需要合法取得同版本來源，不能宣稱 Clean Clone 可一鍵完成。來源／模型快照需依原 manifest 核對，不能跳過 Integrity Guards 後仍稱原實驗。

舊版檢查程式可能固定驗證 18 章結構或當時的 Documentation Hash。重編後應在其對應的歷史版本驗證舊文件，科學輸出的 SHA-256 與分數則仍可獨立核對；不能為讓舊文字檢查通過而改寫原實驗 Manifest。原本 3592 個保存 Prediction Metrics 與 11397 筆數值來源索引，分別是獨立重算與來源／差值追溯，不是新 Test 樣本。

以下唯讀範例可從 Repository 根目錄核對公開 Artifact Manifest 中的檔案位元：

```powershell
.\.venv-nba\Scripts\python.exe -X utf8 -B -c "import hashlib,pathlib; p=pathlib.Path('nba_payroll_roster_project/docs/publication/artifact_manifest.json'); print(hashlib.sha256(p.read_bytes()).hexdigest())"
```

該指令只輸出指定 Manifest 本身的 SHA-256，需與預期快照比對；**不是整份資料包已驗證的聲明**。來源下載條款、預期產物與完整流程仍以 Reproducibility Guide 及各原始 Manifest 為準。

Experiment C的公開程式、設定與彙總結果見 [v2 Reproducibility](results/roster_scenario_analysis_20261214_v2/README.md)。原始逐筆Grid／ICE與模型未公開；Public Manifest保留本次公開範圍與來源Hash，原科學Manifest不被改寫。Scenario研究不重新評估Test，也不能由公開彙總重建每個圖上格點。

### B.4 Complete Frozen Validation Ledger

<details>
<summary> All 132 frozen model–feature configurations: Training and Validation </summary>

下表包含全部 132 組凍結 model×Feature Set。A Loss 為 RMSE、B 為 Log Loss，不跨 Target 比較數值大小。每組來自既有 `selected_models.json` 的原 Training/Validation，非 Final Refit 的 apparent scores。所有 300 候選（含未選中參數）另保存在前述 CSV。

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

</details>

<a name="chapter-18-references-and-ai-usage-disclosure"></a>

## References

下列書目保留實際來源與閱讀界線。出版社／作者原文連結不代表再散布授權；未確認的期刊版本或全文方法不補寫。課程文章逐項見 Appendix A。

1. Hajime Katayama;  Hudan Nuch (2011). *A game-level analysis of salary dispersion and team performance in the national basketball association*. Applied Economics, 43(10), 1193-1207. [DOI](https://doi.org/10.1080/00036840802600335). Publisher Abstract/indexed excerpt only; full-text access failed.

2. Satyam Mukherjee;  Yun Huang;  Julia Neidhardt;  Brian Uzzi;  Noshir Contractor (2019). *Prior shared success predicts victory in team competitions*. Nature Human Behaviour, 3(1), 74-81. [DOI](https://doi.org/10.1038/s41562-018-0460-y). Author-hosted full text available; abstract/method/results selections read.

3. Tomislav Horvat;  Josip Job;  Robert Logozar;  Časlav Livada (2023). *A Data-Driven Machine Learning Algorithm for Predicting the Outcomes of NBA Games*. Symmetry, 15(4), 798. [DOI](https://doi.org/10.3390/sym15040798). Open-access full text; abstract/method/results selections read.

4. Vangelis Sarlis;  Vasilis Chatziilias;  Christos Tjortjis;  Dimitris Mandalidis (2021). *A Data Science approach analysing the Impact of Injuries on Basketball Player and Team Performance*. Information Systems, 99, 101750. [DOI](https://doi.org/10.1016/j.is.2021.101750). Original article PDF available; abstract/data/analysis/conclusion selections read.

5. Trevor Hastie;  Robert Tibshirani;  Jerome Friedman (2009). *The Elements of Statistical Learning*. Springer Series in Statistics. [DOI](https://doi.org/10.1007/978-0-387-84858-7). Official publisher metadata plus previously recorded textbook selections.

6. Tilmann Gneiting;  Adrian E Raftery (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation*. Journal of the American Statistical Association, 102(477), 359-378. [DOI](https://doi.org/10.1198/016214506000001437). Author-hosted full text available; abstract/definitions/quadratic-score selections read.

7. Leonard J. Tashman (2000). *Out-of-sample tests of forecasting accuracy: an analysis and review*. International Journal of Forecasting, 16(4), 437-450. [DOI](<https://doi.org/10.1016/S0169-2070(00)00065-0>). Original article PDF on author ResearchGate profile available; abstract/sections2-4 selections read.

8. Kim, S., Oh, T., Andrew, D., & Zheng, J. (2020). *Pay dispersion and team performance in the National Basketball Association*. International Journal of Applied Sports Sciences,32(1),1–14. [DOI](https://doi.org/10.24985/ijass.2020.32.1.1)。本研究僅讀作者機構 Abstract／書目。
9. Ouyang, Y., et al. (2024). *Integration of machine learning XGBoost and SHAP models for NBA game outcome prediction and quantitative analysis methodology*. PLOS ONE,e0307478. [DOI](https://doi.org/10.1371/journal.pone.0307478)。已讀方法／結果／結論選段。
10. Rios, C., Han, L., Baimagambetov, A., & Polatidis, N. (2025). *Long-Sequence LSTM Modeling for NBA Game Outcome Prediction Using a Novel Multi-Season Dataset*. arXiv:2512.08591. [Source](https://arxiv.org/abs/2512.08591)。僅讀 Abstract／書目。
11. Simmons, R., & Berri, D. (2010). *Mixing the princes and the paupers: Pay and performance in the National Basketball Association*. Lancaster Working Paper2010/041. [Author Working Paper](https://www.lancaster.ac.uk/media/lancaster-university/content-assets/documents/lums/economics/working-papers/PayPerformance.pdf)。引用已讀 Working-paper 版本，不混用未核對的期刊版本。
12. Pradhan, S., & Leshchinskii, D. (2025). *Violating the salary cap: exploring performance gains in the National Basketball Association*. Frontiers in Sports and Active Living,7,1625458. [DOI](https://doi.org/10.3389/fspor.2025.1625458)。資料／方法／結果選段。
13. Papadaki, I., & Tsagris, M. (2020). *Estimating NBA players salary share according to their performance on court: A machine learning approach*. arXiv:2007.14694v3. [Source](https://arxiv.org/abs/2007.14694)。僅讀 Abstract／書目。
14. Yeh, C.-K., Rice, G., & Dubin, J. A. (2020). *Evaluating real-time probabilistic forecasts with application to National Basketball Association outcome prediction*. arXiv:2010.00781. [Source](https://arxiv.org/abs/2010.00781)。僅讀 Abstract／書目，未移植其檢定至本研究。
15. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)。既有閱讀限 Metadata／Abstract；不宣稱精讀完整論文。
16. ASML2026. [Official Course Website](https://chtsao.gitlab.io/asml26/about/), [Posts](https://chtsao.gitlab.io/asml26/posts/)。實際 Week1–12 文章及合併週次見 Appendix A。
17. llimllib. *NBA Data*. [Repository](https://github.com/llimllib/nba_data/), [Data Dictionary](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md)。Historical Roster、ID、Position、Game Logs 與 Schedule 來源。
18. edwinjeon. *NBA Salary Prediction: Annual Salary Dataset*. [Repository](https://github.com/edwinjeon/NBA-Salary-Prediction)。唯一年度薪資補充來源；其他候選及同源性見 Dataset Comparison。
19. SportsDataverse／hoopR. [NBA Stats Data](https://github.com/sportsdataverse/hoopR-nba-stats-data), [Injury Report Documentation](https://hoopr.sportsdataverse.org/reference/load_nba_stats_injury_report.html)。與 [NBA Official Injury Reports](https://www.nba.com/players/injury-report) 分別作結構化來源及官方抽查。
20. scikit-learn developers. [Probability Calibration](https://scikit-learn.org/stable/modules/calibration.html)。一般原理參考；實作以鎖定 1.7.2 版本及其原碼核對為準。
21. Schuhmann, J. (2025). [NBA Continuity Rankings](https://www.nba.com/news/2025-continuity-rankings)。描述性背景，不是效果驗證。
22. ESPN. [NBA Power Rankings, January1,2025](https://africa.espn.com/nba/story/_/id/43240590/nba-power-rankings-30-teams-new-year), [Basketball Power Index](https://www.espn.com/nba/bpi)。編輯背景／系統入口，未取得共同歷史預測，不列公平模型排名。

機器可讀書目與查證記錄見 [原七篇BibTeX](docs/research_consolidation_20261212_v1/verified_references.bib)、[完整書目](docs/publication/references.bib) 及 [逐篇Critical Review](docs/critical_review_20261212_v1/CRITICAL_LITERATURE_REVIEW.md)。課程所需的工具協助聲明保留於 [Project README](README.md#documentation-and-references)，不將工具列作學術主張或實驗結果的獨立證據。

### Scenario Interpretation Method References

- Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2013; preprint revised 2014). *Peeking Inside the Black Box: Visualizing Statistical Learning with Plots of Individual Conditional Expectation.* [Author preprint, arXiv:1309.6392](https://arxiv.org/abs/1309.6392). 本次閱讀範圍：Abstract；未宣稱已閱讀期刊全文。
- Apley, D. W., & Zhu, J. (2016; preprint revised 2019). *Visualizing the Effects of Predictor Variables in Black Box Supervised Learning Models.* [Author preprint, arXiv:1612.08468](https://arxiv.org/abs/1612.08468). 本次閱讀範圍：Abstract；未實作ALE。
