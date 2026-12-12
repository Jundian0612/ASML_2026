# Consolidated Research — Formal Study and Post-test Extension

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

所有完整家族結果在[Regression CSV](complete_regression_results.csv)及[Classification CSV](complete_classification_results.csv)，共348列（含兩個未fit標記），每列保留公式／模型／樣本／基準各指標／改善量／階段／限制與實際來源路徑。不同scope不可跨表排名。下列只節錄同OLS/LDA的正式F0–F7與核心延伸，不排出事後Test winner。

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
- Lagged G/F實際Position Minutes Share在2023–24及2024–25，A/B方向均改善；2024–25 RMSE0.131047→0.126639（約3.36%），LogLoss0.626310→0.623876（約0.39%）。這是已看Test後的探索結果，沒有獨立顯著性證據。B Minutes在2024–25 Accuracy64.3089%低於同樣本F0的64.7154%，改善不代表每項指標都變好。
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

![T60 Calibration](../../results/extension_completion_20261212_v2/figures/T60_calibration.png)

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

![Concentration Correlations](../../results/extension_completion_20261212_v2/figures/concentration_correlations.png)

## Literature and External Analytics

七個指定DOI皆有對應書目；[完整查證](SEVEN_REFERENCES_VERIFICATION.md)列作者／標題／年／Dataset／Method／Findings／讀取範圍與修正。Katayama全文未取得，具體季數與完整結果保持未確認；不能以二手summary補成已讀結論。Mukherjee卷期年2019與線上2018-12-03並存，不是把2019直接改成錯誤。Sarlis完整作者含Vasilis Chatziilias；Gneiting/Raftery採2007卷期而非較晚網頁上架時間。

Mukherjee的pairwise prior shared success與本研究retained minutes不同；Sarlis的injury-performance分析不證明本研究T60 predictive improvement；Gneiting/Raftery支撐proper probability scores，不保證有限sample的改善顯著；Tashman區分更新inputs與重新估計parameters，本研究B在季內只更新歷史而保持模型固定。

新增文獻維持限定範圍：Simmons/Berri expected vs conditional dispersion、Kim等不同minutes cohort、Pradhan/Leshchinskii luxury-tax mixed models、Papadaki/Tsagris salary-share RF、Yeh/Rice/Dubin live probability evaluation、Rios等長序列LSTM。只讀Abstract的研究不補想像的資料切分。Ouyang等quarter/full-game features是in-game/post-game，不與T60直接按Accuracy排名。NBA Continuity Rankings是描述性背景；ESPN文章不是共同樣本benchmark，BPI官方頁受驗證限制，沒有歷史共同預測可比。既有additional sources和差異見[外部比較](EXTERNAL_BENCHMARKS.md)。

## Research Limitations and Reproducibility

僅五個source seasons、一個原Final Test季，A僅30隊，B具dyadic/time dependence，沒有可移植的iid CI/p-value。多個探索blocks存在事後比較optimism，未據此改正式main或繼續搜參。缺薪資會改known denominator、final roster非逐場在隊、Unknown status非健康，published salary reference不保證nominal/base/cap/cash。完整salary-weighted availability沒有可靠point features，2024–25同季exact minutes沒有來源，reference bounds不可當完整Payroll界限。此限制不以新增大規模收集修補。

Windows既有.venv-nba、CPU1、seed42，套件精確版本在根目錄requirements；原科學manifest不改。此次630個extension metric cells直接用保存predictions重算，含新整理R-squared，不fit不predict；433份文件／程式／CSV／JSON／圖檔完整讀取或metadata/hash inventory，圖像解讀另以代表圖目視。新的完整結果表348列，原凍結scores／inputs／six external originals均保留。Public scope只含自有文件／程式與aggregate summaries，不散布外部六檔、逐筆預測、個別資料集、cache或教材。

完整數值與公式欄位見[Table Dictionary](TABLE_DICTIONARY.md)，圖表逐項見[Figure and EDA Index](FIGURE_AND_EDA_INDEX.md)，來源原路徑保留於CSV供本機追溯；來源未授權者不保證乾淨clone可完整重播。AI協助程式、整理、核對與選段查證，不替代實際數值或人類判讀；不公開聊天紀錄或內部指令。本輪不製作任何投影片／講稿，不Commit或Push。
