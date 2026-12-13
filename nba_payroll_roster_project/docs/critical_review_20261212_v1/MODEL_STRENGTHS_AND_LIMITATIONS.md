# Model Strengths and Limitations

## Evidence and Comparison Scope

本文件從已保存 CSV／JSON 讀取，不執行 fit、predict、tuning 或重算原始指標。Sources：[凍結模型彙整](../research_consolidation_20261212_v1/frozen_model_family_comparison.csv)、[完整Regression](../research_consolidation_20261212_v1/complete_regression_results.csv)、[完整Classification](../research_consolidation_20261212_v1/complete_classification_results.csv)、[有限Grid](../publication/hyperparameter_grid.md)。模型數學另見 [完整研究報告](../../RESEARCH_REPORT.md)。

A Train60／Validation30／Test30、Final Refit90；B2460／1230／1230、Refit3690。下表 Validation 是 Phase2 Training-fit 的分數；Test 是凍結後 Development-refit 的分數，**不是同一套 fitted parameters**。SVM另採development內部時間校準；其base fit pool較小，不能把SVM差距全歸演算法。Threshold固定0.5；seed42；CPU1。

Family representatives的F sets不同，這些是凍結配置比較，不是受控的純 Model Effect。下面另列相同F0/F7，仍須注意個別 family HP是否不同。主模型保持 OLS/F7、LDA/F7，不因 Test 排序改選。

## Mathematical Assumptions and Practical Tradeoffs

| Model | Assumptions / Objective | Strengths | Weaknesses | Interpretability | Complexity / Sample Requirements | Nonlinearity | Frozen Search Range |
|---|---|---|---|---|---|---|---|
| Linear Regression | $\hat y=\beta_0+x^T\beta$；最小 SSE。要把條件均值視線性需working linearity；OLS數值擬合不要求X常態。 | 少參數、係數／方向清楚，基準容易重現。 | 外插、異方差／相關誤差及misspecification；不把傳統iid p-values套入此資料。 | 高；條件標準化係數不是因果。 | 約d+1係數；相關X可不穩，A60對6 predictors仍不等於可放心高自由度。 | 無自動interaction／非線性，需事前basis。 | 無搜尋HP；fit_intercept；primary不clip。 |
| Ridge | $SSE+\alpha\lVert \beta\rVert_2^2$（截距不罰）；在scaled X收縮。 | 共線時穩定、連續收縮。 | 有bias；線性結構限制，alpha取決於scale及objective convention。 | 高，但係數依penalty改變。 | effective df低於OLS但不等於所有case variance都已量出；適合small n。 | 仍線性。 | alpha=.1/1/10。 |
| Lasso | $SSE/(2n)+\alpha\lVert \beta\rVert_1$；線性稀疏working model。 | 壓縮與零係數、簡化模型。 | 相關feature可替代／選擇不穩；不把零係數稱該feature無效。 | 高；選擇不是機制證明。 | 可降effective complexity，但A60不足以保證support recovery。 | 無自動非線性。 | alpha=.001/.01/.1，max_iter10000。 |
| Logistic Regression | $p=\sigma(\beta_0+x^T\beta)$；penalized Bernoulli negative log-likelihood。不要求X常態。 | 有界p、線性log-odds、可直接評proper loss。 | 非線性／交互作用遺漏、依賴觀測及係數解釋需小心。 | 高；odds ratio條件於其餘X，不是因果。 | 約d+1，正則化可穩；B場數多但有效獨立資訊少於2460。 | 線性log-odds；p對X為非線性但decision boundary線性。 | C=.1/1/10；max_iter2000；baseline C1。 |
| LDA | $X\mid Y=k\sim N(\mu_k,\Sigma)$；共用covariance，Bayes formula估posterior。 | 共用covariance減少參數，linear boundary，auto shrinkage穩定。 | Gaussian/shared-covariance可能不符、posterior未必校準；未以實驗證明所有分布假設。 | 中高；discriminant係數不是causal effect。 | 2d均值加shared d(d+1)/2與priors；shrinkage；相關／比例X需設計。 | 線性boundary，非線性p。 | solver=lsqr，shrinkage=auto。 |
| QDA | $X\mid Y=k\sim N(\mu_k,\Sigma_k)$；各class covariance。 | Quadratic boundary，能容許covariance不同。 | 較多covariance參數，估計不穩／機率極端；不是本輪執行失敗。 | 中；二次項比LDA難。 | 各類皆需足夠樣本及rank；本研究Training gates通過，reg_param仍必要。 | 二次boundary；非任意非線性。 | reg_param=.1/.5；代表F0=.5。 |
| KNN | 標準化距離鄰近k筆；A平均y，B平均class indicator。局部平滑／distance relevance。 | 直覺、少distribution assumptions。 | 維度災難、距離／scale敏感，k大可能欠擬合，p可不校準。 | 局部鄰居可查，但無全局係數。 | 保存全部training，複雜度由k與維度控制；A60下k=20已很平滑。 | 可非線性；不是無假設。 | A k5/10/20；B15/35/75；uniform。 |
| CART | 遞迴axis-aligned splits；A降低squared error，B降低Gini impurity。 | Interactions、不需線性，可視規則。 | 不穩、階梯式預測；Gini不是直接最小化Log Loss。 | 小樹高；深樹降低。 | 葉數／depth與leaf size控制；稀少葉機率高變動。 | 非線性與interactions，但外插有限。 | A depth1/2/3 leaf5；B depth2/3/4 leaf50。 |
| Linear SVM | 最小 $\lVert w\rVert^2/2+C\sum\xi_i$；margin score不是p；實作SVC(linear)，非LinearSVC。 | Margin regularization、linear boundary。 | 需要額外機率校準；校準季分布可能漂移。 | 中高score；校準後p仍非causal。 | support vectors／C影響複雜度，base與calibration時間pool分離。 | 線性boundary；sigmoid改p不改rank（方向正確時）。 | C=.1/1，probability=False，外部sigmoid。 |
| RBF SVM | $K(x,x^\prime)=e^{-\gamma\lVert x-x^\prime\rVert^2}$；kernel margin，另校準。 | 平滑非線性boundary。 | C/gamma/scale敏感；小資料或錯誤校準可generalize差。 | 低於linear；score需校準。 | 可隨support vectors增加，非單以features數等同自由度。 | 強，但不保證優。 | C=.1/1，gamma=scale，probability=False。 |
| Random Forest | Bootstrap trees average；B平均樹的class probability。分類max_features=sqrt；本研究Regression=1.0。 | 降低單樹variance、學interaction、不要求Gaussian。 | 有限樣本／弱訊號可無增量；impurity importance偏誤，相關特徵會分散importance。 | 中低；permutation importance依資料／metric，非因果。 | 200樹不是200個獨立樣本；depth／leaf控制，仍需足夠獨立teams/seasons。 | 有；A使用全部features候選，不可宣稱A每split也random feature subsampling。 | A depth2/3 leaf5；B depth3/5 leaf30；200trees CPU1。 |
| XGBoost | $f_M=\sum_m\eta h_m$；regularized additive trees，以gradient/Hessian近似objective。 | 正則化boosting、interaction、CPUhist可重現。 | 更多HP與誤設風險；shallow有限grid僅代表此配置，不等同boosting所有潛力。 | 中低；importance不是causal。 | 100trees、depth1/2、eta.03、lambda10限制complexity；A60難估多interaction。 | 有；與RF的bagging機制不同。 | n_estimators100，learning_rate.03，max_depth1/2，reg_lambda10，deviceCPU。 |

### Theory Boundaries

OLS無需 X 正態才能最小化SSE；常態誤差是特定推論的額外條件。LDA/QDA是generative assumptions，Logistic直接模型log-odds。Ridge的SSE與Lasso的SSE/(2n)係數不可不看convention直接比較alpha。Bayes classifier是真實posterior已知時的理論規則，不是LDA估計機率即等於Bayes Risk已達到。

縮放／median只fit當時Training或Development，省略C位置維度避免完整composition加intercept的perfect collinearity。Unknown player salary本身未用median或0補入。當score差很小，不能僅按模型複雜度推測variance已證實下降。

SVM Phase2 base／preprocessing用2021–22、sigmoid校準2022–23；Phase3 base用前兩季、校準2023–24，Test不校準。這既保留時間邊界，也使其與非SVM的fit scope不完全相同。Training score混base/calibration資料不作無偏內部評估。兩種SVM都用SVC(probability=False)，非任意內建random-fold probability=True。

## Actual Frozen Family Representatives

### Experiment A

| Model | Feature Set | Training RMSE | Validation RMSE | Test RMSE | Test MAE | Test R-squared | Frozen Hyperparameters |
|---|---|---|---|---|---|---|---|
| Mean Baseline | none | 0.129770 | 0.160803 | 0.160123 | 0.129268 | 0.000000 | {} |
| Previous-season WP Baseline | none | 0.119436 | 0.128097 | 0.147388 | 0.111382 | 0.152746 | {} |
| Linear Regression | F7 | 0.099960 | 0.126179 | 0.134273 | 0.104905 | 0.296813 | {} |
| Ridge Regression | F7 | 0.099961 | 0.126200 | 0.134259 | 0.104897 | 0.296963 | {"alpha": 0.1} |
| Lasso Regression | F7 | 0.100050 | 0.126605 | 0.133739 | 0.104537 | 0.302401 | {"alpha": 0.001, "max_iter": 10000} |
| KNN Regression | F1 | 0.099952 | 0.133564 | 0.136992 | 0.105000 | 0.268049 | {"n_neighbors": 10, "weights": "uniform"} |
| CART Regression | F1 | 0.087548 | 0.135615 | 0.130191 | 0.104393 | 0.338927 | {"max_depth": 3, "min_samples_leaf": 5} |
| Random Forest Regressor | F5 | 0.086896 | 0.132304 | 0.135431 | 0.105344 | 0.284640 | {"max_depth": 3, "min_samples_leaf": 5, "n_estimators": 200, "n_jobs": 1} |
| XGBoost Regressor | F1 | 0.096871 | 0.138755 | 0.137054 | 0.107384 | 0.267385 | {"device": "cpu", "learning_rate": 0.03, "max_depth": 1, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"} |

### Experiment B

| Model | Feature Set | Training Log Loss | Validation Log Loss | Test Log Loss | Test Accuracy | Test ROC AUC | Test Brier | Frozen Hyperparameters |
|---|---|---|---|---|---|---|---|---|
| Majority Class + Training Prior Baseline | none | 0.685391 | 0.690169 | 0.689575 | 0.543902 | 0.500000 | 0.248215 | {} |
| Logistic Regression | F7 | 0.647160 | 0.630119 | 0.628584 | 0.651220 | 0.697395 | 0.219388 | {"C": 10.0, "max_iter": 2000} |
| KNN Classifier | F7 | 0.642582 | 0.634630 | 0.632295 | 0.642276 | 0.691372 | 0.220962 | {"n_neighbors": 75, "weights": "uniform"} |
| LDA | F7 | 0.647221 | 0.629941 | 0.628417 | 0.651220 | 0.697277 | 0.219332 | {"shrinkage": "auto", "solver": "lsqr"} |
| QDA | F0 | 0.675549 | 0.659553 | 0.647476 | 0.642276 | 0.691975 | 0.222977 | {"reg_param": 0.5} |
| CART Classifier | F0 | 0.638861 | 0.632850 | 0.640955 | 0.643089 | 0.676900 | 0.224715 | {"max_depth": 3, "min_samples_leaf": 50} |
| RBF SVM | F5 | 0.649927 | 0.642135 | 0.641030 | 0.633333 | 0.690670 | 0.224597 | {"C": 0.1, "gamma": "scale", "kernel": "rbf", "probability": false} |
| Random Forest Classifier | F2 | 0.621123 | 0.631428 | 0.625891 | 0.647967 | 0.702694 | 0.218172 | {"max_depth": 5, "min_samples_leaf": 30, "n_estimators": 200, "n_jobs": 1} |
| XGBoost Classifier | F2 | 0.636378 | 0.632865 | 0.630021 | 0.640650 | 0.702115 | 0.219868 | {"device": "cpu", "learning_rate": 0.03, "max_depth": 2, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"} |
| Linear SVM | F6 | 0.650374 | 0.636049 | 0.631280 | 0.647967 | 0.693435 | 0.220510 | {"C": 1.0, "kernel": "linear", "probability": false} |
| Historical Performance Baseline | F0 | 0.648813 | 0.631853 | 0.626717 | 0.650407 | 0.699814 | 0.218632 | {"C": 1.0, "max_iter": 2000} |

## Same-family F0 vs F7: Feature and Tuning Effects

下表不重新選model或hyperparameters。所有列使用共同原正式樣本；HP Equal確認F0／F7是否凍結相同參數。False的差含feature與tuning effect；即便True也不等於causal effect。A為RMSE、B為Log Loss。

| Task | Model | Validation F0 | Validation F7 | Test F0 | Test F7 | HP Equal |
|---|---|---|---|---|---|---|
| A | CART Regression | 0.140414 | 0.135615 | 0.131368 | 0.143981 | False |
| A | KNN Regression | 0.135937 | 0.139356 | 0.129879 | 0.150500 | False |
| A | Lasso Regression | 0.130392 | 0.126605 | 0.130958 | 0.133739 | True |
| A | Linear Regression | 0.130180 | 0.126179 | 0.131047 | 0.134273 | True |
| A | Random Forest Regressor | 0.134998 | 0.132853 | 0.133568 | 0.135517 | True |
| A | Ridge Regression | 0.130208 | 0.126200 | 0.131038 | 0.134259 | True |
| A | XGBoost Regressor | 0.139713 | 0.139558 | 0.131935 | 0.136951 | False |
| B | CART Classifier | 0.632850 | 0.632850 | 0.640955 | 0.640955 | True |
| B | KNN Classifier | 0.637438 | 0.634630 | 0.627721 | 0.632295 | True |
| B | LDA | 0.631621 | 0.629941 | 0.626310 | 0.628417 | True |
| B | Linear SVM | 0.637758 | 0.637236 | 0.627682 | 0.630982 | True |
| B | Logistic Regression | 0.631830 | 0.630119 | 0.626752 | 0.628584 | True |
| B | QDA | 0.659553 | 0.664400 | 0.647476 | 0.652650 | True |
| B | RBF SVM | 0.644006 | 0.646019 | 0.638329 | 0.638971 | True |
| B | Random Forest Classifier | 0.634166 | 0.633533 | 0.627150 | 0.630710 | True |
| B | XGBoost Classifier | 0.632896 | 0.633933 | 0.629996 | 0.631007 | True |

## Result-based Appraisal, Not a Universal Model Ranking

- **A:** OLS/F7 Test0.134273、RF/F5 0.135431、XGB/F1 0.137054，僅支持這批凍結配置下OLS優於兩個ensemble代表。CART/F1 Test0.130191更低，但Validation不是主模型，故不改選CART。Ridge／Lasso與OLS差距小，不宣稱顯著勝負。
- **B:** RF/F2 Test Log Loss0.625891低於LDA/F7 0.628417；不能說linear永遠優於nonlinear。RF/F2與LDA/F7也不是純算法effect。QDA/F0已成功執行，但0.647476比LDA/F7差，不代表所有quadratic boundary均不適用。
- **Feature effect:** OLS F0→F7 Test RMSE 0.131047→0.134273；LDA F0→F7 Log Loss 0.626310→0.628417，兩者均變差。OLS 從 F0 的一個 predictor 增至 F7 的六個 predictors；較高自由度或 regime shift 是可能解釋，並非已識別的 variance components 或 causal mechanisms。
- **Validation optimism:** 300候選、單一Validation季；微小勝差可能不穩，並非Test排名改變就證明原流程無效。需保留選擇規則而非追回Test winner。
- **Extensions:** 固定OLS/LDA的minutes在兩年loss改善，但2024–25 B Accuracy下降；T−60 probability loss改善，2024–25 Recall／F1及ECE不全改善。以一個metric下降包裝全面改善不正確。全部為Post-test Exploratory，不取代原主模型。

## Course and Theory Links

[ESLII官方教材](https://link.springer.com/book/10.1007/978-0-387-84858-7)：Ch.2 supervised risk／bias–variance；Ch.3 OLS／regularization；Ch.4 Logit／LDA／QDA；Ch.7 assessment；Ch.9 CART；Ch.10 boosting；Ch.12 SVM；Ch.13 nearest neighbors；Ch.15 RF；Ch.16 ensembles。實際ASML週次沿用 [Course Mapping](../publication/course_material_mapping.md)，不因教材章節順序自行猜週次。

[Gneiting & Raftery](https://doi.org/10.1198/016214506000001437)說明proper scores，不保證finite-sample顯著；[Tashman](https://doi.org/10.1016/S0169-2070(00)00065-0)有助分辨rolling inputs與parameter refit。這些理論不要求本輪繼續開發模型。

## Complete Results and Traceability

完整151／197列CSV保留所有模型×F、metrics、baseline、樣本、HP與source path；本文件僅從其產生展示。凍結設定來源是本地原Phase2 JSON；public完整grid及彙整表可查。原formal與extension的CSV、predictions及模型不改寫。數值誤植訂正見 [Corrections](documentation_corrections.csv)，來源核對與SHA見 [Manifest](review_manifest.json)。
