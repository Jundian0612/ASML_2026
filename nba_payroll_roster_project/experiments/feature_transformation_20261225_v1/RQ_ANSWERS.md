# Feature Transformation — Evidence-based Research Answers

本文件只解讀已完成的固定數值，沒有任何新增模型、重訓、調參、Test-based selection或原正式文件修改。全部為 **Post-test Exploratory Feature Transformation Experiment**。

## RQ1 — Does Transformation Improve Regression RMSE?

有局部、幅度小的改善，並非普遍成立。Frozen與Tuned兩階段的OLS均由Validation選T1：Validation RMSE 0.126179→0.125119，Test 0.134273→0.133122（Δ=−0.001152，約0.858%相對改善）。其Test MAE=0.102289、R²=0.308826。Frozen Ridge亦選T1，Test0.134259→0.133136。Tuned Lasso選T1，必須對照自己重新調參後的T0 0.134213→0.133091，不能借用Frozen T0來放大改善。

## RQ2 — Does Transformation Improve Classification Log Loss?

Frozen Logistic／LDA均選T1，Test分別0.628584→0.627791及0.628417→0.628042。Tuned LDA以shrinkage=.1選T2，Test0.627820→0.627179；同階段T0也有公平調參，不能將原auto-shrinkage的0.628417當同HP的純Feature Effect。Tuned XGBoost選T2，Test0.629101→0.628711。改善量小，沒有顯著性或部署收益結論。

分類指標不全面改善。例如Tuned LDA/T2 Accuracy=0.649593、ROC-AUC=0.698596、Brier=0.218771、Precision=0.654145、Recall=0.754858、Specificity=0.524064、F1=0.700902。完整T0及轉換後分數應一起閱讀，不以Log Loss改善就推論Accuracy、Recall與Calibration全部改善。

## RQ3 — Which Transformation Is Preferred on Validation?

Frozen整體最低Validation為OLS/T1（0.125119）及Logistic/T1（0.629465）；Tuned為OLS/T1（0.125119）及LDA/T2（0.629233）。這是本輪探索流程的Validation-selected設定，不取代原正式OLS/F7與LDA/F7。

T3/T4不是在所有模型都有效。RF/XGBoost Regressors選T5，但這兩個選擇在Test反而較其各自T0差。各family選擇與完整T0–T5表見下方與CSV，不能只報有利模型。

## RQ4 — Does Validation Improvement Persist on Test?

| stage | task | families | selected_non_T0 | selected_test_improved | selected_test_worsened |
|---|---|---|---|---|---|
| frozen | A | 7 | 5 | 2 | 3 |
| frozen | B | 9 | 4 | 2 | 2 |
| tuned | A | 7 | 6 | 3 | 3 |
| tuned | B | 9 | 5 | 3 | 2 |

Frozen A有5家族選非T0，只有2家Test改善；Tuned A為6家中3家。Frozen B為4家中2家，Tuned B為5家中3家。轉換在Validation較好不保證Test延續，且這些是多次事後探索，不是獨立重複驗證次數。

明確反例：Frozen A RF選T5，Validation0.132853→0.132706，但Test0.135517→0.138081；XGB Validation0.139558→0.136319，但Test0.136951→0.141595。Tuned後RF/XGB仍各惡化0.001097／0.004079。KNN/T1兩階段Test皆由0.150500惡化至0.155612。

## RQ5 — Simple versus Complex Models

本輪小幅可延續改善較常出現在OLS、Ridge、Lasso、Logistic與LDA，不是「簡單模型普遍最佳」定理。RF／XGB有些特定T在Test觀測改善，但不一定由Validation選中。Frozen CPT、RF與XGB的T0都是原F7設定，不能拿原研究其他Feature Set的family representative混作T0。

Stage2固定每個family相同1個OLS或3個候選，T0–T5完全相同grid與候選預算；共276個調參候選結果列。OLS無HP可調，不能為湊預算重複相同設定。改變特徵數也改變KNN距離或RF feature sampling，故結果不完全是單一函數曲率的量測。

## RQ6 — Does Regularization Help the Expanded Design?

A的T5共有27特徵。OLS Training/Validation/Test RMSE為0.078593/0.180174/0.145450；Tuned Ridge(alpha10)為0.098677/0.127401/0.131808。較高Training Loss搭配較低Validation/Test Loss，符合收縮可改善此高維設計泛化的觀測，但Ridge/T1的Validation0.125267仍優於其T5，故不能因T5 Test較低而改選T5。

Tuned Lasso/T5 alpha=.001為0.097784/0.127861/0.132048。alpha=.0001的T5候選出現ConvergenceWarning，已保留其實測分數與警告，但eligible_for_selection=False；沒有增加iterations或依Test重新搜尋來「修好」它。其餘選定模型均成功完成。

## RQ7 — Incremental Financial/Roster Nonlinearity Beyond History

不能從「F7+轉換優於F7」直接宣稱薪資有額外預測價值。原OLS/F0 Test RMSE=0.131047，仍低於Validation選中的OLS/T1 0.133122。原LDA/F0 Test Log Loss=0.626310，仍低於Frozen LDA/T1 0.628042與Tuned LDA/T2 0.627179。

額外歷史平方也不是必然有效：OLS H0/H1 Test=0.131047/0.137697，LDA=0.626310/0.629052；兩者Validation改善未延續。

更嚴格的matched nonlinear-history控制H5=F7+歷史平方，H6再加salary/roster squares、H7再加interactions。OLS H5/H6/H7 Validation=0.125727/0.141610/0.131519，Test=0.137660/0.134299/0.134256；LDA Validation=0.629676/0.631032/0.629685，Test=0.629994/0.628631/0.629802。不能因H6/H7部分Test較低、但Validation較差，就事後改選它們。因此尚無穩定證據支持薪資／陣容的非線性或交互作用，具有超越歷史基準的額外預測價值。這也不是證明真實關係必為線性或永遠不存在。

## RQ8 — Is Small Sample Size Proven to Explain Ensemble Performance?

沒有。A只有兩個whole-season prefixes（30與60隊），加入樣本同時改變年度組成與資料分布，不能識別純sample-size effect。T0 RF Validation RMSE 0.132405→0.132853反而略差；XGB 0.141276→0.139558略好；OLS 0.128222→0.126179略好。這不足以支持「複雜模型差一定是樣本不足」。

B使用533/1230/1779/2460個固定日曆前綴，曲線也非單調；例如LDA/T0 Validation LL為0.640385/0.630531/0.632366/0.629529。轉換與HP已用同Validation選過，曲線有selection optimism，不當作獨立樣本外證據。全部沒有Random Split或Test學習曲線。

## RQ9 — Does Full Polynomial Expansion Harm Generalization?

有明顯反例但不是普遍定理。OLS T0→T5 Training RMSE從0.099960降至0.078593，Validation從0.126179升至0.180174，Test從0.134273升至0.145450，為本資料中典型的Overfitting警訊。不同階段fit pool仍須區分，不把Test−Training當純bias/variance分解。

B所有9個家族的T5 Test Loss均高於自己同階段T0（Frozen與Tuned皆如此）。QDA/T5雖通過原樣本／covariance數值Gate，仍表現很差：Frozen LL1.305699、Tuned1.026903；數值可擬合不等於分布假設或機率估計良好，不能虛稱其訓練失敗或有效改善。A的KNN、Lasso及Tuned Ridge則有T5 Test較低的例外，但不能用Test最低取代Validation-selected T。

## RQ10 — Appropriate Research Positioning

可整理為探索性補充結果，而非新增獨立Confirmatory Test。較可引用的結論是：有限且公平的轉換比較顯示Log有少量局部改善；完整二階展開可增加過擬合；Regularization可緩和但不保證優於較簡特徵；財務非線性尚未穩定超越F0。所有2024–25結果均為已見Test之後的探索，不改原正式主模型、既有報告或投影片。

## Statistical, Data and Implementation Limits

- A Train60、Test30，N/p在T5僅60/27=2.222；滿秩與Condition≈401.84不代表估計可靠，也不必把它誇大為數值不可解。
- B67特徵有較多比賽，但同隊重複、年度特徵重複，有效獨立資訊遠少於2460；沒有iid p-values或CI。
- B T1–T4是team transform then difference；T5是原連續差值輸入的多項式，兩種統計意義不同。
- 轉換在imputation之前；T5 B的原始缺值單元由128增至1216，再由fit-only median處理。模型矩陣沒有NaN/Inf，但改善不能完全歸為薪資曲率，亦可能受representation與missingness propagation影響。
- 原資料薪資口徑、Unknown、snapshot vintage與game-date membership限制未消失；沒有重新收集資料或查核全部合約。
- Delta Loss=Transformed−T0；負值改善。相對改善百分比以同stage、同family的T0為分母，不跨stage混用。
- Nonlinear response曲線是Training-fit條件模型反應，不是causality、nba最適配置或新的預測評估；Guard/Forward變動守恆，Center固定，外插遮罩保留。

## Complete Validation-selected Comparison

| stage | task | model | validation_selected_transformation | original_validation_loss | selected_validation_loss | original_test_loss | selected_test_loss | delta_test_loss |
|---|---|---|---|---|---|---|---|---|
| frozen | A | CART Regression | T0 | 0.135615 | 0.135615 | 0.143981 | 0.143981 | 0.000000 |
| frozen | A | KNN Regression | T1 | 0.139356 | 0.134225 | 0.150500 | 0.155612 | 0.005112 |
| frozen | A | Lasso Regression | T0 | 0.126605 | 0.126605 | 0.133739 | 0.133739 | 0.000000 |
| frozen | A | Linear Regression | T1 | 0.126179 | 0.125119 | 0.134273 | 0.133122 | -0.001152 |
| frozen | A | Random Forest Regressor | T5 | 0.132853 | 0.132706 | 0.135517 | 0.138081 | 0.002564 |
| frozen | A | Ridge Regression | T1 | 0.126200 | 0.125267 | 0.134259 | 0.133136 | -0.001123 |
| frozen | A | XGBoost Regressor | T5 | 0.139558 | 0.136319 | 0.136951 | 0.141595 | 0.004644 |
| frozen | B | CART Classifier | T0 | 0.632850 | 0.632850 | 0.640955 | 0.640955 | 0.000000 |
| frozen | B | KNN Classifier | T0 | 0.634630 | 0.634630 | 0.632295 | 0.632295 | 0.000000 |
| frozen | B | LDA | T1 | 0.629941 | 0.629910 | 0.628417 | 0.628042 | -0.000375 |
| frozen | B | Linear SVM | T0 | 0.637236 | 0.637236 | 0.630982 | 0.630982 | 0.000000 |
| frozen | B | Logistic Regression | T1 | 0.630119 | 0.629465 | 0.628584 | 0.627791 | -0.000792 |
| frozen | B | QDA | T0 | 0.664400 | 0.664400 | 0.652650 | 0.652650 | 0.000000 |
| frozen | B | RBF SVM | T1 | 0.646019 | 0.645823 | 0.638971 | 0.641187 | 0.002215 |
| frozen | B | Random Forest Classifier | T0 | 0.633533 | 0.633533 | 0.630710 | 0.630710 | 0.000000 |
| frozen | B | XGBoost Classifier | T4 | 0.633933 | 0.633694 | 0.631007 | 0.631379 | 0.000372 |
| tuned | A | CART Regression | T0 | 0.135615 | 0.135615 | 0.143981 | 0.143981 | 0.000000 |
| tuned | A | KNN Regression | T1 | 0.139356 | 0.134225 | 0.150500 | 0.155612 | 0.005112 |
| tuned | A | Lasso Regression | T1 | 0.126215 | 0.125548 | 0.134213 | 0.133091 | -0.001123 |
| tuned | A | Linear Regression | T1 | 0.126179 | 0.125119 | 0.134273 | 0.133122 | -0.001152 |
| tuned | A | Random Forest Regressor | T5 | 0.132853 | 0.131124 | 0.135517 | 0.136614 | 0.001097 |
| tuned | A | Ridge Regression | T1 | 0.126200 | 0.125267 | 0.134259 | 0.133136 | -0.001123 |
| tuned | A | XGBoost Regressor | T5 | 0.139558 | 0.132985 | 0.136951 | 0.141031 | 0.004079 |
| tuned | B | CART Classifier | T0 | 0.632850 | 0.632850 | 0.640955 | 0.640955 | 0.000000 |
| tuned | B | KNN Classifier | T0 | 0.634630 | 0.634630 | 0.632295 | 0.632295 | 0.000000 |
| tuned | B | LDA | T2 | 0.629529 | 0.629233 | 0.627820 | 0.627179 | -0.000641 |
| tuned | B | Linear SVM | T0 | 0.637232 | 0.637232 | 0.630953 | 0.630953 | 0.000000 |
| tuned | B | Logistic Regression | T1 | 0.630119 | 0.629465 | 0.628584 | 0.627791 | -0.000792 |
| tuned | B | QDA | T0 | 0.664400 | 0.664400 | 0.652650 | 0.652650 | 0.000000 |
| tuned | B | RBF SVM | T1 | 0.646019 | 0.645823 | 0.638971 | 0.641187 | 0.002215 |
| tuned | B | Random Forest Classifier | T3 | 0.632038 | 0.631620 | 0.628507 | 0.628787 | 0.000280 |
| tuned | B | XGBoost Classifier | T2 | 0.631849 | 0.631776 | 0.629101 | 0.628711 | -0.000390 |

## Evidence Files

- [All Stage1/Stage2/control results](results/all_selected_train_validation_test_results.csv)
- [All tuning candidates, including nonconverged row](results/tuned_hyperparameters/all_candidate_train_validation_results.csv)
- [Same-model differences and relative improvement](results/same_model_transformation_comparison.csv)
- [Historical controls](results/historical_baseline_control.csv)
- [Learning curves](results/learning_curves.csv)
- [Warnings](publication/model_warning_summary.csv), [independent metric verification](publication/scientific_verification_summary.json)
- [Full feature diagnostics](results/diagnostics/feature_diagnostics.csv), [VIF](results/diagnostics/feature_vif.csv)
- [Figure index](figures/figure_index.csv)
