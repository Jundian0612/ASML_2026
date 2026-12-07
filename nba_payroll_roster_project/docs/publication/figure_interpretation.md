# Formal Figure Interpretation

All plots are unchanged original artifacts. Figure IDs identify this documentation inventory, not a new experiment. Dataset splits are never interchangeable.

## Fig-01 — Temporal Train / Validation / Test Timeline

- Dataset Split: **Design; no performance estimate**.
- Axes and sample: 時間向右，方塊為初始歷史、Training、Validation、Test；無數值 Y-axis。
- Reading, conclusion and limits: 展示年度角色與 final development refit，不是模型績效；時間較早不證明資料當年已發布。
- Recommended Report Chapter: 8.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/01_train_validation_test_timeline.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/01_train_validation_test_timeline.pdf).

## Fig-02 — Research Framework

- Dataset Split: **Design; no performance estimate**.
- Axes and sample: 箭頭由先前年度特徵／Strict Pregame History 流向凍結設定、Development Refit 與 Test；無數值座標。
- Reading, conclusion and limits: 區分資料、估計、選擇與評估，不能把框架本身當成效果證據。
- Recommended Report Chapter: 6.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/02_research_framework.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/02_research_framework.pdf).

## Fig-03 — A Training Correlation

- Dataset Split: **Training-only**.
- Axes and sample: X/Y 是 Training features 與下一季 target；顏色是 Pearson r（−1到1）。
- Reading, conclusion and limits: 60個Training team-seasons的 marginal correlation；Payroll r=.401413不證明控制歷史後有增量價值。
- Recommended Report Chapter: 3.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/eda_A_training_correlation.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/eda_A_training_correlation.pdf).

## Fig-04 — Regression: Frozen Family Representatives

- Dataset Split: **Final Test 2024–25**.
- Axes and sample: Y為已凍結家族代表模型／Feature Set，X為Final Test RMSE；橘色是原主模型。
- Reading, conclusion and limits: bar越短loss越低；排列沿原Validation而非重新Test選模，CART較低不改主模型。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/A_final_model_comparison.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/A_final_model_comparison.pdf).

## Fig-05 — Classification: Frozen Family Representatives

- Dataset Split: **Final Test 2024–25**.
- Axes and sample: Y為已凍結家族代表，X為Final Test Log Loss；橘色為LDA/F7。
- Reading, conclusion and limits: 不是Accuracy；RF/F2較低不改事前選定LDA，也不能把跨家族差異稱Feature Effect。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/B_final_model_comparison.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/B_final_model_comparison.pdf).

## Fig-06 — Actual vs Predicted Winning Percentage and Residuals

- Dataset Split: **Final Test 2024–25**.
- Axes and sample: 左X actual WP、Y predicted WP；右X predicted WP、Y residual=actual−predicted。
- Reading, conclusion and limits: 2024–25的30隊與主Linear/F7。左接近identity較好；右接近零較好；預測向中間集中，不能單憑圖證明誤差機制。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/A_actual_predicted_residual.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/A_actual_predicted_residual.pdf).

## Fig-07 — Final Test ROC Curves

- Dataset Split: **Final Test 2024–25**.
- Axes and sample: X為False Positive Rate，Y為True Positive Rate；legend是各凍結家族AUC。
- Reading, conclusion and limits: 2024–25的1,230場；LDA/F7 AUC=.697277，ROC量ranking不量calibration；曲線密集宜全寬閱讀。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/B_final_ROC.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/B_final_ROC.pdf).

## Fig-08 — Final Test Confusion Matrices

- Dataset Split: **Final Test 2024–25; threshold 0.5**.
- Axes and sample: 橫軸predicted、縱軸actual Home Win；左主LDA/F7、右固定Historical Logistic。
- Reading, conclusion and limits: threshold=.5，主矩陣[[291,270],[159,510]]；Recall高不代表兩類同樣容易判對，不能拿本圖調threshold。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/B_final_confusion_matrices.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/B_final_confusion_matrices.pdf).

## Fig-09 — Probability Calibration: Five Fixed Bins

- Dataset Split: **Final Test 2024–25**.
- Axes and sample: X為每bin平均預測機率、Y為觀測Home Win率；虛線為identity。
- Reading, conclusion and limits: 2024–25五個固定uniform bins；需同讀bin counts，稀疏點或接近對角線不證明perfect calibration。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/B_final_calibration.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/B_final_calibration.pdf).

## Fig-10 — Regression: Same-family F0 vs F7

- Dataset Split: **Final Test 2024–25**.
- Axes and sample: X為同家族F0 Test RMSE、Y為F7 Test RMSE；虛線identity。
- Reading, conclusion and limits: 對角線下才F7較好；Linear/F7較F0差。其他家族可能Hyperparameters不同；labels密集時同讀Chapter13表格。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/A_F0_vs_F7.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/A_F0_vs_F7.pdf).

## Fig-11 — Classification: Same-family F0 vs F7

- Dataset Split: **Final Test 2024–25**.
- Axes and sample: X為同家族F0 Test Log Loss、Y為F7 Test Log Loss。
- Reading, conclusion and limits: LDA/F7高於F0，不能把Test中較有利的F set改為原主模型。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/B_F0_vs_F7.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/B_F0_vs_F7.pdf).

## Fig-12 — Prespecified Missing Salary Sensitivity

- Dataset Split: **Final Test; unchanged evaluation rows**.
- Axes and sample: X為主模型／預定Logistic，Y為Final Test Loss；bar區分全Development及完整Source Salary Development。
- Reading, conclusion and limits: 同full Test rows比較；A變化小幅較差、B小幅較好，不等同完整金額不確定性或等效檢定。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/final_missing_salary_sensitivity.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/final_missing_salary_sensitivity.pdf).

## Fig-13 — Regression Feature Sets on Validation

- Dataset Split: **Validation 2023–24**.
- Axes and sample: X為F0–F7，Y為model family，顏色為指定split的主要Loss。
- Reading, conclusion and limits: 看同family橫向比較；空白未適用／未執行不是0 loss，不能Test重新選主模型。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/A_feature_set_comparison.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/A_feature_set_comparison.pdf).

## Fig-14 — Regression: Training vs Validation

- Dataset Split: **Phase 2 Training / Validation**.
- Axes and sample: 模型與Feature Set對應的Training/Validation主要Loss；A為RMSE、B為Log Loss。
- Reading, conclusion and limits: 原選模階段，與Final Test必須分開標示；不能跨模型差值直接歸因於新Features。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/A_model_comparison.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/A_model_comparison.pdf).

## Fig-15 — Limited-grid Regression Complexity Diagnostics

- Dataset Split: **Phase 2 Training / Validation; F7**.
- Axes and sample: 各panel X為K、Depth、alpha或C等原有限參數，Y為Training/Validation主要Loss。
- Reading, conclusion and limits: 用有限grid觀察複雜度診斷，非直接bias–variance分解；不是Test曲線，不擴張搜尋。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/A_tuning_complexity_curves.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/A_tuning_complexity_curves.pdf).

## Fig-16 — Regression Validation Predictions and Residuals

- Dataset Split: **Validation 2023–24**.
- Axes and sample: Actual/Predicted Winning Percentage及Predicted/Residual panels。
- Reading, conclusion and limits: Validation30隊，主Linear/F7；不是Final Test。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/A_validation_actual_residual.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/A_validation_actual_residual.pdf).

## Fig-17 — Classification Feature Sets on Validation

- Dataset Split: **Validation 2023–24**.
- Axes and sample: X為F0–F7，Y為model family，顏色為指定split的主要Loss。
- Reading, conclusion and limits: 看同family橫向比較；空白未適用／未執行不是0 loss，不能Test重新選主模型。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/B_feature_set_comparison.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/B_feature_set_comparison.pdf).

## Fig-18 — Classification: Training vs Validation

- Dataset Split: **Phase 2 Training / Validation**.
- Axes and sample: 模型與Feature Set對應的Training/Validation主要Loss；A為RMSE、B為Log Loss。
- Reading, conclusion and limits: 原選模階段，與Final Test必須分開標示；不能跨模型差值直接歸因於新Features。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/B_model_comparison.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/B_model_comparison.pdf).

## Fig-19 — Limited-grid Classification Complexity Diagnostics

- Dataset Split: **Phase 2 Training / Validation; F7**.
- Axes and sample: 各panel X為K、Depth、alpha或C等原有限參數，Y為Training/Validation主要Loss。
- Reading, conclusion and limits: 用有限grid觀察複雜度診斷，非直接bias–variance分解；不是Test曲線，不擴張搜尋。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/B_tuning_complexity_curves.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/B_tuning_complexity_curves.pdf).

## Fig-20 — Validation Confusion Matrix

- Dataset Split: **Validation 2023–24; threshold 0.5**.
- Axes and sample: 橫軸predicted class、縱軸true class，positive Home Win。
- Reading, conclusion and limits: Validation1,230場、threshold=.5；不與Test矩陣混用。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/B_validation_confusion_matrix.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/B_validation_confusion_matrix.pdf).

## Fig-21 — Classification Validation ROC and Calibration

- Dataset Split: **Validation 2023–24**.
- Axes and sample: ROC panel為FPR/TPR；calibration panel為平均預測機率/觀測頻率。
- Reading, conclusion and limits: Validation診斷，ranking與calibration不同；不能據此稱Final Test結果。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/B_validation_roc_calibration.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/B_validation_roc_calibration.pdf).

## Fig-22 — A Feature By Season

- Dataset Split: **Training / Validation diagnostic**.
- Axes and sample: X為target season及split，Y為各panel的feature值；箱形圖展示分位數。
- Reading, conclusion and limits: 含lag payroll、G/F roster、salary share與歷史勝率；不是當季原始薪資美元分布，無Test。
- Recommended Report Chapter: 3.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/eda_A_feature_by_season.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/eda_A_feature_by_season.pdf).

## Fig-23 — A Target Distribution

- Dataset Split: **Training / Validation diagnostic**.
- Axes and sample: X為Winning Percentage，Y為Count；左Training60、右Validation30。
- Reading, conclusion and limits: 看分布與range，不把聯盟平均勝率=.5當成模型能力。
- Recommended Report Chapter: 3.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/eda_A_target_distribution.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/eda_A_target_distribution.pdf).

## Fig-24 — B Feature By Season

- Dataset Split: **Training / Validation diagnostic**.
- Axes and sample: X為target season/split，Y為各panel的Home−Away feature值。
- Reading, conclusion and limits: 原程式展示F7前六項歷史／休息／flag欄，不應誤稱展示全部12項；完整摘要另讀EDA CSV。
- Recommended Report Chapter: 3.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/eda_B_feature_by_season.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/eda_B_feature_by_season.pdf).

## Fig-25 — B Target Distribution

- Dataset Split: **Training / Validation diagnostic**.
- Axes and sample: X為Home Win 0/1，Y為Count；左右分別Training/Validation。
- Reading, conclusion and limits: 類別比例顯示majority benchmark的必要性，Accuracy需搭配probability loss。
- Recommended Report Chapter: 3.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/eda_B_target_distribution.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/eda_B_target_distribution.pdf).

## Fig-26 — B Training Correlation

- Dataset Split: **Training-only**.
- Axes and sample: X/Y 是 Training game features 與 Home Win；顏色是 Pearson r。
- Reading, conclusion and limits: 2,460場Training比賽，兩個history flags及部分block相關；不是Test EDA或獨立樣本推論。
- Recommended Report Chapter: 3.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/eda_B_training_correlation.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/eda_B_training_correlation.pdf).

## Fig-27 — Validation Missing Salary Sensitivity

- Dataset Split: **Validation; development not yet refit**.
- Axes and sample: 原圖標示之模型／情境與Training/Validation主要Loss。
- Reading, conclusion and limits: 預定Missing Salary sensitivity；同rows才可直接比較，不補原始缺薪資。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/missing_salary_sensitivity.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/missing_salary_sensitivity.pdf).

## Fig-28 — Validation Block Permutation Importance

- Dataset Split: **Validation; after configuration freeze**.
- Axes and sample: block與置換後Validation Loss增加及擾動變異。
- Reading, conclusion and limits: Validation選模凍結後的診斷；擾動SD不是CI，B年度值按team-season一致置換。
- Recommended Report Chapter: 12.
- Original file: [PNG](../../results/prediction_phase2_20261206_v3/figures/validation_block_importance.png) / [PDF](../../results/prediction_phase2_20261206_v3/figures/validation_block_importance.pdf).

## Fig-29 — Regression Feature Sets

- Dataset Split: **Final Test 2024–25; all frozen settings**.
- Axes and sample: X為F0–F7，Y為model family，顏色為指定split的主要Loss。
- Reading, conclusion and limits: 看同family橫向比較；空白未適用／未執行不是0 loss，不能Test重新選主模型。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/A_final_feature_set_comparison.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/A_final_feature_set_comparison.pdf).

## Fig-30 — Team-level Prediction Errors

- Dataset Split: **Final Test 2024–25; post-assessment descriptive**.
- Axes and sample: Y為30隊名稱；X為actual−predicted WP，排序依absolute error。
- Reading, conclusion and limits: 正值低估、負值高估，與薪資效率或因果效果不同；排序僅描述，不刪難預測隊伍。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/A_team_prediction_error.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/A_team_prediction_error.pdf).

## Fig-31 — Regression Errors Across Fit Pools

- Dataset Split: **Phase 2 Train/Validation; Phase 3 refit Test**.
- Axes and sample: X為凍結家族代表，Y為RMSE（A）或Log Loss（B），三色為原Training、原Validation、final Test。
- Reading, conclusion and limits: fit pools不同；Test−Validation不是同一估計器純generalization gap，低Training loss不保證Test好。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/A_train_validation_test_error.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/A_train_validation_test_error.pdf).

## Fig-32 — Classification Feature Sets

- Dataset Split: **Final Test 2024–25; all frozen settings**.
- Axes and sample: X為F0–F7，Y為model family，顏色為指定split的主要Loss。
- Reading, conclusion and limits: 看同family橫向比較；空白未適用／未執行不是0 loss，不能Test重新選主模型。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/B_final_feature_set_comparison.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/B_final_feature_set_comparison.pdf).

## Fig-33 — Classification Errors Across Fit Pools

- Dataset Split: **Phase 2 Train/Validation; Phase 3 refit Test**.
- Axes and sample: X為凍結家族代表，Y為RMSE（A）或Log Loss（B），三色為原Training、原Validation、final Test。
- Reading, conclusion and limits: fit pools不同；Test−Validation不是同一估計器純generalization gap，低Training loss不保證Test好。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/B_train_validation_test_error.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/B_train_validation_test_error.pdf).

## Fig-34 — Post-assessment Block Permutation Importance

- Dataset Split: **Final Test; exploratory interpretation only**.
- Axes and sample: Y為feature block，X為Permutation後Test Loss增加；error bar為擾動SD。
- Reading, conclusion and limits: 固定主模型、只作事後解讀；不是CI、不改選模，相關features及不自然組合限制解釋。
- Recommended Report Chapter: 13.
- Original file: [PNG](../../results/prediction_phase3_20261207_v2/figures/final_exploratory_block_importance.png) / [PDF](../../results/prediction_phase3_20261207_v2/figures/final_exploratory_block_importance.pdf).

