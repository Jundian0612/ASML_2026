# 原始 Team-season Baseline 圖表

## 做了什麼

本資料夾集中保存原 Figure 1–9，與老師回饋後的 v1／v2 分開。2026-11-29 僅從 figures 根目錄搬移這九張 PNG，圖片內容與檔名不變，沒有重新產圖、修改資料或訓練模型。

## 原圖如何建立

主要樣本是 2020-21 至 2023-24 的 120 筆 team-season；Figure 2 使用 2021-22 的 30 隊。

| 圖片 | 內容與方法 | 原建立程式 |
|---|---|---|
| [Figure 1](./figure_1_payroll_vs_win_pct.png) | payroll ratio 與 winning percentage scatter plot／fitted line | Notebook |
| [Figure 2](./figure_2_roster_composition.png) | Guard／Forward／Center player-count shares；原本依勝率排序 | Notebook |
| [Figure 3](./figure_3_position_composition_vs_win_pct.png) | 各位置 roster share 與勝率的 marginal relationships | Notebook |
| [Figure 4](./figure_4_salary_allocation_vs_win_pct.png) | 各位置 salary share 與勝率的 marginal relationships | Notebook |
| [Figure 5](./figure_5_payroll_efficiency.png) | 2023-24 實際勝率減 payroll-only OLS 預測的 residual | Additional figures script |
| [Figure 6](./figure_6_correlation_heatmap.png) | 主要數值欄位的 correlation heatmap | Notebook |
| [Figure 7](./figure_7_multiseason_payroll_relationship.png) | 各 season 的 payroll／勝率 scatter plots 與 fitted lines | Additional figures script |
| [Figure 8](./figure_8_regression_diagnostics.png) | OLS residual-vs-fitted 與 normal Q-Q diagnostics | Notebook |
| [Figure 9](./figure_9_logistic_roc_auc.png) | 季末勝率至少 50% 的 Logistic Regression，In-sample ROC／AUC | Notebook |

原始程式：[nba_payroll_roster_analysis.ipynb](../../nba_payroll_roster_analysis.ipynb)、[make_additional_figures.py](../../make_additional_figures.py)。輸入為 本機封存的 team-season baseline CSV 及 Notebook 使用的 本機原始來源資料。

## 本次修改與如何追溯

- 九張原圖僅移動位置，SHA-256 與搬移前相同；完整舊路徑／新路徑及 hashes 見 [公開圖片路徑與 SHA-256](../../docs/publication/historical_figure_locations.csv)。
- 歷史 manifest 未改寫；核對其中的舊 `figures/figure_*.png` 路徑時，先依上述搬移紀錄找到本資料夾。
- 舊 Notebook 與 additional figures script 的歷史輸出路徑仍是 figures 根目錄，原碼及 Notebook saved outputs 保留；不要為了整理而直接重跑。未來重現需先另指定未使用的 run 目錄並保存設定，不能覆寫本資料夾。
- 本次沒有新增模型或產生新的科學結果；僅提供歸檔與說明。

## 解讀限制與新版

這些是 team-season 描述性關聯，並非 per-game 預測；Figure 9 的 AUC 0.812 為 In-sample，不代表泛化能力。Salary shares coverage 不完整，position shares 是人數而非上場時間，residual efficiency 不是 causal efficiency。

老師回饋後新增球隊標籤與位置排序的版本見 [proposal_feedback_20261128_v2](../proposal_feedback_20261128_v2/README.md)。完整研究解釋見 [完整研究報告](../../RESEARCH_REPORT.md)。
