# NBA 圖表與結果

## 這裡做了什麼

所有圖片依用途／版本分資料夾，根目錄僅保留本索引。每個結果資料夾附 README，說明目的、方法、版本差異、重現方式及限制。

## Baseline

- [baseline_team_season](./baseline_team_season/README.md)：原 Figure 1–9，僅搬移位置，PNG 內容與檔名不變。

- [分析 Notebook](../nba_payroll_roster_analysis.ipynb)：Figure 1–4、6、8、9，資料為 2020-21 至 2023-24 的 120 team-season。
- [make_additional_figures.py](../make_additional_figures.py)：Figure 5 payroll-only residual efficiency、Figure 7 跨季 payroll／win percentage。
- 本機封存的 `team_season_complete_analysis.csv`：圖表資料來源。
- Figure 9 的 AUC 0.812 是 In-sample team-season Logistic Regression，並非 per-game 泛化結果。
- [test_path.png](diagnostics_legacy/test_path.png) 僅為舊路徑測試，不列入研究結論。

上述舊程式仍保留原來寫入 figures 根目錄的歷史路徑，也可能覆寫 baseline CSV。此處僅記錄建立方法，**不要為了整理資料夾重跑**；未來重現需先指定全新的 run 目錄。測試圖片另見 [diagnostics_legacy](./diagnostics_legacy/README.md)。

## 老師回饋版本

- [proposal_feedback_20261128_v1](./proposal_feedback_20261128_v1/README.md)：首輪預覽，保留歷史版本。
- [proposal_feedback_20261128_v2](./proposal_feedback_20261128_v2/README.md)：建議使用版本，改善百分比精度、legend 位置及程式 docstring。

## 2026-11-28 資料夾整理

PNG、CSV、audit 與 manifest 內容不變；舊 SVG 移至 [文件封存區](../docs/archive/legacy_svg/)。舊 manifest 內的 SVG 檔名仍反映產生當下的位置，查驗時以 [路徑搬移紀錄](../docs/reorganization_20261128.json) 對照，不改寫歷史 manifest。後續繪圖只輸出 PNG。

以上為歷史 EDA；後續正式模型已完成，見 [完整研究報告](../RESEARCH_REPORT.md)。

## 2026-11-29 舊 PNG 整理

九張 baseline PNG 移入 baseline_team_season，test_path.png 移入 diagnostics_legacy；兩個資料夾均補上 README。全部十張圖片 SHA-256 核對不變，未重跑分析。

舊路徑查驗順序：先查 [2026-11-28 搬移紀錄](../docs/reorganization_20261128.json)（文件與 SVG），再查 [公開圖片路徑與 SHA-256](../docs/publication/historical_figure_locations.csv)（baseline 與測試 PNG）。歷史 manifest 內容維持原樣。
