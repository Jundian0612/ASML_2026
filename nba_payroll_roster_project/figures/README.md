# NBA 圖表與結果

## 這裡做了什麼

根目錄保留原 Figure 1–9 baseline PNG，不搬動其檔名，避免既有程式路徑失效。每個新版結果資料夾附自己的 README，交代目的、方法、差異與重現方式。

## Baseline

- [分析 Notebook](../nba_payroll_roster_analysis.ipynb)：Figure 1–4、6、8、9，資料為 2020-21 至 2023-24 的 120 team-season。
- [make_additional_figures.py](../make_additional_figures.py)：Figure 5 payroll-only residual efficiency、Figure 7 跨季 payroll／win percentage。
- [完整 baseline CSV](../data/processed/team_season_complete_analysis.csv)：圖表資料來源。
- Figure 9 的 AUC 0.812 是 In-sample team-season Logistic Regression，並非 per-game 泛化結果。
- [test_path.png](./test_path.png) 僅為舊路徑測試，不列入研究結論。

上述程式可能覆寫原圖或 baseline；此處僅記錄建立方法，**不要為了整理資料夾重跑**。

## 老師回饋版本

- [proposal_feedback_20261128_v1](./proposal_feedback_20261128_v1/README.md)：首輪預覽，保留歷史版本。
- [proposal_feedback_20261128_v2](./proposal_feedback_20261128_v2/README.md)：建議使用版本，改善百分比精度、legend 位置及程式 docstring。

## 2026-11-28 資料夾整理

PNG、CSV、audit 與 manifest 內容不變；舊 SVG 移至 [文件封存區](../docs/archive/legacy_svg/)。舊 manifest 內的 SVG 檔名仍反映產生當下的位置，查驗時以 [路徑搬移紀錄](../docs/reorganization_20261128.json) 對照，不改寫歷史 manifest。後續繪圖只輸出 PNG。

研究解讀、tax definitions 及 per-game 尚未完成的項目見 [研究狀態](../docs/RESEARCH_STATUS.md)。
