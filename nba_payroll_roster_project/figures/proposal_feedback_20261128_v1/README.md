# Proposal 回饋圖表 v1：首輪預覽

## 做了什麼、怎麼做

讀取 [team-season baseline](../../data/processed/team_season_complete_analysis.csv)，保留四季 120 個點，在 payroll、roster-share、salary-share scatter plots 標出固定的 2021-22 球隊示例；Figure 2 改為 Guard／Forward share 降冪的兩張橫向 stacked bars。未訓練模型，也未重新 fit regression lines。

## 內容

- 5 張 PNG：Figure 1、Figure 2 的兩種排序、Figure 3、Figure 4。
- 排序後的 CSV 與 [discussion_examples_2021_22.csv](./discussion_examples_2021_22.csv)：可追溯圖上的數字。
- [per_game_audit.json](./per_game_audit.json)：4,770 場比賽的基本一致性檢查。
- [manifest.json](./manifest.json)：當時的 interpreter、Git 狀態、inputs／outputs SHA-256、程式 hash 與設定。

## 如何重現及後續修改

原命令是在 ASML_2026 根目錄執行 `.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project\make_proposal_feedback_figures.py --run-id proposal_feedback_20261128_v1`。該目錄已存在，腳本會拒絕覆寫；重現時必須換新的 run ID。

目前程式已改為只輸出 PNG 並自動建立結果 README；因此不會逐位元重現歷史 v1。v1 原始碼未另存快照，其 hash 保留在 manifest，不能只憑現行腳本宣稱完全重現 v1。建議使用 [v2](../proposal_feedback_20261128_v2/README.md)。

## 限制與封存

資料是 team-season，不是 per-game 模型結果；球隊案例是事後挑選的解說例子，不是因果證據。Position shares 為人數比例，salary shares coverage 尚不完整；game-level as-of availability 尚未驗證。

整理時僅移動舊 SVG 至 [legacy_svg/v1](../../docs/archive/legacy_svg/proposal_feedback_20261128_v1/)，未刪除原檔；PNG／CSV／JSON 內容不變。manifest 內 SVG 的舊相對位置透過 [搬移紀錄](../../docs/reorganization_20261128.json) 對照。
