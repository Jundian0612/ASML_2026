# Proposal 回饋圖表 v2：建議使用版本

## 做了什麼、怎麼做

使用 [team-season baseline](../../data/processed/team_season_complete_analysis.csv) 的四季 120 筆資料。Figure 1、3、4 保留全部點、以 season 著色，標示 GSW、OKC、PHX、BOS、DEN 的 2021-22 點；Figure 2 另提供 Guard／Forward share 降冪排序，僅在比例相同時按隊名排序。

粗體球隊與圖內百分比用於講解；球員人數比例不等同上場時間或五人陣容。未重新 fit 任何模型，原 Figure 1–9 與 Notebook 結果不變。

## 相對 v1 做了什麼修改

- 百分比從整數改為小數一位。
- Figure 2 legend 與標題分開，改善可讀性。
- 修正 Windows 命令在程式 docstring 中的 escape warning。

## 產出

- [Figure 1](./figure_1_payroll_annotated.png)：payroll scatter plot。
- [Figure 2 Guard](./figure_2_sorted_guard_pct.png)、[Figure 2 Forward](./figure_2_sorted_forward_pct.png)：位置組成排序。
- [Figure 3](./figure_3_positions_annotated.png)、[Figure 4](./figure_4_salary_shares_annotated.png)：位置與薪資 shares scatter plots。
- 兩份排序 CSV 與 [球隊案例 CSV](./discussion_examples_2021_22.csv)。
- [per_game_audit.json](./per_game_audit.json)：比賽數、勝場、標籤與 A/B features 對回 baseline；不是完整來源或 temporal leakage audit。
- [manifest.json](./manifest.json)：建立當時的版本、Git 狀態、參數及 hashes。

## 如何重現

從 ASML_2026 根目錄執行 `.\.venv-nba\Scripts\python.exe -B nba_payroll_roster_project\make_proposal_feedback_figures.py --run-id NEW_UNIQUE_RUN_ID`。使用新的 run ID；舊目錄不能覆寫。單一 CPU worker，沒有模型訓練或隨機運算。

目前程式另已改為 PNG-only 與自動附 README，與建立 v2 時的 source hash 不同；歷史 manifest 保留原紀錄，不偽稱完全逐位元重現。v2 原始碼未另存快照，只有當時 hash。

## 已知限制與本次整理

這些仍是 team-season EDA；per-game 資料已有 4,770 場，但正式單場模型尚未完成。整季特徵的時間可用性與 salary-position coverage 尚待稽核；案例不構成因果證據。

2026-11-28 整理僅新增說明並將 SVG 移到 [legacy_svg/v2](../../docs/archive/legacy_svg/proposal_feedback_20261128_v2/)，PNG／CSV／JSON 內容不變；舊 manifest 的 SVG 路徑用 [搬移紀錄](../../docs/reorganization_20261128.json) 對照。後續圖片只輸出 PNG。
