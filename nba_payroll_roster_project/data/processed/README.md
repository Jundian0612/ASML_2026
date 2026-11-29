# 處理後資料：內容與建立方法

此資料夾保存 baseline 結果，本次整理未修改任何 CSV。研究文件集中於 [docs](../../docs/README.md)，本檔隨資料保留，以便理解產出。

## 做了什麼、怎麼做

- [team_season_analysis.csv](./team_season_analysis.csv) 與 [team_season_complete_analysis.csv](./team_season_complete_analysis.csv)：2020-21 至 2023-24，30 隊 × 4 季，共 120 筆。由 [Notebook](../../nba_payroll_roster_analysis.ipynb) 清理薪資與位置資料，再以 season／team 合併 standings、payroll、cap、position shares。
- [nba_per_game_classification.csv](./nba_per_game_classification.csv)：由 [collect_per_game_data.py](../../collect_per_game_data.py) 整理四季例行賽，共 4,770 場，排除 2023-24 NBA Cup championship；依字母序建立 team_A／team_B、A_home、A_win、兩隊 season features 及 A-minus-B differences。

建立方法的說明不是重跑授權：現有 collection／Notebook 會寫入固定檔名，不應直接重跑覆蓋 baseline；後續新資料應寫入獨立 run 目錄。

## 驗證與限制

已驗證的基本 per-game 一致性見 [audit](../../figures/proposal_feedback_20261128_v2/per_game_audit.json)。Salary shares coverage 不完整；一列一場不代表整季特徵在比賽當時已知。比分不能作賽前 predictors，正式模型及 Out-of-sample Evaluation 尚未完成。

來源說明見 [DATA_SOURCES.md](../../docs/DATA_SOURCES.md)，研究進度及定義見 [RESEARCH_STATUS.md](../../docs/RESEARCH_STATUS.md)。
