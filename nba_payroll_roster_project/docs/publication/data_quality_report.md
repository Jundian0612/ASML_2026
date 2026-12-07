# Data Quality Report

| season | teams | players | unknown_salary | minimum_team_salary_coverage | primary_teams | sensitivity90_teams | complete_case_teams |
|---|---|---|---|---|---|---|---|
| 2020-21 | 30 | 503 | 1 | 0.9411764705882353 | 30 | 30 | 29 |
| 2021-22 | 30 | 506 | 2 | 0.9411764705882353 | 30 | 30 | 28 |
| 2022-23 | 30 | 508 | 0 | 1.0 | 30 | 30 | 30 |
| 2023-24 | 30 | 532 | 1 | 0.9444444444444444 | 30 | 30 | 29 |
| 2024-25 | 30 | 534 | 74 | 0.7777777777777778 | 29 | 1 | 0 |

薪資列 coverage：96.98%；Position coverage：100.00%；NBA Player ID coverage：100%。這些分母是 A 的 final roster，不是全季所有曾出賽／領薪的人。

已檢查：player-season、team-season、game_id 唯一；30 隊 × 5 季；72／82 場及總勝負對帳；一場一列、主客結果相反；6,000 場只含 002 Regular Season，排除其他前綴；位置金額／share 與同口徑分母對帳，含 Unknown 後總和為 1；合併以 many-to-one／one-to-one 驗證，不將薪資乘開。2024-25 有 5 場雙方都標客隊的中立場，改用 A 已發布 schedule 的官方主客 designation；沒有任意指定。neutral_site 僅 2024-25 由該 schedule 完整確認，其他年度留 Unknown，不推定為 False。

缺少薪資的 player_salary 維持空白。team_payroll 是已知列小計；只要有未知薪資，team_payroll_complete_case 與 salary_missing_amount 留空，不宣稱完整。各位置另有 unknown_salary_weight；沒有 unknown position 並不代表沒有薪資缺漏。Known-position share 是已知薪資內的份額，不是完整真實 Payroll 份額。

salary_missingness_scenarios.csv 提供三種純假設情境：每個未知球員的薪資等於同季已知名單薪資的 P10／P50／P90，計算總額與位置 share 可能變動。不是原資料補值、不是實際金額、不是上下界／信賴區間，也不直接當模型 features。未知值仍留空。

D 的實際 season team-game sums 已記於來源評估，不能因檔名含完整季便信任勝率。A 首次試取錯誤檔名（多了 regular_season）收到 object-store 403，改用供應者程式明列的正確檔名後成功；不是繞過存取控制。B 的 401／403 保留且未重試。

本輪不要求任何舊薪資驗證率，不使用先前 salary-validation 通過／失敗標記過濾新薪資，也不逐人核對來源。限制包括薪資 basis 未明、Two-Way／Dead Cap 未獨立提供、姓名連結可有誤差、季末名單不等於逐場陣容、未知薪資金額無法從筆數推知。


Publication note: this historical dataset document precedes the lagged prediction protocol. Same-season eligibility advice is not the final prediction inclusion rule. Raw and integrated rows are not redistributed.
