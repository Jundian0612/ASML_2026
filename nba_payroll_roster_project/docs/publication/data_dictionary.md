# Data Dictionary

| field | definition |
|---|---|
| season | NBA season label; end-year table convention is explicit |
| season_end_year | 2021 means 2020-21 |
| player_id | NBA ID provided by A; string, no synthetic number |
| player_name | A historical roster name |
| team_id | NBA franchise ID from A; string |
| team_name | Historical full name from A game logs |
| player_salary | C_published_annual_salary_reference_not_verified_base_cap_or_cash; USD, missing stays blank |
| position_raw | A historical CommonTeamRoster POSITION |
| team_payroll | observed_historical_final_roster_annual_salary_reference_sum; USD known-value subtotal, not full economic payroll |
| winning_percentage | Regular-season wins / games reconstructed from A game logs |
| payroll_ratio | Observed reference sum / same-season league mean observed reference sum |
| salary_cap_ratio | Observed annual salary reference sum / existing same-season salary_cap; not official cap charge ratio |
| game_id | 10-digit NBA identifier; only 002 prefix included |
| game_date | NBA game date as published, first ISO date component |
| home_team | A home-designated team name |
| away_team | A away-designated team name |
| home_win | 1 if home points > away points; target only |
| home_points | Outcome audit only; forbidden predictor |
| away_points | Outcome audit only; forbidden predictor |
| salary_player_coverage | Known salary players / final-roster players, not monetary coverage |
| unknown_salary_count | Number of roster players with no uniquely joinable salary |
| unknown_salary | True if player_salary missing |
| complete_payroll_known | True only when all sampled roster salaries known; does not include all financial obligations |
| team_payroll_complete_case | Null when any sampled salary missing; otherwise same subtotal |
| salary_missing_amount | Unknown if any salary missing; known zero only when no missing players |
| eligible_primary | Coverage >= .80 and position coverage >= .95; both teams required for a game |
| eligible_sensitivity_90 | Coverage >= .90 and position coverage >= .95 |
| eligible_sensitivity_complete | No unknown salary or position in sampled team roster |
| dead_cap_status | Not provided; never infer zero dead cap |
| two_way_status | Not provided; no automatic classification |

## 系列欄位

- guard／forward／center／unknown_position_weight：每球員位置權重，合計 1；PG／SG 為 Guard，SF／PF 為 Forward。混合大類平均分配。
- *_salary：同一 final-roster cohort 內已知 player_salary × position weight 的總和；未知球員未補 0。無已知符合者的 0 是結構性已知小計，另報未知權重。
- *_salary_share：上述金額／team_payroll，表示已知薪資配置；*_roster_proportion：全體 unique final-roster players 的位置權重占比。
- home_*／away_*：連到同季球隊特徵；*_difference＝home−away。分析單位仍是一場一列。
- salary_source_row_number／salary_source_player_name：C CSV 原始行與原名；salary_join_method 記錄 unique normalized／documented alias／unmatched。
- roster_fetched_at：A 供應者取得快照時間，不是賽前可得日期。asof_pregame_available=False。
- home_assignment_source：一般由 A game-log matchup，5 場例外由同一供應者現成 schedule 的官方 designation；不等於實際主場優勢。neutral_site 僅 2024-25 有 schedule 佐證，其他年度留空。
- analysis_type：完整年度／季末配置的回溯性關聯；不得宣稱當日可用薪資、Actual Cash Paid 或完整合約責任。

完整欄名清單另見 column_inventory.json；SHA-256、來源固定 Git tree、下載日期／狀態及套件版本見 dataset_manifest.json 與原始 download_log.json。


Publication note: this historical dataset document precedes the lagged prediction protocol. Same-season eligibility advice is not the final prediction inclusion rule. Raw and integrated rows are not redistributed.
