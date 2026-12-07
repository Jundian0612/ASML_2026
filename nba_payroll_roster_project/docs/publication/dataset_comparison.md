# Existing Dataset Comparison

實際下載與讀取後比較；B 未能下載，不從網站描述臆測品質。

| dataset | actual_read | target_player_rows | team_seasons | games | player_id_coverage | position_coverage | salary_coverage |
|---|---|---|---|---|---|---|---|
| A prepared JSON | True | 2583.0 | 150.0 | 6000.0 | 1.0 | 1.0 | not available |
| B Kaggle/Hugging Face | False | not available | not available | not available | not available | not available | not available |
| C Kaggle merged = GitHub merged | True | 2474.0 | 150.0 | 0.0 | 0.0 | 1.0 | 1.0 |
| C GitHub annual salary supplement | True | 2934.0 | not available | not available | 0.0 | 0.0 | 1.0 |
| D HoopViz | True | 2487.0 | 150.0 | 5928.0 | 1.0 | 1.0 | 0.9662243667068757 |

完整 missing、duplicate、transfer、Dead Cap、Two-Way、license、選擇理由見 dataset_comparison.csv。

A：實際使用已發布 JSON roster／game logs，不安裝 Parquet 套件；沒有讀取 A 的 bbref_salaries Parquet，也沒有採用其薪資。B：Kaggle 403／HF 401，停止該 dataset，不繞過。

C：Kaggle merged CSV 與固定 commit 的 GitHub merged CSV SHA-256 相同；不是兩份獨立證據。Merged C 有 Year／Team／Pos／Salary，但缺 Player ID、Game ID，且只是統計與薪資交集；其 100% salary completeness 是條件式樣本完整，不代表全球員 coverage。GitHub salary-only 補充檔較大，以其作唯一薪資來源。

D：實際資料的部分目標賽季比賽數不足，player-season 沒 team_id，team salary 定義為 average；因此不直接用其勝率或薪資總額。A、D 無 repository-wide 資料授權，不能把公開存取當成任意再散布許可。C Kaggle metadata 標 CC0，但 GitHub supplement 未另列獨立授權；此為本地課程研究版本，未公開上傳。

來源：[A](https://github.com/llimllib/nba_data/)、[A dictionary](https://github.com/llimllib/nba_data/blob/main/docs/DATA_DICTIONARY.md)、[B Kaggle](https://www.kaggle.com/datasets/mrbridge/nba-salary-cap-contracts-2016-2026)、[B HF](https://huggingface.co/datasets/Mr-Bridge/nba-salary-cap-contracts-2016-2026)、[C Kaggle](https://www.kaggle.com/datasets/ratin21/nba-player-stats-and-salaries-2000-2025)、[C GitHub](https://github.com/edwinjeon/NBA-Salary-Prediction)、[D](https://github.com/com-480-data-visualization/HoopViz/tree/main/data)。


Publication note: this historical dataset document precedes the lagged prediction protocol. Same-season eligibility advice is not the final prediction inclusion rule. Raw and integrated rows are not redistributed.
