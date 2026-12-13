# External Model Comparison

所有外部數字是作者reported results，除nba_followup本地重播以外均未在此資料重現。不以跨資料集Accuracy排序。

| Study / System | Dataset / Features | Prediction Horizon | Validation Protocol | Metrics / Finding | Comparability |
|---|---|---|---|---|---|
| Original frozen NBA study | Five seasons; lagged salary/roster and shifted performance | Next-season WP; sequential pre-game win | Train21–22/22–23, Val23–24, Test24–25; frozen before Test | Main Linear/F7 RMSE0.134273; LDA/F7 LL0.628417 | Formal original result, unchanged |
| Current single-block extension | Same annual/game cohorts; F0+one block | Lagged annual / pre-game | Fixed OLS/LDA, two fixed evaluation years, no search | 2025 minutes RMSE0.126639 / LL0.623876 | Post-test exploratory; not new confirmatory Test |
| Original external injury | NBA Data Parquet, global-latest T0, Out-or-Doubtful/Q counts | Strictly before tipoff, not fixed T60 | 2024 Train2422/Eval1195; 2025 Train3617/Eval1219 | LL0.616945490 /0.620504595;4/4 model rows reproduced | Only compare against own matched F0; partial listings not complete team availability |
| New T60 | hoopR-derived official rows, latest per team; separate Out/Doubtful/Q | ≤scheduled tipoff−60min | 2024 Train2419/Eval1198;2025 Train3617/Eval1218 | LL0.618340 /0.622088 | Cannot subtract from original external LL as if common sample |
| [Horvat et al.2023](https://www.mdpi.com/2073-8994/15/4/798) | 6567 games2013–14..2017–18; efficiency history/windows | Next game; rolling update | Season segmentation and optimal windows; evaluated games subsequently added to history | Author overallAccuracy65.9%±3.0% | Not same cohort, period, update mechanism or loss; no claim superior/inferior |
| [Ouyang et al.2024](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0307478) | Quarter/full-game technical statistics | In-game / post-game | Ten-fold tuned comparison | XGBoost best under their protocol | Contains information forbidden at our T60; not a fair pre-game benchmark |
| [Yeh et al.2020](https://arxiv.org/abs/2010.00781) | ESPN live probability, evolving score/relative strength | Continuously updated live game | Abstract describes simulation, calibration and relative-skill tests; full protocol not read | No significant skill improvement vs simple live Logit in abstract | Different horizon and dependency tests; not portable evidence of our significance |
| [Rios et al.2025](https://arxiv.org/abs/2512.08591) | 2004–05..2024–25; long sequences | Game outcomes; exact cutoff not verified from abstract | Full split/tuning not audited; Abstract only | ReportedAccuracy72.35%, AUC0.7613 | More data/different inputs; no direct head-to-head conclusion |
| [Papadaki & Tsagris](https://arxiv.org/abs/2007.14694) | Player performance/experience, RF | Salary share target | Abstract says external evaluation; exact split not inspected | Salary prediction, not game win | Opposite target direction |
| [ESPN BPI](https://www.espn.com/nba/bpi) | Official page currently inaccessible behind JS verification | Exact accessible methodological evidence not obtained this run | No common historical prediction file | NA | Do not fabricate benchmark or use unofficial mirror as official evidence |

詳細已讀範圍、薪資dispersion研究、NBA/ESPN背景與完整來源見[Literature Review](ADDITIONAL_LITERATURE.md)。本地外部40組為40/40 primary Loss、39/40 full-reported-metric rows吻合；一個Retention AUC差異保留，不描述為全部數字完全一致。

## Documentation Amendment (2026-12-12)

Linear/F7 Test RMSE 的文字誤植已依正式CSV修正為0.13427348713386175（顯示六位0.134273），未改實驗結果。新增 [Critical Literature Review](../critical_review_20261212_v1/CRITICAL_LITERATURE_REVIEW.md)、[Comparison Matrix](../critical_review_20261212_v1/RESEARCH_COMPARISON_MATRIX.md)及[Model Review](../critical_review_20261212_v1/MODEL_STRENGTHS_AND_LIMITATIONS.md)。其餘外部數字仍屬作者reported、不同horizon／cohort不可直接排名。
