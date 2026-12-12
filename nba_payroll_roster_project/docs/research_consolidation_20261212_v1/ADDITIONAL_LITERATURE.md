# Additional Literature — Preserved Reading Scope

Original seven references are now explicitly verified in [Seven References](SEVEN_REFERENCES_VERIFICATION.md); the earlier missing-list statement is superseded.

## Salary Dispersion, Superstars and Financial Structure

### Simmons & Berri — Mixing the Princes and the Paupers

[2010 Lancaster working paper 2010/041](https://www.lancaster.ac.uk/media/lancaster-university/content-assets/documents/lums/economics/working-papers/PayPerformance.pdf)，Rob Simmons與David Berri。閱讀範圍：Abstract、Introduction及先前已記錄的方法討論選段；不是全文通讀。

- 方法：NBA1990–2008觀察資料，將Pay Dispersion區分expected及conditional部分，討論球隊／球員績效與1996制度變動。
- 發現：Abstract指出expected dispersion與較佳績效相連，conditional inequality關係較弱。
- 本研究關係：支持區分「球星與角色球員薪資差」及無法由績效解釋的差異；本研究Top-k/HHI/Gini沒有估計這種結構分解，不能拿其結論證明本研究lagged predictive value或causal effect。

### Kim, Oh, Andrew & Zheng (2020)

[Pay dispersion and team performance in the National Basketball Association](https://researchportal.northumbria.ac.uk/en/publications/pay-dispersion-and-team-performance-in-the-national-basketball-as/)，International Journal of Applied Sports Sciences32(1):1–14，[DOI](https://doi.org/10.24985/ijass.2020.32.1.1)。**僅讀作者機構Abstract與書目，未取得全文實作。**

- 方法：1995–96至2017–18共23季，以Gini衡量pay dispersion，依上場時間等條件使用四種樣本模型。
- 發現：Abstract中全隊樣本為正向關係，但高上場時間球員樣本為負向關係。
- 本研究關係：分母與納入球員集合會改變結論；因此本研究保留known-cohort、actual minute分母及Unknown限制。不從其摘要推論某Gini數值必然最佳，也不移植顯著性或未讀Hyperparameters。

### Pradhan & Leshchinskii (2025)

[Violating the salary cap: exploring performance gains in the National Basketball Association](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2025.1625458/full)，Frontiers in Sports and Active Living7:1625458，DOI10.3389/fspor.2025.1625458。已讀Abstract、資料／模型及結果討論選段。

- 方法：2011–12至2023–24，Spotrac tax資料與Basketball-Reference表現，team/season random-effects mixed models，控制market size及roster average age；全樣本390 team-seasons。
- 發現：部分敏感度模型呈現較高勝率或進攻表現關聯；結果依outlier／縮短賽季排除而異。
- 本研究關係：其luxury-tax/cap分類與本研究annual reference subtotal口徑不同，也不是lagged F0 incremental-loss比較。不可將「超salary cap」一概說等同「觸及luxury-tax threshold」或直接套其係數。

### Papadaki & Tsagris (2020 preprint)

[Estimating NBA players salary share according to their performance on court: A machine learning approach](https://arxiv.org/abs/2007.14694)，arXiv2007.14694v3，Ioanna Papadaki與Michail Tsagris。**只讀Abstract／書目。**

- 方法：2017–2019球員資料，以績效／經驗／出賽等變數，feature selection後用Random Forest預測salary share，並作external evaluation。
- 發現：作者報告salary-share預測可行，未從Abstract取得可直接對照本研究的固定split Loss。
- 本研究關係：其Target是薪資，本研究Target是下一季勝率／home win，方向相反；不能因其RF表現佳便推論RF必優於本研究OLS/LDA。

## NBA / ESPN Analytics Context

- [NBA.com: 2025 Continuity Rankings](https://www.nba.com/news/2025-continuity-rankings)，John Schuhmann：留隊分鐘描述；不是本研究較早兩季historical-retention代理或其效果驗證。
- [ESPN NBA Insiders: Power Rankings, Jan1 2025](https://africa.espn.com/nba/story/_/id/43240590/nba-power-rankings-30-teams-new-year)：先前已記錄傷病／輪替背景選段；本次再次存取遭JS驗證頁。這是編輯分析，不是共同樣本機率benchmark。
- [ESPN Basketball Power Index](https://www.espn.com/nba/bpi)：**本次官方頁遭JS驗證，未取得完整方法、historical scores或逐場預測。** 搜尋可見非官方鏡像但不採為官方證據、不繞過限制，也不捏造BPI Accuracy。保留為外部系統入口，不能完成本資料共同樣本benchmark。
- [NBA Official Injury Report](https://www.nba.com/players/injury-report)及22筆歷史官方PDF核對見既有證據 (local archived source)。這是injury-source verification，不是NBA官方替本模型背書。

## Machine Learning and Probability Evaluation

### Horvat, Job, Logozar & Livada (2023)

[A Data-Driven Machine Learning Algorithm for Predicting the Outcomes of NBA Games](https://www.mdpi.com/2073-8994/15/4/798)，Symmetry15(4):798，DOI10.3390/sym15040798。已讀Abstract及Sections2.5/3/5選段。

- 方法：2013–14至2017–18共6567場，歷史efficiency及optimal time window／moving evaluation；評估後的比賽逐場加入historical training pool。
- 發現：作者報告overall accuracy65.9%±3.0%，不同window/split差異明顯。
- 本研究關係：與本研究shifted recent-form均重視過去比賽，但其更新規則、包含賽事集合及資料年代不同；不能把該±值當本研究CI，也不能將其賽後efficiency「estimated outcome」約92%的表格當賽前prediction結果。

### Ouyang et al. (2024)

[Integration of machine learning XGBoost and SHAP models for NBA game outcome prediction and quantitative analysis methodology](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0307478)，PLOS ONE，DOI10.1371/journal.pone.0307478。已讀研究流程及3/4節選段。

- 方法：first-two-quarter、first-three-quarter與full-game technical indicators；Bayesian/grid tuning、ten-fold比較、XGBoost/SHAP解釋。
- 發現：作者的該protocol下XGBoost整體優於其比較模型。
- 本研究關係：in-game或post-game horizon，不是T−60 pre-game；full-game statistics對本任務是未來資訊。不跨protocol Accuracy排名，也不把SHAP視因果影響。

### Yeh, Rice & Dubin (2020 preprint)

[Evaluating real-time probabilistic forecasts with application to National Basketball Association outcome prediction](https://arxiv.org/abs/2010.00781)。**只讀Abstract／書目。**

- 方法：continuously updated win probabilities、calibration surface、模擬與ESPN live forecasts相對skill評估。
- 發現：Abstract報告ESPN比naive models佳，但未顯著勝過含relative strength及當場score difference的簡單Logistic模型。
- 本研究關係：支持分開看Calibration與probability loss、避免複雜即佳假設；其live-game資料與檢定不直接適用本研究30隊／重複team-games，不能移植顯著性。

### Rios, Han, Baimagambetov & Polatidis (2025 preprint)

[Long-Sequence LSTM Modeling for NBA Game Outcome Prediction Using a Novel Multi-Season Dataset](https://arxiv.org/abs/2512.08591)。**只讀Abstract／書目，未核全文split或程式。**

- 方法：2004–05至2024–25長期dataset、9840-game sequence LSTM，與Logistic/RF/MLP/CNN比較。
- 發現：Abstract報告Accuracy72.35%、AUC76.13%；這是作者reported result，未在本地重現。
- 本研究關係：更多歷史與不同features/validation，不可與本研究T60 matched1218場之Accuracy65%左右直接判優。缺少全文protocol核對即標Unknown，不補想像的測試年份或調參方式。

## Synthesis

文獻並不支持單一「高集中必然好／必然壞」定律。球員集合、minutes、Target與時間規則均會改變所估計關係。本研究特色是同OLS/LDA、共同樣本、chronological lag與有限F0+block增量；結果偏向實際position minutes與賽前status的增量，而不是Top-k金額本身。這是探索性實證，不是文獻確認的因果機制。

AI協助文獻搜尋與選段整理；作者Abstract的reported claims與本研究實際測量分開，不把搜尋摘要當全文閱讀。
