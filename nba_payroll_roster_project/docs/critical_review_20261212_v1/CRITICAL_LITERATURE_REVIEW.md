# Critical Literature Review

## Scope and Evidence Policy

本文件是已完成研究的批判性方法比較，不是新增模型或實驗。檢查日：2026-12-12。原七篇書目沿用 [DOI Verification](../research_consolidation_20261212_v1/SEVEN_REFERENCES_VERIFICATION.md)，補讀僅限既有參考來源；沒有新增研究 dataset、下載教材或重訓。

每篇均使用14項欄位。**Author-stated** 僅指實際讀到的作者自述；**Our appraisal** 是依本研究目的提出的方法評論；**Unknown／未確認** 表示閱讀證據不足，絕不代表原作者沒做。Abstract／選段不冒充全文精讀。來源連結不代表授予再散布權。

比較先固定：Target、分析單位、features、prediction cutoff、資料年代、cohort、model-update protocol、evaluation metric。問題不同不是原文獻缺點；跨資料集 Accuracy 不是公平排名。相同模型不同 block 的共同樣本差，才比較接近 Feature Effect；不同 family／不同參數／不同 cohort 差不能全歸因於 features。

本研究原正式主模型仍為 Linear Regression/F7 與 LDA/F7。後續 Top-k／HHI／Gini／minutes／T−60 均為 **Post-test Exploratory Extension**。未證明首創性、因果性或真實部署能力。

## Original Seven References and Important Additional Studies

## R1. Katayama & Nuch (2011) — A game-level analysis of salary dispersion and team performance in the national basketball association

[Primary Source](https://doi.org/10.1080/00036840802600335)

**Reading Scope:** 出版社索引 Abstract 片段；本次出版社頁仍無法存取；未讀全文。2011 為卷期年，online 2009 並存。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 比較薪資分散與 NBA 球隊單場表現，並改變球員納入集合。 |
| 2. Dataset and Sample Size | NBA game-level；精確賽季、有效比賽數及各模型 N 未由可讀片段確認，不以聯盟場數推算。 |
| 3. Feature Definitions | 三種 dispersion 指標；當場 active、出賽超過球隊一半比賽的 regular/occasional、全部球員集合。三種指標的完整公式未確認。 |
| 4. Statistical Methods / Models | 以不同 cohort 研究 salary dispersion／performance；完整控制變數及估計式未核實，不補寫特定 estimator。 |
| 5. Prediction Horizon | Game-level 關係；片段不足以證明 salary snapshot 在賽前可得，不能直接稱可部署預測。 |
| 6. Validation Protocol | Temporal holdout、tuning、外部測試均 Unknown；Unknown 不等於作者沒有做。 |
| 7. Evaluation Metrics | 完整 loss、係數與 uncertainty 未取得。 |
| 8. Main Findings | 已確認研究採不同球員集合；效果方向及顯著性不從二手摘要移植。 |
| 9. Strengths | 不同 cohort 的設計直接面對 roster salary 不等於當場投入資源的 measurement 問題。 |
| 10. Weaknesses and Limitations | **Author-stated:** 未讀限制段，不能歸因給作者。**Our appraisal:** cohort 不同可能估不同 estimand；不能用其 association 證明 lagged incremental prediction。 |
| 11. Comparison with Our Study | 本研究 final-roster known-salary cohort 與其 active-game cohort 不同；我們未完整重建每場在隊／合約期間。 |
| 12. What Our Study Addresses | 以同 OLS/LDA 的 F0 加單一 block、共同樣本 loss 檢驗增量，保留負結果。不是重做或否定其研究。 |
| 13. What Their Study Does Better | 直接區分參賽／常用／全名單，有助診斷被薪資彙總掩蓋的 cohort effect；我們沒有同等完整 cohort 比較。 |
| 14. Remaining Research Gaps | 將可追溯 game-date membership、cohort 與時間外評估結合；全文不足處仍待核實，這是本次證據缺口而非已證明的原研究缺陷。 |

## R2. Mukherjee et al. (2019; online 2018) — Prior shared success predicts victory in team competitions

[Primary Source](https://www.kellogg.northwestern.edu/faculty/uzzi/htm/papers/Prior-Team-Skill-NHB-2018.pdf)

**Reading Scope:** 作者全文可取得；已讀 Abstract、Methods、結果與 Discussion 限制選段及 Reporting Summary，不宣稱逐頁全文精讀。DOI 10.1038/s41562-018-0460-y。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 評估隊友過去共同成功是否提供超出個人技能的競賽資訊。 |
| 2. Dataset and Sample Size | 跨 NBA、EPL、MLB、IPL、Dota2；Reporting Summary NBA 15,382 matches／1,800 players，屬資料庫總量而非單一 holdout N。NBA 過去 2002–03..2012–13 建構 2013–14 所需歷史。 |
| 3. Feature Definitions | Pairwise prior successful interactions 與個人 skill controls；不是單純留隊率，也不是僅計共同出賽次數。 |
| 4. Statistical Methods / Models | 關係／個人技能模型、勝負 Logit 與模型適配比較；不把 BIC 當成外部 Log Loss。 |
| 5. Prediction Horizon | 以過去成功預測後續競賽；actual participant-based 特徵與可部署的事前名單是不同問題。 |
| 6. Validation Protocol | 歷史與評估季有時間建構；已讀段落未完整核對每項模型是否獨立訓練／holdout／調參，故不宣稱與我們 freeze protocol 等價。 |
| 7. Evaluation Metrics | 勝率 odds、模型係數／適配比較；未取得本研究可共同樣本比較的逐場機率 loss。 |
| 8. Main Findings | 作者報告 prior shared success 提供超出個人技能的資訊；不能將該報告變成我們 retention 特徵已獲支持。 |
| 9. Strengths | Relational construct 與多類競賽資料，比單純 payroll／roster count 更接近球員間協作。 |
| 10. Weaknesses and Limitations | **Author-stated:** Discussion 指宏觀互動無法刻畫傳球等細節，資料不足以量化微觀正向互動。**Our appraisal:** 觀察資料及 selection 仍不直接識別因果，顯著係數亦非我們的共同樣本預測改善。 |
| 11. Comparison with Our Study | 我們的 historical retained-minutes ratio 是不同 construct；其探索 loss 未改善不反駁 pairwise shared success。 |
| 12. What Our Study Addresses | 清楚分開預測損失、時間可得性與共同 F0；但沒有補足其 pairwise relational measurement。 |
| 13. What Their Study Does Better | 更長歷史、多運動、個人技能與隊友關係；本研究不含 pairwise success，也無 player-quality-weighted availability。 |
| 14. Remaining Research Gaps | 可得歷史 roster 下建立 pairwise success，再作事前凍結的多季共同樣本測試；本輪僅指出缺口，不實作新特徵。 |

## R3. Horvat et al. (2023) — A Data-Driven Machine Learning Algorithm for Predicting the Outcomes of NBA Games

[Primary Source](https://www.mdpi.com/2073-8994/15/4/798)

**Reading Scope:** Open-access 全文；已讀資料、預測模型、結果與 Section 6 選段。DOI 10.3390/sym15040798。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 用歷史效率指標及時間窗預測單場結果。 |
| 2. Dataset and Sample Size | 2013–14..2017–18，共 6,567 場；賽事納入與本研究 Regular Season 不同，不假定完全同類。 |
| 3. Feature Definitions | 歷史 team efficiency、對手比較及 optimal time window；須區分當場實際效率與以過去估計的效率。 |
| 4. Statistical Methods / Models | 自訂 efficiency-based 預測及多種比較方法；不是我們固定 OLS/LDA 加薪資 block。 |
| 5. Prediction Horizon | Next game；另有當場效率解釋 outcome 的結果，兩者 horizon 不同。 |
| 6. Validation Protocol | 不同季別分段與 windows；已評估比賽加入後續 history。不能把這種更新一概等同固定 estimator，也不假定其每一步都重調參。 |
| 7. Evaluation Metrics | 主要 reported Accuracy；約 66% 整體預測，最佳單一安排約 78%。92% 為當場效率 outcome estimation，不作賽前 benchmark。 |
| 8. Main Findings | 表現依 window／training arrangement 改變，不以最高一格代表所有情境。 |
| 9. Strengths | Basketball-specific efficiency 與明確歷史窗口，較只有年度薪資更貼近近期競技資訊。 |
| 10. Weaknesses and Limitations | **Author-stated:** Section 6 指 OTW、稀少對戰歷史、指標係數及 reward points 尚可改善。**Our appraisal:** 多種 arrangements 的最高值可能樂觀；本次未完成其選窗 nesting 稽核，不斷言已有 leakage。 |
| 11. Comparison with Our Study | 我們也更新 shifted recent history，但正式 Test 模型／校準／threshold 不更新；兩者不能按 Accuracy 排名。 |
| 12. What Our Study Addresses | 用 freeze、共同 F0 和 proper probability loss 區分 financial feature effect；不宣稱這能取代其效率工程。 |
| 13. What Their Study Does Better | 更細的效率特徵、窗口與不同歷史安排；本研究僅固定 5/10-game summaries，未系統評估 adaptation。 |
| 14. Remaining Research Gaps | 未來可事前固定 rolling-origin 更新／選窗規則，並做 probability assessment；不是現在追加搜尋。 |

## R4. Sarlis et al. (2021) — A Data Science approach analysing the Impact of Injuries on Basketball Player and Team Performance

[Primary Source](https://thenbsca.com/media/A-data-science-approach-analyzing-the-impact-of-injuries-on-basketball-player-and-team-performance.pdf)

**Reading Scope:** 原文 PDF 可取得；已讀 Abstract、資料／分析及 Section 6.2 選段。DOI 10.1016/j.is.2021.101750。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 研究傷病類型、缺賽及球員／球隊表現的歷史關係。 |
| 2. Dataset and Sample Size | 2010..March 2020；11,225 missed-game records，其中 8,667 injury/pathology、2,558 other；不是 11,225 個獨立傷病或測試比賽。 |
| 3. Feature Definitions | Injury categories、missed games、performance indicators；不是 timestamped T−60 status snapshot。 |
| 4. Statistical Methods / Models | 描述性、Pearson／multivariate 關聯及加權指標；文獻回顧提到 ML 不代表全部演算法已作其正式預測實驗。 |
| 5. Prediction Horizon | 歷史傷病與表現分析；不作已驗證的 T−60 home-win probability forecast。 |
| 6. Validation Protocol | 已讀分析不是本研究 train/validation/test matched loss；完整獨立預測 split 不作推測。 |
| 7. Evaluation Metrics | 傷病分布與 performance 關聯；未有共同樣本可搬用的 T−60 Log Loss。 |
| 8. Main Findings | 作者報告類別差異及弱整體關係；不解讀為受傷會提高表現或已識別因果。 |
| 9. Strengths | 長期傷病分類與球員／球隊兩層健康分析，比我們僅 status counts 更完整。 |
| 10. Weaknesses and Limitations | **Author-stated:** Section 6.2 指傷病預測不確定，提出 ontology 及 biometric 等方向。**Our appraisal:** realized missed games 對 T−60 任務屬未來資訊；這是任務適用性，不是其歷史分析犯錯。 |
| 11. Comparison with Our Study | 我們以 report time≤tipoff−60min 選每隊最新報告，分開 Out／Doubtful／Questionable；未知及未提交不等於健康。 |
| 12. What Our Study Addresses | 共同樣本、固定 LDA/F0、事前 cutoff 的 incremental loss；延伸已看過 Test，仍為 exploratory。 |
| 13. What Their Study Does Better | 傷病原因、長期類型與健康分析深度；本研究未建立醫學 taxonomy／severity／recovery model。 |
| 14. Remaining Research Gaps | 可驗證的 report completeness、game-date roster 與 player-quality weighting 仍缺；本研究完整 salary-weighted availability 為 NA。 |

## R5. Hastie, Tibshirani & Friedman (2009) — The Elements of Statistical Learning, Second Edition

[Primary Source](https://link.springer.com/book/10.1007/978-0-387-84858-7)

**Reading Scope:** 官方書目及先前已記錄 Ch.2/3/4/7/9/10/12/13/15/16 選讀；不是全書通讀，不再散布教材。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 統一 Statistical Learning、Prediction、Model Assessment 的理論架構。 |
| 2. Dataset and Sample Size | 教科書，多種範例；NBA 單一 sample size 不適用。 |
| 3. Feature Definitions | 一般 predictors／responses、loss／risk、basis expansion；非 NBA salary 定義來源。 |
| 4. Statistical Methods / Models | 線性／正則化、LDA/QDA、KNN、trees、SVM、bagging／RF／boosting。 |
| 5. Prediction Horizon | 一般 supervised learning；具體時序 horizon 必須由本研究定義。 |
| 6. Validation Protocol | Model assessment 與 selection 概念；不能以教材中的一般 CV 取代本研究時間切分。 |
| 7. Evaluation Metrics | Prediction error／classification losses 等；不提供本研究 empirical score。 |
| 8. Main Findings | 不同 complexity 存在 bias–variance 取捨；不是 ensemble 一定勝或 linear 一定勝。 |
| 9. Strengths | 共同的 risk 與模型比較語言，避免把套件名稱當研究方法。 |
| 10. Weaknesses and Limitations | **Author-stated:** 本文不聲稱已核對全書所有限制論述。**Our appraisal:** 理論公式各有條件，不能把一般 iid 推論不加調整套用 team-dependent observations。 |
| 11. Comparison with Our Study | 已運用 squared/log losses、regularization、temporal assessment；A sample60限制複雜度。 |
| 12. What Our Study Addresses | 將理論落實在兩個 NBA targets 與凍結 F0–F7；這是應用，不是理論創新。 |
| 13. What Their Study Does Better | 理論範圍、推導與方法廣度遠超本研究；我們沒有完整估計 sampling variance 或泛化風險。 |
| 14. Remaining Research Gaps | 多季外部評估、穩定度及 dependence-aware uncertainty；本次不新增實驗。 |

## R6. Gneiting & Raftery (2007) — Strictly Proper Scoring Rules, Prediction, and Estimation

[Primary Source](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

**Reading Scope:** 作者全文可得；已讀 Abstract、proper-score 定義與 quadratic-score 選段，未逐一驗證所有定理。DOI 10.1198/016214506000001437。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 建立鼓勵誠實發布機率分布的 scoring-rule 理論。 |
| 2. Dataset and Sample Size | 理論與機率預報例子；不是 NBA dataset，NBA N 不適用。 |
| 3. Feature Definitions | 真實分布 F、發布分布 G、scoring rule S；不是固定 salary／injury predictors。 |
| 4. Statistical Methods / Models | Strict propriety、logarithmic／quadratic scores 及分布預報評估。 |
| 5. Prediction Horizon | 適用各 probability forecast horizon；本研究另定 next-game cutoff。 |
| 6. Validation Protocol | 理論期望比較；不等於有限一季中 score 差自動顯著。 |
| 7. Evaluation Metrics | Proper scores；本研究採 negative log score 與 binary Brier loss，統一越低越好。 |
| 8. Main Findings | 在期望上，真實分布對 strictly proper score 最優；不是 finite sample 每次都可恢復真值。 |
| 9. Strengths | 可評估 probability quality，補足 Accuracy／AUC 不處理數值機率品質的限制。 |
| 10. Weaknesses and Limitations | **Author-stated:** 未將未讀部分的限制歸給作者。**Our appraisal:** 使用 proper loss 不會自動給出 calibration、因果識別或 team-dependent inference。 |
| 11. Comparison with Our Study | 用 Validation Log Loss 選 B，另報 Brier／AUC／reliability；不把 AUC 等同 calibration。 |
| 12. What Our Study Addresses | 有明確資料／cutoff 的實作案例；只是應用 scoring 理論。 |
| 13. What Their Study Does Better | 處理完整 predictive distribution／interval scores 的廣度；本研究 A 只有 point forecasts。 |
| 14. Remaining Research Gaps | 有依賴性的 uncertainty、calibration inference 及 distributional regression 未充分實現。 |

## R7. Tashman (2000) — Out-of-sample tests of forecasting accuracy: an analysis and review

[Primary Source](https://www.researchgate.net/publication/223319987_Out-of-sample_tests_of_forecasting_accuracy_An_analysis_and_review)

**Reading Scope:** 作者頁原文可得；Abstract、fixed/rolling origins 與 updating/recalibration 選段，非逐頁精讀。DOI 10.1016/S0169-2070(00)00065-0。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 比較 forecasting evaluation 的設計與適用條件。 |
| 2. Dataset and Sample Size | 方法分析／回顧與例子；沒有單一 NBA N。 |
| 3. Feature Definitions | Forecast origin、estimation window、update／recalibration；非特定 basketball feature。 |
| 4. Statistical Methods / Models | Fixed-origin、rolling-origin、視窗與多時段比較。 |
| 5. Prediction Horizon | Time-series future forecasts；須明確哪個時間點發預測。 |
| 6. Validation Protocol | 討論多個 origins／test periods；不是要求所有 forecasting 必須無條件重 fit。 |
| 7. Evaluation Metrics | Out-of-sample forecast accuracy 與設計；本研究 RMSE／Log Loss 依 target 另定。 |
| 8. Main Findings | Evaluation origin／window／parameter updating 會影響可推廣性，不能忽略。 |
| 9. Strengths | 明確區分新資訊更新與參數重新估計，對 rolling pre-game history 特別重要。 |
| 10. Weaknesses and Limitations | **Author-stated:** 本次已讀選段不足以列出作者所有自述限制。**Our appraisal:** 一次 season holdout 無法代表所有 future regimes；這是對本研究的適用性評論。 |
| 11. Comparison with Our Study | B 固定模型但輸入隨已完成比賽更新；A 季際 lag；兩者都不是本輪重 fit 的 rolling-origin series。 |
| 12. What Our Study Addresses | 清楚記錄 fixed estimators、freeze／refit／Test 職責與動態 inputs。 |
| 13. What Their Study Does Better | 對多 origins／視窗／競賽評估的系統性分析；本研究僅一個正式 Test season。 |
| 14. Remaining Research Gaps | 事前規劃多季 rolling evaluation；舊 Test 已曝光不能用重複分析製造獨立驗證。 |

## A1. Kim, Oh, Andrew & Zheng (2020) — Pay dispersion and team performance in the National Basketball Association

[Primary Source](https://researchportal.northumbria.ac.uk/en/publications/pay-dispersion-and-team-performance-in-the-national-basketball-as/)

**Reading Scope:** 作者機構 Abstract／書目；全文連結雖列於頁面，本次未讀全文。DOI 10.24985/ijass.2020.32.1.1。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 檢查不同 playing-time cohort 的薪資分散與球隊表現。 |
| 2. Dataset and Sample Size | 1995–96..2017–18 共23季、NBA球隊薪資；各模型有效 N／缺失刪除數未由 Abstract 確認。 |
| 3. Feature Definitions | Gini 及四種依上場時間區分的模型；精確 cohort thresholds 未讀，不自行填寫。 |
| 4. Statistical Methods / Models | Pay-dispersion／performance 分析；完整 estimator／controls 未核。 |
| 5. Prediction Horizon | 薪資與表現的研究；不能只憑 Abstract 認定具 next-season holdout。 |
| 6. Validation Protocol | Temporal split／tuning／external test Unknown。 |
| 7. Evaluation Metrics | Abstract 報關係方向；未取得可比 RMSE／Log Loss。 |
| 8. Main Findings | Abstract：全隊與較高分鐘 cohort 的關係方向不同；不搬用未取得的係數／p-values。 |
| 9. Strengths | 直接展示 cohort definition 對薪資分散解釋的重要性，且歷史長。 |
| 10. Weaknesses and Limitations | **Author-stated:** 未讀限制段。**Our appraisal:** 需分開 allocation、minutes cohort 與 lagged prediction；不能說其問不同問題就是缺陷。 |
| 11. Comparison with Our Study | 我們沒有重做其四種 minutes-restricted Gini；position-minute share 也不等於該 cohort 設計。 |
| 12. What Our Study Addresses | 補充同模型共同 F0 的樣本外增量比較與 salary-known denominator 註記。 |
| 13. What Their Study Does Better | 長期資料及 playing-time cohort 比較比我們完整；不能以本研究 Gini 小增量推翻其研究。 |
| 14. Remaining Research Gaps | 先明確 cohort／minutes／salary 口徑，再比較跨季 stability；全文方法仍為未核實證據缺口。 |

## A2. Ouyang et al. (2024) — Integration of machine learning XGBoost and SHAP models for NBA game outcome prediction and quantitative analysis methodology

[Primary Source](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0307478)

**Reading Scope:** Open-access 全文；本次補讀 Sections4.1/4.2/7，先前已讀研究流程／部分結果。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 在比賽不同階段分析 outcome 與技術指標。 |
| 2. Dataset and Sample Size | 2020–21..2022–23，清理後3,710 valid data points（Section4.1.1）；不直接認為皆 Regular Season。 |
| 3. Feature Definitions | 前2節、前3節與全場技術統計差值；含命中率、籃板、失誤等。 |
| 4. Statistical Methods / Models | XGBoost、多模型比較、Bayesian/grid search、SHAP。 |
| 5. Prediction Horizon | Halftime／third-quarter end 與 post-game；不是 T−60 pre-game。 |
| 6. Validation Protocol | 報告 ten-fold comparison；已讀段落不足以證明 folds 按 season／team 分組或 tuning nested，保持未確認。 |
| 7. Evaluation Metrics | Accuracy、Precision、Recall、F1、AUC；不同 horizon 不按 headline score 與我們排名。 |
| 8. Main Findings | 作者報 XGBoost 在其 protocol 有整體優勢；不推成任何 NBA 任務都最佳。 |
| 9. Strengths | 分階段與可視化解釋比僅報單一 score 豐富。 |
| 10. Weaknesses and Limitations | **Author-stated:** Section7 指目前僅 technical indicators，未含 tactics／injuries 等。**Our appraisal:** SHAP 是模型歸因非因果；改變輸入得到反事實預測，不能單獨證明改戰術必能贏。 |
| 11. Comparison with Our Study | 本研究拒用當場 box score 預測賽前結果；不是否定其合法的 in-game 任務。 |
| 12. What Our Study Addresses | 明確 pre-game cutoff／annual lag、baseline 增量、proper probability loss。 |
| 13. What Their Study Does Better | In-game resolution、technical signals 與 SHAP case interpretation；我們沒有即時序列或同場外部 head-to-head。 |
| 14. Remaining Research Gaps | 若要公平比較須共同 games／cutoff／splits，並核實 preprocessing／tuning 的 fold 邊界；本輪不新增 benchmark。 |

## A3. Rios, Han, Baimagambetov & Polatidis (2025 preprint) — Long-Sequence LSTM Modeling for NBA Game Outcome Prediction Using a Novel Multi-Season Dataset

[Primary Source](https://arxiv.org/abs/2512.08591)

**Reading Scope:** 只讀 arXiv v1 Abstract／書目；未讀全文 split／程式，未獨立重現。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 用長序列模型捕捉跨季球隊動態。 |
| 2. Dataset and Sample Size | 資料年代2004–05..2024–25；9,840 games 為 Abstract 宣稱的序列長度（八季），不是已確認的全部資料量或 Test N。 |
| 3. Feature Definitions | Long temporal sequence；精確欄位、缺失處理及 prediction-time availability 未核實。 |
| 4. Statistical Methods / Models | LSTM 與 Logistic／RF／MLP／CNN 比較。 |
| 5. Prediction Horizon | Game outcome；具體 prediction cutoff 未由 Abstract 確認。 |
| 6. Validation Protocol | Split、tuning、overlapping windows、temporal embargo 等 Unknown，不指控其已發生 leakage。 |
| 7. Evaluation Metrics | 作者 reported Accuracy72.35%、AUC0.7613；非本地驗證。 |
| 8. Main Findings | 在作者 Abstract 比較中 long-sequence model 較佳；不與我們65%左右直接排名。 |
| 9. Strengths | 長歷史與 sequence modeling 的潛力超過短期摘要特徵。 |
| 10. Weaknesses and Limitations | **Author-stated:** Abstract 指出領域有 concept drift／context 問題；不是本次已讀其自我限制段。**Our appraisal:** 長 context 不保證有效獨立 N 更大，需核實窗口與時序評估。 |
| 11. Comparison with Our Study | 我們僅60筆 A Training／短期 B summaries，無同等長序列與神經模型；兩者資源與任務設定不同。 |
| 12. What Our Study Addresses | 明示 F0 incremental value、formal／post-test 分界與凍結的 probability protocol。不能說其未做，僅 Abstract 未證實。 |
| 13. What Their Study Does Better | 資料年限、時序表示及 deep/traditional comparisons 比我們廣。 |
| 14. Remaining Research Gaps | 全文資料版本、時間切分與共同樣本機率比較；未知處不當成其缺點的已證事實。 |

## A4. Simmons & Berri (2010 working paper) — Mixing the princes and the paupers: Pay and performance in the National Basketball Association

[Primary Source](https://www.lancaster.ac.uk/media/lancaster-university/content-assets/documents/lums/economics/working-papers/PayPerformance.pdf)

**Reading Scope:** Lancaster Working Paper2010/041；Abstract／Introduction及已記錄方法選段，不混用未查證的期刊版本。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 區分薪資差異的可解釋及條件成分與表現關係。 |
| 2. Dataset and Sample Size | NBA1990–2008；精確各模型有效 N 本次未核。 |
| 3. Feature Definitions | Expected／conditional pay dispersion；不是無條件 Top-k／HHI 即可取代。 |
| 4. Statistical Methods / Models | 薪資分解、team／individual performance 觀察分析與制度變動。 |
| 5. Prediction Horizon | 關係與機制分析，不是我們 lagged home-win forecast。 |
| 6. Validation Protocol | 本次未核實獨立 temporal predictive holdout；不將經濟模型分析硬等同 ML scoring。 |
| 7. Evaluation Metrics | Performance associations；未取得共同 RMSE／Log Loss。 |
| 8. Main Findings | Abstract 報 expected dispersion 正向、conditional component 關係弱。 |
| 9. Strengths | 把薪資差異背後的人才結構與剩餘差異分開，比純 concentration 更有經濟意涵。 |
| 10. Weaknesses and Limitations | **Author-stated:** 未讀完整限制段。**Our appraisal:** 分解依賴薪資模型，residual 不自動等於不公平或外生處置。 |
| 11. Comparison with Our Study | 我們只觀測 reference-salary shares，未估 expected／conditional inequality；不能據本研究負結果否定其分解。 |
| 12. What Our Study Addresses | 增量預測而非機制估計、共同 F0 與兩個 targets。 |
| 13. What Their Study Does Better | 較長資料及經濟構念分解；我們不解釋薪資決定機制。 |
| 14. Remaining Research Gaps | 在可得歷史資料上凍結分解再作多季預測；觀察性 endogeneity 仍須別的方法，不是加 ML 即解決。 |

## A5. Pradhan & Leshchinskii (2025) — Violating the salary cap: exploring performance gains in the National Basketball Association

[Primary Source](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2025.1625458/full)

**Reading Scope:** Abstract、資料／mixed-model／敏感度結果選段；DOI10.3389/fspor.2025.1625458。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 研究球隊財務門檻與表現關聯。 |
| 2. Dataset and Sample Size | 2011–12..2023–24，390 team-seasons；Spotrac／Basketball-Reference。 |
| 3. Feature Definitions | Tax-related estimates、market size、roster age 等；tax threshold 與 salary cap 不同。 |
| 4. Statistical Methods / Models | Team／season random-effects mixed models 及敏感度安排。 |
| 5. Prediction Horizon | Team-season financial／performance association，不是我們下一季 forecast loss。 |
| 6. Validation Protocol | 已讀為 mixed models／sensitivity，沒有本研究 freeze Test 的同等證據，不臆測其沒有任何 validation。 |
| 7. Evaluation Metrics | Model coefficients／performance associations；非共同樣本 probability metrics。 |
| 8. Main Findings | 部分模型有正向關係，依排除條件而異。 |
| 9. Strengths | 財務制度與較多 team-seasons，模型處理重複 team／season 結構。 |
| 10. Weaknesses and Limitations | **Author-stated:** 本次不從未完整讀取的限制段轉述。**Our appraisal:** random effects 不自動清除內生性；預算與 roster quality 同時選擇仍需識別。 |
| 11. Comparison with Our Study | 我們 known annual final-roster subtotal 不是其 tax／cap 會計口徑，不可代入其係數。 |
| 12. What Our Study Addresses | Explicit incremental prediction 對照而非稅額機制估計。 |
| 13. What Their Study Does Better | Repeated-team modeling 與制度財務口徑；我們沒有完整 tax ledger 或 mixed-effect forecasting。 |
| 14. Remaining Research Gaps | 一致會計口徑、依賴性與真正未見賽季預測；不把不同研究目標判成品質缺陷。 |

## A6. Papadaki & Tsagris (2020 preprint) — Estimating NBA players salary share according to their performance on court: A machine learning approach

[Primary Source](https://arxiv.org/abs/2007.14694)

**Reading Scope:** arXiv v3 Abstract／書目；未讀完整特徵選擇／split／程式。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 由場上表現預測球員 salary share。 |
| 2. Dataset and Sample Size | 2017–2019三期；有效 player N 未由 Abstract 確認。 |
| 3. Feature Definitions | 經驗、出賽等績效與 salary/team-payroll share target。 |
| 4. Statistical Methods / Models | Feature selection 與 non-linear RF。 |
| 5. Prediction Horizon | 預測薪資，與本研究以薪資預測表現方向相反；精確資料可得 cutoff 未核。 |
| 6. Validation Protocol | Abstract 聲稱 external evaluation；年份及 preprocessing fit scope 未核。 |
| 7. Evaluation Metrics | Salary prediction quality；未取得可與本研究直接對照的 score。 |
| 8. Main Findings | 作者報可行的 salary predictions；不進一步移植其模型排名。 |
| 9. Strengths | 關注相對薪資與非線性績效訊號，有 external-evaluation 意識。 |
| 10. Weaknesses and Limitations | **Author-stated:** 未讀限制段。**Our appraisal:** 能由表現預測薪資不代表薪資會在 F0 以外預測未來勝負。 |
| 11. Comparison with Our Study | 共同使用 shares，但 response、unit 與 horizon 均不同。 |
| 12. What Our Study Addresses | 補充反向問題的時間外增量檢驗，而非以此評斷其研究優劣。 |
| 13. What Their Study Does Better | Salary determination／player-level nonlinear modeling 不是本研究已完成的工作。 |
| 14. Remaining Research Gaps | 同一資料／時間點才可比較雙向問題；不能從相關方向推導因果。 |

## A7. Yeh, Rice & Dubin (2020 preprint) — Evaluating real-time probabilistic forecasts with application to National Basketball Association outcome prediction

[Primary Source](https://arxiv.org/abs/2010.00781)

**Reading Scope:** 只讀 Abstract／書目；沒有逐一核其檢定假設、資料季數與樣本數。

| Evaluation Item | Critical Evaluation |
|---|---|
| 1. Research Objective | 評估 continuously updated home-win probabilities 的 calibration 與 relative skill。 |
| 2. Dataset and Sample Size | 模擬與 ESPN live forecasts；Abstract 未列實際 games N／季數。 |
| 3. Feature Definitions | Live probabilities、relative strength、當場 score difference。 |
| 4. Statistical Methods / Models | Calibration surface、relative-skill inference、Logistic comparator。 |
| 5. Prediction Horizon | In-game continuous forecast，不是固定 T−60。 |
| 6. Validation Protocol | 模擬＋ESPN應用；確切估計／評估 split 及 dependence assumptions 本次未核。 |
| 7. Evaluation Metrics | Probability calibration／skill comparison；不是單一 Accuracy。 |
| 8. Main Findings | Abstract 未顯示 ESPN 顯著勝過其簡單 live Logistic comparator；不移植該檢定到本研究。 |
| 9. Strengths | 把 forecasting probability 與 statistical inference 明確結合。 |
| 10. Weaknesses and Limitations | **Author-stated:** 未讀完整限制段。**Our appraisal:** live horizon 與 team dependence 不同，不能直接搬其 CI 或顯著性。 |
| 11. Comparison with Our Study | 我們有 Log Loss／Brier 及分箱 reliability，但無相同深度的 continuous-time skill inference。 |
| 12. What Our Study Addresses | Financial／position／availability block 的 pre-game 增量問題。 |
| 13. What Their Study Does Better | Calibration surfaces 與統計比較方法比我們的描述性 bins 更完整。 |
| 14. Remaining Research Gaps | 適合依賴資料且事前規劃的 probability uncertainty；同 games／cutoff 外部預測仍欠缺。 |

## Cross-study Synthesis

### Salary Dispersion Is Not One Construct

Katayama／Kim 的 cohort 問題、Simmons／Berri 的 expected-versus-conditional 分解與我們 known-roster Gini/HHI 是不同 estimands。對已知薪資集合 $K$，我們用 $q_i=s_i/\sum_{j\in K}s_j$、$HHI=\sum q_i^2$；它不含未知薪資、也不直接測公平感、球員能力或當場可用資源。Position HHI 與 position total salary share 亦不同。不能把全隊 Gini 的正向／負向相關直接搬到高分鐘 cohort 或下一季 forecast。

本研究2023–24同季 HHI Spearman0.625490，2024–25為−0.008693；這個變動及 lagged loss 不穩定只支持「本資料沒有穩定增量證據」，不支持「所有情境薪資分散均無效」。

### Retention Is Not Shared Success

Retained minutes 只表示舊球員分鐘被新名單保留的比例；pairwise prior success 描述隊友過去共同成功的關係。人數／分鐘不包含哪對隊友一起贏、也不控制全部 skill。Retention 探索結果不佳不能否定 Mukherjee；我們尚未實作其 relational signal。使用 actual participants 可改善構念，卻仍需證明事前 lineup 可得。

### Horizon Defines a Legitimate Benchmark

Horvat 的歷史效率窗口、Ouyang 的前2/3節統計、Rios 的長序列與本研究年度 lag／T−60 不能互換。In-game 有合法新增訊號；同一資料若拿來聲稱 T−60，才構成 temporal mismatch。這不是把其他任務本身稱為 leakage。SHAP 亦只是所估模型的 attribution，不能把調整輸入後的預測翻轉當作 intervention 已奏效。

### Injuries: Historical Burden versus Forecast-time Status

Sarlis 的傷病分類與實際缺賽對健康分析有價值，但不是 report timestamp gate。T−60 為 report_time≤scheduled_tipoff−60min，每場每隊選最新合格報告，保留 Out／Doubtful／Questionable 分離；Unknown、未列示、Not Yet Submitted 不算 Available。其改善只在有有效報告的共同樣本上測到，不證明報告完整或 salary-weighted availability 已完成。

## Contributions, Counterweights and Remaining Gaps

| Research Characteristic | What Is Actually Supported | Counterweight / Remaining Limitation |
|---|---|---|
| Incremental Predictive Value | 同 OLS/LDA、共同 F0 的 block 比較，保留負面結果 | 非所有 family/F 都固定相同 hyperparameters；不能把差異全歸 features |
| Dual Prediction Tasks | Next-season WP 與 pre-game home win | A30支測試隊、B重複同隊觀測；不是兩套完全獨立證據 |
| Position-specific Concentration | 位置內 HHI 與總體／位置 salary share 分開 | 高相關、salary-known cohort；未證明相對文獻首創 |
| Temporal Evaluation | 一季 lag、shifted game histories、freeze→refit→Test | 只有一個正式 Test 季，historical publication vintage 未驗證 |
| Matched Baseline | 同樣本 loss delta，retention／injury 另用各自 baseline | 缺報告樣本選擇、cohort異質仍存在；不能跨樣本排名 |
| Probability Evaluation | Log Loss、Brier、AUC、threshold及分箱診斷 | ECE依bin、未作完整 dependent calibration inference |
| T−60 Information | 固定 cutoff、時間區與 status語義、共同樣本 | 部分報告列示，不保證全 roster；未完整 game-date membership |
| Transparency | 原主模型不換、外部40個primary loss吻合但39/40全metrics | 外部來源再散布／clean-clone replay有限；全部extension均post-test |

**Data limits:** 五季、78筆 Unknown Salary（74在2024–25）、salary為 final-roster reference subtotal 不是 cash／cap／dead cap；缺失不填0。測試年度74個薪資缺漏不等於全部都進入該年度 lagged predictors，需按source season解釋。2024–25精確同季minutes缺少來源保留NA。

**Method limits:** repeated team／dyadic dependence、單一正式test季、多模型選擇樂觀、未驗證歷史實際發布版本、沒有完整當場在隊期間、沒有 player-quality-weighted availability、沒有 pairwise shared success、沒有同場同cutoff外部benchmark。上述不是藉由 Random Split、大幅增加模型或移植別篇 Accuracy 即能解決。

**Future Work (not executed):** 事前規劃真正未見賽季／rolling origins，記錄 publication vintages；若有合法資料再建立 game-date membership、quality-weighted injury 與 pairwise success；對 team/time dependence 設計適當 uncertainty。優先修補可得性與驗證，而非保證複雜模型能逆轉負結果。本輪不啟動其中任何工作。

## Context Sources, Not Comparable Models

[NBA Continuity Rankings](https://www.nba.com/news/2025-continuity-rankings)作留隊概念背景，不是本研究效果驗證。[NBA Official Injury Report](https://www.nba.com/players/injury-report)作來源核對，不代表官方背書本模型。[ESPN Power Rankings](https://africa.espn.com/nba/story/_/id/43240590/nba-power-rankings-30-teams-new-year)是編輯文章。[BPI](https://www.espn.com/nba/bpi)未取得共同歷史逐場預測／完整可稽核方法，不編造比較。沒有同cutoff、同樣本、同預測檔就不算 head-to-head benchmark。

## Evidence and Navigation

- [Research Comparison Matrix](RESEARCH_COMPARISON_MATRIX.md)：逐篇對照與非對稱優缺點。
- [Model Strengths and Limitations](MODEL_STRENGTHS_AND_LIMITATIONS.md)：所有正式模型、凍結參數與實際分數。
- [Complete Regression](../research_consolidation_20261212_v1/complete_regression_results.csv)／[Complete Classification](../research_consolidation_20261212_v1/complete_classification_results.csv)：151／197列，不混合不同cohort排名。
- [Review Manifest](review_manifest.json)：文件修訂、來源hash與未變動科學檔驗證；舊seal是舊版本快照，不能拿舊文字hash宣稱新文件未改。

AI協助來源選段整理、數值核對與文件撰寫；評論是明示的方法評估，不以AI產生文字代替未取得的原論文內容。未新增結果、未重訓、未 Commit／Push。
