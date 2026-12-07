# ASML Course Integration

| Week | Course Topic | Mathematical Concept | Research Application | Corresponding Experiment | ESLII Chapter |
|---|---|---|---|---|---|
| 1 | Supervised learning / data | Function estimation | Define targets and analysis units | A / B | 2 |
| 2a | Function class / loss / risk | Expected prediction error | Prespecify losses, model classes and disclosure | A / B | 2 / 7 |
| 2b | Global versus local / KNN | Linear fit and neighborhoods | Compare linear models with KNN; respect sequential data | A / B | 2 / 3 / 13 |
| 3 | Regression / regularization | SSE, L1/L2, rank deficiency | OLS/Ridge/Lasso and G/F composition | A; preprocessing in B | 3 |
| 4 | Statistical decision theory | Conditional risk / conditional mean | Derive squared-loss optimal rule; distinguish risk from observed loss | A / B | 2.4 / 7 |
| 5 | Bayes / Gaussian classification | Posterior / shared versus class covariance | LDA/QDA working assumptions | B | 2 / 4 |
| 6 | Categorical encoding / disclosure | Identifiability and representation | Binary target, IDs not predictors; no new one-hot needed | B; workflow in A | 4 |
| 7 | Question-data-EDA-model / KNN | Local estimation and dimension | Feasible dataset and scaled KNN | A / B | 2 / 7 / 13 |
| 8 | Elementary machines | Logistic likelihood / discriminants / partitions | Logistic, LDA/QDA, CART | A / B | 4 / 9 |
| 9 | Separating hyperplane / SVM | Margin / C / kernel | Linear and RBF SVM; chronological calibration is study-specific | B | 4.5 / 12 |
| 10-11 | Scores, probabilities, ROC | TPR/FPR, ranking versus calibration | Log Loss selection, ROC/AUC and calibration diagnosis | B | 4 / 7 |
| 12-13 | Ensemble combination | Averaging / additive boosting | RF and XGBoost; actual RF regression uses all split features | A / B | 10 / 15 / 16 |

## Official Article Links and Reading Boundaries



已讀 About、三頁 Posts 索引及實際文章正文。URL 由文章連結發現，不猜 /w1/；Week 2 有 a／b，Week 10–11、12–13 為合併文章。沒有宣稱看過全部投影片、影片或延伸文獻。

| 週次 | 實際文章 | 已讀正文主題 | ESL 章節 | 本研究用途 |
|---|---|---|---|---|
| Week 1 | [Week 1a. SML Why, What and How (in AI Time/Hype)](https://chtsao.gitlab.io/asml26/posts/w01a/) | Supervised learning、data／metadata、prediction 與研究工作流程 | 2 | 預測任務／資料與模型分開 |
| Week 2a | [Week 2a. SML: A very short intro](https://chtsao.gitlab.io/asml26/posts/w02a/) | 函數類別、loss／risk、AI usage disclosure | 2,7 | 事前宣告目標與候選模型 |
| Week 2b | [Week 2b. Prelude to SML: On ESLII Intro](https://chtsao.gitlab.io/asml26/posts/w02b/) | Regression vs KNN、global vs local、time-sequential data | 2,3,13 | LR／KNN 比較；時間序列不能直接假設 iid |
| Week 3 | [Week 3. Stat Regression. A closer look](https://chtsao.gitlab.io/asml26/posts/w03/) | Regression、MSE、regularization、multicollinearity | 3,7 | Linear／Ridge／Lasso；控制 A 的小樣本複雜度 |
| Week 4 | [Week 4. Statistical Decision Theory](https://chtsao.gitlab.io/asml26/posts/w04/) | Decision theory、EPE、Bayes risk、conditional expectation | 2 §2.4; 10 | 平方損失對應 conditional mean，0–1 loss 對應 posterior argmax |
| Week 5 | [Week 5. Optimal (Bayes) Machine/Learning Method](https://chtsao.gitlab.io/asml26/posts/w05/) | Bayes theorem、optimal prediction、FDA／LDA／QDA | 2,4 | 真實 posterior 不可直接取得；由估計器近似 |
| Week 6 | [Week 6. Encoding of Categoricals](https://chtsao.gitlab.io/asml26/posts/w06/) | Categorical encoding、one-hot、複雜度／可解釋性；AI disclosure | 4 §§4.1–4.2 | binary target、training-only transformations，保留資料定義 |
| Week 7 | [Week 7. Project and Data](https://chtsao.gitlab.io/asml26/posts/w07/) | 問題－資料－EDA－模型迭代、KNN與維度災難 | 2,7,13 | 先做可行性／不改追完美薪資資料庫 |
| Week 8 | [Week 8. Elementary Machines](https://chtsao.gitlab.io/asml26/posts/w08/) | Logistic、LDA／QDA、CART 與 pruning | 4; 9 §9.2 | Elementary machines、loss＋complexity；實驗比較 |
| Week 9 | [Week 9. Separating hyperplane and SVM](https://chtsao.gitlab.io/asml26/posts/w09/) | Separating hyperplane、SVM；明列 ESL 4.5／12.1–12.4 | 4 §4.5;12 | SVM margin／C／kernel；機率校準另參考官方文件 |
| Week 10–11 | [Week 10-11.  Scores to prob; ROC, AUC and pAUC](https://chtsao.gitlab.io/asml26/posts/w10/) | Scores→probability、posterior、ROC／AUC／threshold | 4,7 | 以 log loss 選模，ROC／confusion matrix 另作評估 |
| Week 12–13（本輪對應 Week 12） | [Week 12-13. Ensemble Learning](https://chtsao.gitlab.io/asml26/posts/w12/) | Ensemble、base learners／combination、XGBoost 相關連結 | 10,15,16 | RF／boosting；課文提及 XGBoost 不等於已讀其連結全部內容 |


Only the recorded article bodies and selected ESLII sections were consulted; this does not claim reading every video, slide deck, book chapter or the full XGBoost paper. References are linked, not redistributed.
