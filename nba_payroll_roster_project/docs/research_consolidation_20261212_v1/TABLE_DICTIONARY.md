# Results Table Dictionary

RMSE, MAE, R_squared for Regression; Log_Loss, Accuracy, ROC_AUC, Brier_Score, Precision, Recall, F1_score for Classification. Every baseline metric has a baseline_ prefix. Relative improvement uses the primary loss only: (baseline - extended)/baseline; negative means worse. Metrics are fractions, not percentage-formatted strings. R_squared is based on the evaluation target mean, not Training mean.

Original formal rows use frozen published aggregates, not a new fit. Extension missing metrics are recomputed only from saved actual/prediction pairs. R2 was not previously tabulated for all extension models; computing it is not retraining. Rows record model, hyperparameters, evaluation year, n_training/n_evaluation, formulas, EDA/statistical/ML status, research positioning, limits and actual source path. Source paths are relative to the NBA project root; individual-row files are local-only and are not redistributed.

Same-family feature sets can have different frozen hyperparameters; same_hyperparameters flags that difference. Do not interpret every loss delta as a pure feature effect or rank different cohorts together. T60/T0/retention/complete-salary scopes have separate matched baselines. Baseline self-comparison is zero, not evidence of improvement. Unreliable salary-weighted point features remain NA/not fitted.
