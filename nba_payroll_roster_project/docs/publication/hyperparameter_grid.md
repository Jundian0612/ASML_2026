# Frozen Hyperparameter Grid

| Experiment | Model | Candidate_Parameters | Evaluations |
|---|---|---|---|
| A | Mean Baseline | {} | 1 |
| A | Previous-season WP Baseline | {} | 1 |
| A | Linear Regression | {} | 8 |
| A | Ridge Regression | {"alpha": 0.1}; {"alpha": 1.0}; {"alpha": 10.0} | 24 |
| A | Lasso Regression | {"alpha": 0.001, "max_iter": 10000}; {"alpha": 0.01, "max_iter": 10000}; {"alpha": 0.1, "max_iter": 10000} | 24 |
| A | KNN Regression | {"n_neighbors": 5, "weights": "uniform"}; {"n_neighbors": 10, "weights": "uniform"}; {"n_neighbors": 20, "weights": "uniform"} | 24 |
| A | CART Regression | {"max_depth": 1, "min_samples_leaf": 5}; {"max_depth": 2, "min_samples_leaf": 5}; {"max_depth": 3, "min_samples_leaf": 5} | 24 |
| A | Random Forest Regressor | {"max_depth": 2, "min_samples_leaf": 5, "n_estimators": 200, "n_jobs": 1}; {"max_depth": 3, "min_samples_leaf": 5, "n_estimators": 200, "n_jobs": 1} | 16 |
| A | XGBoost Regressor | {"device": "cpu", "learning_rate": 0.03, "max_depth": 1, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"}; {"device": "cpu", "learning_rate": 0.03, "max_depth": 2, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"} | 16 |
| B | Majority Class + Training Prior Baseline | {} | 1 |
| B | Logistic Regression | {"C": 0.1, "max_iter": 2000}; {"C": 1.0, "max_iter": 2000}; {"C": 10.0, "max_iter": 2000} | 24 |
| B | KNN Classifier | {"n_neighbors": 15, "weights": "uniform"}; {"n_neighbors": 35, "weights": "uniform"}; {"n_neighbors": 75, "weights": "uniform"} | 24 |
| B | LDA | {"shrinkage": "auto", "solver": "lsqr"} | 8 |
| B | QDA | {"reg_param": 0.1}; {"reg_param": 0.5} | 16 |
| B | CART Classifier | {"max_depth": 2, "min_samples_leaf": 50}; {"max_depth": 3, "min_samples_leaf": 50}; {"max_depth": 4, "min_samples_leaf": 50} | 24 |
| B | RBF SVM | {"C": 0.1, "gamma": "scale", "kernel": "rbf", "probability": false}; {"C": 1.0, "gamma": "scale", "kernel": "rbf", "probability": false} | 16 |
| B | Random Forest Classifier | {"max_depth": 3, "min_samples_leaf": 30, "n_estimators": 200, "n_jobs": 1}; {"max_depth": 5, "min_samples_leaf": 30, "n_estimators": 200, "n_jobs": 1} | 16 |
| B | XGBoost Classifier | {"device": "cpu", "learning_rate": 0.03, "max_depth": 1, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"}; {"device": "cpu", "learning_rate": 0.03, "max_depth": 2, "n_estimators": 100, "n_jobs": 1, "reg_lambda": 10, "tree_method": "hist"} | 16 |
| B | Linear SVM | {"C": 0.1, "kernel": "linear", "probability": false}; {"C": 1.0, "kernel": "linear", "probability": false} | 16 |
| B | Historical Performance Baseline | {"C": 1.0, "max_iter": 2000} | 1 |
