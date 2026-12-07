"""Offline Phase 2. Only explicitly allowlisted Train/Validation inputs are opened."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                            log_loss, mean_absolute_error, mean_squared_error, precision_score,
                            r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_info, threadpool_limits
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/prediction_stage1_20261206_v2"
SEED = 42
EPS = 1e-15
TARGET = {"A": "target_winning_percentage", "B": "target_home_win"}
READS: list[str] = []
ALLOWED = [SOURCE / name for name in (
    "manifest.json", "feature_sets.json", "classification_lag_only_feature_sets.json",
    "experiment_design.md", "feature_availability_audit.csv", "dataset_split_manifest.csv",
    "course_material_mapping.md", "model_registry.csv")]
ALLOWED += [SOURCE / f"splits/{ex}/{sp}_{kind}.csv"
            for ex in ("A", "B") for sp in ("train", "validation") for kind in ("features", "labels")]
ALLOWED += [ROOT / "AGENTS.md", ROOT / "docs/RESEARCH_RULES.md", ROOT / "docs/RESEARCH_STATUS.md",
            ROOT / "run_prediction_phase2.py", ROOT / "test_prediction_phase2.py",
            ROOT / "validate_prediction_phase2.py", ROOT / "docs/prediction_phase2_protocol.md"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_read(path, allowed=ALLOWED, out=None):
    """Deny project reads outside the declared protocol inputs/current output."""
    p = Path(path).resolve()
    if p.is_relative_to(ROOT):
        if p not in [q.resolve() for q in allowed] and not (out and p.is_relative_to(out)):
            raise PermissionError(f"Phase 2 read not allowlisted: {p}")
    return p


def install_read_guard(out):
    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        mode = args[1]
        flags = args[2] or 0
        reading = (isinstance(mode, str) and ("r" in mode or "+" in mode)) or (
            mode is None and not flags & (os.O_WRONLY | os.O_RDWR))
        if reading:
            p = check_read(os.fsdecode(args[0]), out=out)
            if p.is_relative_to(ROOT):
                READS.append(str(p.relative_to(ROOT)).replace("\\", "/"))
    sys.addaudithook(hook)


def write_json(path, obj):
    def clean(x):
        if isinstance(x, dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x, (list,tuple)): return [clean(v) for v in x]
        if isinstance(x, np.generic): return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x): return None
        return x
    Path(path).write_text(json.dumps(clean(obj), indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                    default=str), encoding="utf-8")


def table(df, columns=None):
    d = df if columns is None else df[columns]
    if d.empty:
        return "(No applicable rows)"
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    for row in d.itertuples(index=False, name=None):
        vals = [f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v).replace("|", "/") for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def load_data():
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    recorded = {k.replace("\\", "/"):v for k,v in manifest["outputs_sha256"].items()}
    for p in ALLOWED:
        if p.is_relative_to(SOURCE) and p.name != "manifest.json":
            key = p.relative_to(SOURCE).as_posix()
            assert sha(p) == recorded[key], key
    data = {}
    split_manifest = pd.read_csv(SOURCE / "dataset_split_manifest.csv")  # metadata only; no Test X/y
    audit = pd.read_csv(SOURCE / "feature_availability_audit.csv")
    for ex in ("A", "B"):
        data[ex] = {}
        for sp in ("train", "validation"):
            x = pd.read_csv(SOURCE / f"splits/{ex}/{sp}_features.csv", dtype={"row_id": str, "game_id": str})
            y = pd.read_csv(SOURCE / f"splits/{ex}/{sp}_labels.csv")
            assert x.row_id.tolist() == y.row_id.tolist()
            assert x.row_id.is_unique and set(x.split) == {sp}
            assert set(x.target_season_end_year) == ({2022, 2023} if sp == "train" else {2024})
            assert len(x) == ({"A": {"train": 60, "validation": 30}, "B": {"train": 2460, "validation": 1230}}[ex][sp])
            assert set(x.row_id) == set(split_manifest.query("experiment == @ex and split == @sp").row_id)
            assert (x.feature_season_end_year == x.target_season_end_year - 1).all()
            if ex == "A":
                assert (x.source_regular_season_last_game < x.forecast_origin).all()
            else:
                for side in ("home", "away"):
                    assert (x[f"{side}_history_max_date"].dropna() < x.loc[x[f"{side}_history_max_date"].notna(), "game_date"]).all()
            data[ex][sp] = (x, y[TARGET[ex]].to_numpy())
    return data, json.loads((SOURCE / "feature_sets.json").read_text()), audit


def registry():
    r = pd.read_csv(SOURCE / "model_registry.csv")
    entries = []
    for row in r.itertuples():
        name = "RBF SVM" if row.model == "SVM" else row.model
        entries.append((row.experiment, name, json.loads(row.configurations)))
    entries += [("B", "Linear SVM", [dict(C=c, kernel="linear", probability=False) for c in (.1, 1.)]),
                ("B", "Historical Performance Baseline", [dict(C=1., max_iter=2000)])]
    return entries


def pipeline(ex, name, params):
    seed = dict(random_state=SEED)
    models = {
        "Linear Regression": lambda: LinearRegression(),
        "Ridge Regression": lambda: Ridge(**params),
        "Lasso Regression": lambda: Lasso(**params, **seed),
        "KNN Regression": lambda: KNeighborsRegressor(**params, n_jobs=1),
        "CART Regression": lambda: DecisionTreeRegressor(**params, **seed),
        "Random Forest Regressor": lambda: RandomForestRegressor(**params, **seed, max_features=1.),
        "XGBoost Regressor": lambda: XGBRegressor(**params, **seed, objective="reg:squarederror"),
        "Logistic Regression": lambda: LogisticRegression(**params, **seed),
        "Historical Performance Baseline": lambda: LogisticRegression(**params, **seed),
        "LDA": lambda: LinearDiscriminantAnalysis(**params),
        "QDA": lambda: QuadraticDiscriminantAnalysis(**params),
        "KNN Classifier": lambda: KNeighborsClassifier(**params, n_jobs=1),
        "CART Classifier": lambda: DecisionTreeClassifier(**params, **seed),
        "Linear SVM": lambda: SVC(**params, **seed),
        "RBF SVM": lambda: SVC(**params, **seed),
        "Random Forest Classifier": lambda: RandomForestClassifier(**params, **seed, max_features="sqrt"),
        "XGBoost Classifier": lambda: XGBClassifier(**params, **seed, objective="binary:logistic", eval_metric="logloss")}
    return Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("scaler", StandardScaler()), ("model", models[name]())])


def qda_gate(z, y):
    info = []
    for c in (0, 1):
        a = z[y == c]
        cov = np.cov(a, rowvar=False)
        rank = np.linalg.matrix_rank(cov)
        cond = np.linalg.cond(cov)
        info.append(dict(class_label=c, n=len(a), d=z.shape[1], rank=int(rank), condition=float(cond)))
        if len(a) <= z.shape[1] + 5 or rank < z.shape[1] or cond > 1e8:
            return False, info
    return True, info


def fit_candidate(ex, name, params, cols, x, y):
    if "Baseline" in name and name != "Historical Performance Baseline":
        return dict(constant=float(np.mean(y)), previous=name.startswith("Previous")), [], []
    base = pipeline(ex, name, params)
    records = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if "SVM" in name:
            early = x.target_season_end_year.to_numpy() == 2022
            later = x.target_season_end_year.to_numpy() == 2023
            assert early.sum() > 0 and later.sum() > 0 and not (early & later).any()
            base.fit(x.loc[early, cols], y[early])
            # FrozenEstimator makes base/preprocessing fit a no-op during sigmoid calibration.
            fitted = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid", n_jobs=1)
            fitted.fit(x.loc[later, cols], y[later])
            records += [dict(role="base_and_preprocessing", n=int(early.sum()), years=[2022]),
                        dict(role="sigmoid_calibration_only", n=int(later.sum()), years=[2023])]
        else:
            if name == "QDA":
                z = base[:-1].fit_transform(x[cols], y)
                ok, info = qda_gate(z, y)
                if not ok:
                    return None, [dict(role="qda_covariance_gate", passed=False, details=info)], []
                records.append(dict(role="qda_covariance_gate", passed=True, details=info))
            base.fit(x[cols], y)
            fitted = base
            records.append(dict(role="model_and_preprocessing", n=len(y), years=sorted(x.target_season_end_year.unique().tolist())))
    return fitted, records, [str(w.message) for w in caught]


def predict(ex, fitted, cols, x):
    if isinstance(fitted, dict):
        return x.lag_winning_percentage.to_numpy() if fitted["previous"] else np.repeat(fitted["constant"], len(x))
    raw = fitted.predict(x[cols]) if ex == "A" else fitted.predict_proba(x[cols])[:, 1]
    return np.asarray(raw,dtype=np.float64)


def metrics(ex, y, pred):
    pred=np.asarray(pred,dtype=np.float64)
    assert np.isfinite(pred).all()
    if ex == "A":
        mse = mean_squared_error(y, pred)
        return dict(MSE=float(mse), RMSE=float(np.sqrt(mse)), MAE=float(mean_absolute_error(y, pred)),
                    R_squared=float(r2_score(y, pred)), outside_0_1=int(((pred < 0) | (pred > 1)).sum()), n=len(y))
    assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
    c = pred >= .5
    tn, fp, fn, tp = confusion_matrix(y, c, labels=[0, 1]).ravel()
    return dict(Accuracy=float(accuracy_score(y, c)), Precision=float(precision_score(y, c, zero_division=0)),
                Recall=float(recall_score(y, c, zero_division=0)), Specificity=float(tn / (tn + fp)) if tn + fp else None,
                F1_score=float(f1_score(y, c, zero_division=0)), ROC_AUC=float(roc_auc_score(y, pred)),
                Log_Loss=float(log_loss(y, np.clip(pred, EPS, 1-EPS), labels=[0, 1])),
                Brier_Score=float(brier_score_loss(y, pred)), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), n=len(y))


def primary(ex):
    return "RMSE" if ex == "A" else "Log_Loss"


def complexity(name, params, d):
    # Prespecified lexicographic tie-break; lower means simpler, not a fitted complexity estimate.
    ranks = {"Mean Baseline": 0, "Majority Class + Training Prior Baseline": 0,
             "Previous-season WP Baseline": 1, "Historical Performance Baseline": 2,
             "Linear Regression": 3, "Ridge Regression": 4, "Lasso Regression": 4,
             "Logistic Regression": 3, "LDA": 4, "Linear SVM": 5, "CART Regression": 6,
             "CART Classifier": 6, "QDA": 7, "KNN Regression": 8, "KNN Classifier": 8,
             "RBF SVM": 9, "Random Forest Regressor": 10, "Random Forest Classifier": 10,
             "XGBoost Regressor": 11, "XGBoost Classifier": 11}
    detail = (params.get("max_depth", 0), -params.get("alpha", 0), params.get("C", 0), -params.get("n_neighbors", 0))
    return (d, ranks[name], *detail)


def choose(rows, ex):
    valid = [r for r in rows if r["status"] == "ok"]
    best = min(r[f"validation_{primary(ex)}"] for r in valid)
    near = [r for r in valid if r[f"validation_{primary(ex)}"] <= best + 1e-6]
    if ex == "B":
        auc = max(r["validation_ROC_AUC"] for r in near)
        near = [r for r in near if r["validation_ROC_AUC"] >= auc - 1e-6]
    return min(near, key=lambda r: (complexity(r["model"], json.loads(r["hyperparameters"]), r["n_features"]), r["candidate_id"]))


def savefig(out, name, fig):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / "figures" / f"{name}.{ext}", dpi=300, bbox_inches="tight",
                    metadata={"Creator": "ASML NBA Phase 2"})
    plt.close(fig)


def eda(data, sets, out):
    summaries, missing, ranks, vifs = [], [], [], []
    for ex in ("A", "B"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        for i, sp in enumerate(("train", "validation")):
            x, y = data[ex][sp]
            axes[i].hist(y, bins=10 if ex == "A" else [-.5, .5, 1.5], color="#34699a", edgecolor="white")
            axes[i].set(title=f"{ex} {sp.title()}: Target Distribution", xlabel="Winning Percentage" if ex == "A" else "Home Win (0/1)", ylabel="Count")
            for year, g in x.groupby("target_season_end_year"):
                for col in sets[ex]["F7"]:
                    a = g[col]
                    summaries.append(dict(experiment=ex, split=sp, target_end_year=year, feature=col,
                                          n=len(a), missing=int(a.isna().sum()), mean=a.mean(), std=a.std(),
                                          min=a.min(), p25=a.quantile(.25), median=a.median(), p75=a.quantile(.75), max=a.max()))
            missing.append(dict(experiment=ex, split=sp, n=len(x), incomplete_salary_rows=int((~x.lag_complete_salary_sample).sum()),
                                dynamic_missing_rows=int(x[sets[ex]["F7"]].isna().any(axis=1).sum())))
            if ex == "A":
                for block in ("roster_proportion", "salary_share"):
                    a = x[[f"lag_{pos}_{block}" for pos in ("guard", "forward", "center")]].to_numpy()
                    ranks.append(dict(experiment=ex,split=sp,block=block,columns_with_intercept=4,
                                      rank=int(np.linalg.matrix_rank(np.column_stack([np.ones(len(a)), a]))),max_sum_error=float(abs(a.sum(axis=1)-1).max())))
        savefig(out, f"eda_{ex}_target_distribution", fig)
        train, yy = data[ex]["train"]
        corr = train[sets[ex]["F7"]].assign(target=yy).corr()
        corr.to_csv(out / f"eda_{ex}_training_correlation.csv", index_label="feature")
        fig, ax = plt.subplots(figsize=(9, 7))
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        labels = [c.replace("lag_", "").replace("_difference", " diff").replace("_", " ") for c in corr.columns]
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels, title=f"{ex} Training-only Pearson Correlation")
        plt.setp(ax.get_xticklabels(), rotation=65, ha="right", fontsize=8)
        fig.colorbar(im, ax=ax)
        savefig(out, f"eda_{ex}_training_correlation", fig)
        # VIF auxiliary regressions are Training-only diagnostics, never feature selection.
        z = SimpleImputer(strategy="median").fit_transform(train[sets[ex]["F7"]])
        z = StandardScaler().fit_transform(z)
        for j, col in enumerate(sets[ex]["F7"]):
            others = np.delete(z, j, axis=1)
            fit = LinearRegression().fit(others, z[:, j])
            r = fit.score(others, z[:, j])
            vifs.append(dict(experiment=ex,split="train",feature=col,VIF=float(1/(1-r)) if r < 1-1e-12 else np.inf))
        for fs, cols in sets[ex].items():
            a = SimpleImputer(strategy="median").fit_transform(train[cols])
            a = np.column_stack([np.ones(len(a)), StandardScaler().fit_transform(a)])
            ranks.append(dict(experiment=ex,split="train",block=fs,columns_with_intercept=a.shape[1],rank=int(np.linalg.matrix_rank(a)),condition=float(np.linalg.cond(a))))
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, col in zip(axes.flat, sets[ex]["F7"][:6]):
            groups, labels = [], []
            for sp in ("train", "validation"):
                x, _ = data[ex][sp]
                for year, g in x.groupby("target_season_end_year"):
                    groups.append(g[col].dropna().to_numpy()); labels.append(f"{year-1}-{str(year)[2:]}\n{sp}")
            ax.boxplot(groups, tick_labels=labels, showfliers=False)
            ax.set(title=col.replace("lag_", ""), ylabel="Feature value")
            ax.tick_params(axis="x", labelsize=8)
        fig.suptitle(f"{ex} Training / Validation Diagnostic: Feature Distributions")
        savefig(out, f"eda_{ex}_feature_by_season", fig)
    pd.DataFrame(summaries).to_csv(out / "eda_feature_summary.csv", index=False)
    pd.DataFrame(missing).to_csv(out / "eda_missing_salary_impact.csv", index=False)
    pd.DataFrame(ranks).to_csv(out / "eda_design_rank.csv", index=False)
    pd.DataFrame(vifs).to_csv(out / "eda_training_vif.csv", index=False)
    return missing, ranks


def training(data, sets, out):
    all_rows, artifacts, preds, audit = [], {}, [], []
    for ex, name, configs in registry():
        baseline = "Baseline" in name
        families = [("none", [])] if baseline and name != "Historical Performance Baseline" else (
            [("F0", sets[ex]["F0"])] if name == "Historical Performance Baseline" else list(sets[ex].items()))
        for fs, cols in families:
            candidates = []
            for ci, params in enumerate(configs):
                cid = f"{ex}_{name.replace(' ', '_').replace('+', 'plus')}_{fs}_{ci}"
                row = dict(experiment=ex, model=name, feature_set=fs, candidate_id=cid,
                           hyperparameters=json.dumps(params, sort_keys=True), n_features=len(cols), random_seed=SEED,
                           cpu_threads=1, status="ok", threshold=.5 if ex == "B" else None,
                           train_n=len(data[ex]["train"][0]), validation_n=len(data[ex]["validation"][0]))
                start = time.perf_counter()
                x, y = data[ex]["train"]
                fitted, roles, warns = fit_candidate(ex, name, params, cols, x, y)
                audit.append(dict(candidate_id=cid, roles=roles, warnings=warns,
                                  preprocessing_fit_scope="2021-22 only" if "SVM" in name else "2021-22 and 2022-23 only"))
                if fitted is None:
                    row.update(status="skipped", reason="Training QDA covariance/sample-size gate failed")
                else:
                    for sp in ("train", "validation"):
                        xx, yy = data[ex][sp]
                        pp = predict(ex, fitted, cols, xx)
                        row.update({f"{sp}_{k}": v for k, v in metrics(ex, yy, pp).items()})
                    artifacts[cid] = (fitted, cols, row)
                row["execution_seconds"] = time.perf_counter()-start
                all_rows.append(row); candidates.append(row)
                with (out / "logs/progress.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(row, default=str) + "\n")
            if any(r["status"] == "ok" for r in candidates):
                chosen = choose(candidates, ex)
                for r in candidates:
                    r["selected_within_model_feature_set"] = r is chosen
                fitted, cc, _ = artifacts[chosen["candidate_id"]]
                joblib.dump(dict(estimator=fitted, features=cc, configuration=chosen), out / "models" / (chosen["candidate_id"]+".joblib"))
                for sp in ("train", "validation"):
                    xx, yy = data[ex][sp]
                    pp = predict(ex, fitted, cc, xx)
                    scores=fitted.estimator.estimator.decision_function(xx[cc]) if "SVM" in name else None
                    for j, (rid, actual, prediction) in enumerate(zip(xx.row_id, yy, pp)):
                        pr = dict(experiment=ex, candidate_id=chosen["candidate_id"],model=name,feature_set=fs,split=sp,
                                  row_id=rid, target_season=xx.target_season.iloc[j],actual=actual,prediction=float(prediction))
                        if ex == "B":
                            pr.update(predicted_class=int(prediction>=.5),predicted_probability=float(prediction))
                            if "SVM" in name:
                                pr["decision_score"] = float(scores[j])
                        else:
                            pr["outside_0_1"] = bool(prediction<0 or prediction>1)
                        preds.append(pr)
            print(f"{ex} {name} {fs}: {len(configs)} configurations", flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(out / "hyperparameter_search_results.csv", index=False)
    for ex, label in (("A", "regression"), ("B", "classification")):
        df[df.experiment==ex].to_csv(out / f"{label}_train_val_results.csv", index=False)
    prediction = pd.DataFrame(preds)
    prediction.to_csv(out / "train_validation_predictions_all_selected_configs.csv", index=False)
    for ex, label in (("A", "regression"), ("B", "classification")):
        prediction[(prediction.experiment==ex)&(prediction.split=="validation")].to_csv(out / f"{label}_validation_predictions.csv",index=False)
    write_json(out / "logs/fit_scope_audit.json", audit)
    return df, artifacts, prediction


def selection(df, sets, out):
    selected = df[(df.status=="ok") & (df.selected_within_model_feature_set==True)].copy()
    frozen = dict(stage="phase2_configuration_freeze_no_final_refit", test_accessed=False, threshold=.5, seed=SEED,
                  preprocessing="median imputer -> StandardScaler -> estimator; all fit on Training only",
                  regression_prediction_rule="unclipped primary; count outside [0,1]", models={}, winners={}, features=sets)
    decisions = []
    linear = {"Linear Regression", "Ridge Regression", "Lasso Regression", "Logistic Regression", "LDA", "Linear SVM"}
    ensembles = {"Random Forest Regressor", "Random Forest Classifier", "XGBoost Regressor", "XGBoost Classifier"}
    for ex in ("A", "B"):
        rows = selected[selected.experiment==ex].to_dict("records")
        frozen["models"][ex] = rows
        categories = dict(overall=rows, linear=[r for r in rows if r["model"] in linear],
                          nonlinear=[r for r in rows if r["model"] not in linear and "Baseline" not in r["model"]],
                          ensemble=[r for r in rows if r["model"] in ensembles])
        frozen["winners"][ex] = {}
        for cat, group in categories.items():
            winner = choose(group, ex)
            frozen["winners"][ex][cat] = winner
            decisions.append(dict(experiment=ex,category=cat,**{k:winner[k] for k in ("candidate_id","model","feature_set",f"validation_{primary(ex)}")}))
        best = choose(rows, ex)
        tolerance = .005  # decision supplement fixed before results: absolute RMSE / log-loss units
        near = [r for r in rows if r[f"validation_{primary(ex)}"] <= best[f"validation_{primary(ex)}"]+tolerance]
        simple = min(near,key=lambda r: complexity(r["model"],json.loads(r["hyperparameters"]),r["n_features"]))
        frozen["winners"][ex]["simplest_competitive_within_0.005"] = simple
    write_json(out / "selected_models.json", frozen)
    comparison=[]
    for ex in ("A","B"):
        sub=selected[selected.experiment==ex]
        for name,g in sub[sub.feature_set.str.startswith("F")].groupby("model"):
            f0=g[g.feature_set=="F0"]
            for row in g.to_dict("records"):
                row["delta_validation_loss_vs_same_model_F0"] = row[f"validation_{primary(ex)}"]-float(f0.iloc[0][f"validation_{primary(ex)}"]) if len(f0) else None
                comparison.append(row)
    pd.DataFrame(comparison).to_csv(out / "feature_set_comparison.csv",index=False)
    pd.DataFrame(decisions).to_csv(out / "selection_decisions.csv",index=False)
    return frozen,selected


def diagnostics(data,sets,df,artifacts,predictions,frozen,selected,out):
    importance=[]; sensitivity=[]
    rng=np.random.default_rng(SEED)
    for ex in ("A","B"):
        loss=primary(ex)
        ss=selected[selected.experiment==ex]
        family=[]
        for name,g in ss.groupby("model"):
            family.append(choose(g.to_dict("records"),ex))
        family=pd.DataFrame(family).sort_values(f"validation_{loss}")
        family.to_csv(out/f"{ex}_family_best.csv",index=False)
        fig,ax=plt.subplots(figsize=(10,5))
        pos=np.arange(len(family))
        ax.barh(pos-.18,family[f"train_{loss}"],height=.36,label="Training")
        ax.barh(pos+.18,family[f"validation_{loss}"],height=.36,label="Validation")
        ax.set(yticks=pos,yticklabels=family.model+" / "+family.feature_set,xlabel=loss,title=f"{ex} Model Comparison: Training vs Validation")
        ax.legend();savefig(out,f"{ex}_model_comparison",fig)
        # Limited-grid curves: no adaptive grid expansion or early stopping.
        multi=[(name,g) for name,g in df[(df.experiment==ex)&(df.feature_set=="F7")&(df.status=="ok")].groupby("model") if len(g)>1]
        fig,axes=plt.subplots(3,3,figsize=(15,11))
        for ax,(name,g) in zip(axes.flat,multi):
            keys=[k for k in json.loads(g.iloc[0].hyperparameters) if len({str(json.loads(p).get(k)) for p in g.hyperparameters})>1]
            key=keys[0]
            xx=[json.loads(p)[key] for p in g.hyperparameters]
            ax.plot(xx,g[f"train_{loss}"],"o-",label="Training");ax.plot(xx,g[f"validation_{loss}"],"s-",label="Validation")
            ax.set(title=name+" / F7",xlabel=key,ylabel=loss);ax.legend(fontsize=8)
        for ax in list(axes.flat)[len(multi):]: ax.set_visible(False)
        fig.suptitle(f"{ex} Limited-grid Complexity Diagnostics (not a Bias-Variance estimate)")
        savefig(out,f"{ex}_tuning_complexity_curves",fig)
        pivot=ss[ss.feature_set.str.startswith("F")].pivot(index="model",columns="feature_set",values=f"validation_{loss}")
        fig,ax=plt.subplots(figsize=(10,6));im=ax.imshow(pivot,cmap="viridis_r",aspect="auto")
        ax.set(xticks=range(len(pivot.columns)),xticklabels=pivot.columns,yticks=range(len(pivot)),yticklabels=pivot.index,title=f"{ex} Feature Sets: Validation {loss}",xlabel="Feature Set")
        fig.colorbar(im,ax=ax,label=loss);savefig(out,f"{ex}_feature_set_comparison",fig)
        win=frozen["winners"][ex]["overall"]
        wp=predictions[(predictions.candidate_id==win["candidate_id"])&(predictions.split=="validation")]
        if ex=="A":
            fig,axes=plt.subplots(1,2,figsize=(11,4))
            axes[0].scatter(wp.actual,wp.prediction);axes[0].plot([0,1],[0,1],"k--")
            axes[0].set(xlabel="Actual Winning Percentage",ylabel="Predicted Winning Percentage",title="A Validation: Actual vs Predicted")
            axes[1].scatter(wp.prediction,wp.actual-wp.prediction);axes[1].axhline(0,color="black",ls="--")
            axes[1].set(xlabel="Predicted Winning Percentage",ylabel="Actual - Predicted",title="A Validation: Residuals")
            fig.suptitle(win["model"]+" / "+win["feature_set"]);savefig(out,"A_validation_actual_residual",fig)
        else:
            fig,axes=plt.subplots(1,2,figsize=(12,4.8));bins=[]
            for row in family.to_dict("records"):
                pp=predictions[(predictions.candidate_id==row["candidate_id"])&(predictions.split=="validation")]
                fpr,tpr,_=roc_curve(pp.actual,pp.prediction)
                axes[0].plot(fpr,tpr,label=f"{row['model']} / {row['feature_set']} ({row['validation_ROC_AUC']:.3f})")
            axes[0].plot([0,1],[0,1],"k--");axes[0].set(xlabel="False Positive Rate",ylabel="True Positive Rate",title="B Validation: ROC Curves");axes[0].legend(fontsize=6)
            for row in family.to_dict("records"):
                pp=predictions[(predictions.candidate_id==row["candidate_id"])&(predictions.split=="validation")]
                yy,xx=calibration_curve(pp.actual,pp.prediction,n_bins=5,strategy="uniform")
                axes[1].plot(xx,yy,"o-",label=row["model"])
                ids=np.minimum((pp.prediction.to_numpy()*5).astype(int),4)
                for b in range(5):
                    m=ids==b
                    bins.append(dict(candidate_id=row["candidate_id"],split="validation",bin=b,n=int(m.sum()),mean_probability=pp.prediction[m].mean(),observed_win_rate=pp.actual[m].mean()))
            axes[1].plot([0,1],[0,1],"k--");axes[1].set(xlabel="Mean Predicted Probability",ylabel="Observed Home Win Rate",title="B Validation: Calibration (5 fixed bins)");axes[1].legend(fontsize=6)
            savefig(out,"B_validation_roc_calibration",fig)
            pd.DataFrame(bins).to_csv(out/"validation_calibration_bins.csv",index=False)
            fig,ax=plt.subplots(figsize=(5,4));cm=confusion_matrix(wp.actual,wp.predicted_class,labels=[0,1]);ax.imshow(cm,cmap="Blues")
            for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha="center",va="center")
            ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Home Loss","Home Win"],yticklabels=["Home Loss","Home Win"],xlabel="Predicted Class (threshold 0.5)",ylabel="Actual Class",title="B Validation: "+win["model"]+" / "+win["feature_set"])
            savefig(out,"B_validation_confusion_matrix",fig)
        # Post-freeze interpretation: winner plus a prespecified F7 linear reference, never reselect.
        refname="Linear Regression" if ex=="A" else "Logistic Regression"
        refs=ss[(ss.model==refname)&(ss.feature_set=="F7")].to_dict("records")
        interpretations={r["candidate_id"]:r for r in [win]+refs}
        xv,yv=data[ex]["validation"]
        xt,yt=data[ex]["train"]
        blocks={"Historical Performance":sets[ex]["F0"],
                "Team Payroll":[c for c in sets[ex]["F7"] if "payroll" in c],
                "Roster Composition":[c for c in sets[ex]["F7"] if "roster" in c],
                "Position Salary Share":[c for c in sets[ex]["F7"] if "salary_share" in c]}
        for cid,row in interpretations.items():
            fitted,cols,_=artifacts[cid]
            base=metrics(ex,yv,predict(ex,fitted,cols,xv))[loss]
            for block,bc in blocks.items():
                if not bc or not set(bc)<=set(cols):continue
                for repeat in range(10):
                    changed=xv.copy()
                    if ex=="B" and block!="Historical Performance":
                        team=data["A"]["validation"][0].sort_values("team_id")
                        ids=team.team_id.to_numpy();perm=rng.permutation(len(team))
                        for col in bc:
                            annual=col.removesuffix("_difference")
                            lookup=dict(zip(ids,team[annual].to_numpy()[perm]))
                            changed[col]=changed.home_team_id.map(lookup)-changed.away_team_id.map(lookup)
                        method="same team-season permutation for both home and away; full block jointly"
                    else:
                        changed[bc]=xv[bc].to_numpy()[rng.permutation(len(xv))]
                        method="joint block row permutation; diagnostic, not independent-game inference"
                    delta=metrics(ex,yv,predict(ex,fitted,cols,changed))[loss]-base
                    importance.append(dict(experiment=ex,candidate_id=cid,split="validation",block=block,repeat=repeat,loss_increase=delta,method=method))
            # No unknown salary is imputed; refit on complete *source-season* training rows only.
            mask=xt.lag_complete_salary_sample.to_numpy(dtype=bool)
            with warnings.catch_warnings(record=True):
                refit,roles,warns=fit_candidate(ex,row["model"],json.loads(row["hyperparameters"]),cols,xt[mask],yt[mask])
            if refit is not None:
                pred=predict(ex,refit,cols,xv)
                sensitivity.append(dict(experiment=ex,candidate_id=cid,scenario="complete-source-salary Training; unchanged full Validation",train_n=int(mask.sum()),validation_n=len(yv),primary_loss=metrics(ex,yv,pred)[loss],main_primary_loss=base,delta=metrics(ex,yv,pred)[loss]-base))
        # Season-start lag-only reference: same Logistic C selected within F0; no retuning.
        if ex=="B":
            rr=ss[(ss.model=="Logistic Regression")&(ss.feature_set=="F0")].iloc[0]
            cc=["lag_winning_percentage_difference"]
            fit,_,_=fit_candidate(ex,"Logistic Regression",json.loads(rr.hyperparameters),cc,xt,yt)
            sensitivity.append(dict(experiment=ex,candidate_id="lag_only_Logistic_F0_fixed_C",scenario="season-start lag-only; separate forecast mode",train_n=len(yt),validation_n=len(yv),primary_loss=metrics(ex,yv,predict(ex,fit,cc,xv))[loss]))
    imp=pd.DataFrame(importance);imp.to_csv(out/"validation_block_permutation_importance.csv",index=False)
    sens=pd.DataFrame(sensitivity);sens.to_csv(out/"missing_salary_sensitivity.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,ex in zip(axes,("A","B")):
        g=imp[imp.experiment==ex].groupby(["candidate_id","block"]).loss_increase.agg(["mean","std"])
        ax.barh(range(len(g)),g["mean"],xerr=g["std"])
        ax.set(yticks=range(len(g)),yticklabels=[i[1]+" / "+("winner" if i[0]==frozen["winners"][ex]["overall"]["candidate_id"] else "F7 linear") for i in g.index],xlabel=f"Validation {primary(ex)} increase",title=f"{ex} Post-freeze Block Permutation Importance")
    savefig(out,"validation_block_importance",fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,ex in zip(axes,("A","B")):
        g=sens[(sens.experiment==ex)&sens.scenario.str.startswith("complete")]
        ax.bar(np.arange(len(g))-.18,g.main_primary_loss,.36,label="All Training rows")
        ax.bar(np.arange(len(g))+.18,g.primary_loss,.36,label="Complete source salary Training")
        ax.set(xticks=range(len(g)),xticklabels=["Winner" if c==frozen["winners"][ex]["overall"]["candidate_id"] else "F7 linear" for c in g.candidate_id],ylabel=f"Validation {primary(ex)}",title=f"{ex} Missing Salary Sensitivity");ax.legend(fontsize=8)
    savefig(out,"missing_salary_sensitivity",fig)
    return sens


def reports(out, data, df, selected, frozen, missing, ranks, sens):
    links="\n".join(f"- [{p.name}](./{p.name})" for p in out.glob("*.csv"))
    summaries=[]
    for ex in ("A","B"):
        rows=[dict(category=k,model=r["model"],feature_set=r["feature_set"],validation_loss=r[f"validation_{primary(ex)}"]) for k,r in frozen["winners"][ex].items()]
        summaries.append(f"## Experiment {ex}: Validation {primary(ex)}\n\n"+table(pd.DataFrame(rows)))
    selection_text="\n\n".join(summaries)
    (out/"model_selection_report.md").write_text("# Model Selection — Training / Validation Only\n\n"+selection_text+"\n\n## 決策規則\n\nA 最小 Validation RMSE；B 最小 Validation Log Loss，1e-6 tie 先 AUC，再較簡單模型。competitive 為事前固定絕對 loss 差 ≤0.005，按較少 features、模型家族及參數複雜度選擇；不是 statistical equivalence。每個 model×F set 的 hyperparameters 及 features 已保存於 selected_models.json，所有候選保留。不根據圖、importance 或 sensitivity 再改 winner。F0 Historical Performance Baseline 與 Logistic F0 是同一估計規格，只記一次實質方法，不能算兩個獨立成功證據。\n\n## 穩定性與限制\n\n只有一個 Validation season；A 30 隊、Training 60 列，多重候選比較有 selection optimism，微小差距不是已證明優勢。B games 有 team-season dependence，無 iid-game 信賴區間。Training loss 低不代表低 EPE；SVM Training 指標混合 base-fit 與 calibration-fit 樣本，另查 fit_scope_audit，不能當其無偏評估。\n\n**沒有使用 Testing X 或 y，沒有 Train+Validation refit。** 後續需研究者確認後才能進入 Phase 3；不得以未執行的 Testing Performance 命名本結果。\n",encoding="utf-8")
    (out/"eda_report.md").write_text("# Prediction-oriented EDA\n\n## Training-only EDA\n\nCorrelation Matrix、VIF、F0–F7 rank／condition、目標分布與 Training 特徵摘要只用 target 2021-22／2022-23。完整 G/F/C 加 intercept 的 composition rank deficiency 只作示範，模型保持第一階段 G/F 定義，不依 EDA 刪改 F sets。\n\n## Training / Validation Diagnostic Analysis\n\n2023-24 的分布、缺漏、home/away differences 及已訓練模型診斷分開標示；沒有用 Validation 估計 median 或 scaler。feature_summary 包含各季所有 F7 欄位，A 的薪資、位置、歷史勝率與 B 的所有 home−away differences。\n\n"+table(pd.DataFrame(missing))+"\n\nUnknown Salary 保留，不以 0 冒充。年度小計的不完整可能影響 payroll ratio 及 position shares，即使建模 X 本身非 NA。完整來源薪資的敏感度只改 Training subset，Validation 仍為相同 30／1,230 列。首場 dynamic NA 由 Training median 處理並保留 no-history flags；未刪掉第一場。\n\nVIF、Pearson correlation 不是 causal evidence；StandardScaler 不會修復共線性，省略 Center 僅處理精確 composition dependency。無 Testing EDA。\n",encoding="utf-8")
    report="\n\n".join(summaries)
    report_header="# ASML 2026 — Phase 2\n\nRetrospective Out-of-sample Prediction；歷史財務／名單 publication-vintage 未證，不宣稱真實賽前部署或因果效果。B 為 rolling pregame forecast。\n\nA Train=60、Validation=30；B Train=2,460、Validation=1,230。僅使用第一階段有限 grid，加上本次指定的 Linear SVM（C=.1/1）及固定 Logistic F0 Historical Performance Baseline；無 early stopping、threshold tuning 或 random split。\n\n"
    report_header+=f"候選 {len(df)}，成功 {int((df.status=='ok').sum())}，skipped {int((df.status=='skipped').sum())}；所有參數、seed、時間、metrics、warnings 與 QDA training gates 均留存。\n\n"
    report_footer="\n\n## 薪資增量價值\n\nfeature_set_comparison.csv 是同模型 F sets 相對 F0 的 Validation loss 差（負值為改善）；不能只比較不同家族 winner 就宣稱薪資獨立有效。選模凍結後才做 importance；B annual block 先在 team-season 一致置換再重建 home−away，10 次擾動 SD 不是泛化誤差信賴區間，相關 features／off-manifold 組合均限制解讀。\n\n## Sensitivity\n\n"+table(sens,["experiment","scenario","train_n","validation_n","primary_loss"])+"\n\n完整薪資敏感度只依 source t 的缺漏改 Training subset；Validation 保持相同 rows，不填 0、不補薪資。lag-only 是不同 forecast mode 的固定 Logistic 規格，未改主要 winner。A 主預測不裁切，超出 [0,1] 全部記錄。B threshold=.5，Log Loss epsilon=1e-15；Precision／Recall／F1 零分母為 0，Specificity 無分母留 NA。\n\n## 結束狀態\n\n已停在 Model Selection／Configuration Freeze；無 Testing X/y 讀取，沒有 Train+Validation refit 或 Testing metrics。模型檔只有 Training-fitted artifacts。\n\n## AI usage / References\n\nOpenAI Codex 協助程式、教材整理、驗證與草稿；研究者負責審查。閱讀範圍、實際週次與未讀內容沿用 [course mapping](../prediction_stage1_20261206_v2/course_material_mapping.md)。Hastie, Tibshirani & Friedman (2009), ESLII；Chen & Guestrin (2016), XGBoost。未聲稱已讀完整全書或論文。\n\n## 資料表\n\n"+links+"\n"
    (out/"phase2_experiment_report.md").write_text(report_header+report+report_footer,encoding="utf-8")
    increments=[]
    for ex in ("A","B"):
        for name,g in selected[(selected.experiment==ex)&selected.feature_set.isin(["F0","F7"])].groupby("model"):
            if set(g.feature_set)=={"F0","F7"}:
                z=g.set_index("feature_set");key=f"validation_{primary(ex)}"
                increments.append(dict(experiment=ex,model=name,F0_loss=z.loc['F0',key],F7_loss=z.loc['F7',key],F7_minus_F0=z.loc['F7',key]-z.loc['F0',key]))
    increment_table=pd.DataFrame(increments)
    with (out/"phase2_experiment_report.md").open('a',encoding='utf-8') as f:
        f.write("\n## 同模型 F7 vs F0 的實際 Validation 比較\n\n"+table(increment_table)+"\n\n負值表示在該模型家族／本 Validation season 加入全部財務與配置 blocks 後改善。這不能分離三個 blocks 的個別貢獻；個別貢獻比較 F1–F6。即使 F7 勝出也不是因果效果，且經多模型選擇後的 Validation 優勢尚待下一階段固定歷史 Test 評估。\n")
    target_summary=[]
    for ex in ('A','B'):
        for sp in ('train','validation'):
            x,y=data[ex][sp]
            for year in sorted(x.target_season_end_year.unique()):
                a=y[x.target_season_end_year.to_numpy()==year]
                target_summary.append(dict(experiment=ex,split=sp,target_end_year=int(year),n=len(a),target_mean=float(a.mean()),target_std=float(a.std(ddof=1)),target_min=float(a.min()),target_max=float(a.max())))
    with (out/'eda_report.md').open('a',encoding='utf-8') as f:
        f.write('\n## 各季 Target 摘要\n\n'+table(pd.DataFrame(target_summary))+'\n\n## Training-only VIF 與設計矩陣\n\n'+table(pd.read_csv(out/'eda_training_vif.csv'))+'\n\n'+table(pd.DataFrame(ranks))+'\n')
    figure_links='\n'.join(f'- [{p.stem} PNG](./{p.name}) / [PDF](./{p.stem}.pdf)' for p in sorted((out/'figures').glob('*.png')))
    theory="""# Statistical Machine Learning: Theory and Implementation

## Risk、Prediction 與 Bayes

Supervised Learning 以 Training pairs (X_i,Y_i) 估計 f。Expected Prediction Error 為 E[L(Y,f(X))]；平方 loss 的理論最優函數是 conditional expectation E[Y|X]。0–1 loss 的 Bayes Classifier 是 posterior probability 最大的 class；binary threshold .5。Log Loss -[y log p+(1-y)log(1-p)] 與 Brier (y-p)^2 是 proper scores，目標是估計 posterior，不是把 margin 當 probability。Bayes Risk 為真實分布下最低風險，不是本輪最佳 Validation score。Validation 用來選模型，所以其 winner score 有 selection optimism，不是 Phase 3 最終 assessment。

## 估計方法、Loss 與複雜度

| Method | Mathematical principle / loss | Hyperparameters and interpretation |
|---|---|---|
| Mean / Prior | Training mean minimizes empirical squared loss; prevalence estimates constant probability | No features, no tuning; hard majority class + non-degenerate prior probability |
| Previous WP | Persistence f(x)=previous WP | No fitted slope; temporal baseline |
| Linear Regression | min sum (y-X beta)^2 | Linear conditional mean, may predict outside [0,1]; not clipped |
| Ridge | squared-error objective + alpha ||beta||_2^2 | alpha .1/1/10; shrink variance, retain coefficients |
| Lasso | (1/2n) SSE + alpha ||beta||_1 | alpha .001/.01/.1; sparsity does not prove causal relevance |
| Logistic | log(p/(1-p))=beta_0+X beta; penalized log loss | C .1/1/10 is inverse regularization; Historical Baseline fixes F0,C=1 |
| LDA | log posterior odds from Gaussian densities with shared covariance | shrinkage auto, lsqr; linear boundary |
| QDA | Gaussian densities with class-specific covariance | reg_param .1/.5; sample/rank/condition gate must pass |
| KNN | Average nearby Training y / class fractions after scaling | A k5/10/20; B15/35/75; smaller k more flexible; no extrapolation |
| CART | Recursive partitions; mean/probability within leaves | A depth1/2/3 leaf5; B depth2/3/4 leaf50; greedy squared-error/Gini impurity |
| Linear / RBF SVM | soft-margin surrogate hinge-style loss with norm penalty; RBF exp(-gamma ||x-z||^2) | C .1/1; gamma=scale is Training-derived; SVC probability=False |
| Random Forest | Bootstrap aggregation plus random-feature tree decorrelation | 200 trees; shallow depths, min leaves; Regression max_features=1, Classification sqrt |
| XGBoost | Additive trees minimize regularized gradient/Hessian approximation of squared / logistic loss | 100 trees, eta .03, depth1/2, lambda10, CPU hist; no early stopping |

All methods use Training-fit median imputation and StandardScaler. Trees do not need scaling, but the common deterministic Training-only pipeline preserves comparison. SVM base and preprocessing fit 2021-22 only; FrozenEstimator then sigmoid calibration on 2022-23 only; external Validation 2023-24 never calibrates. SVM Training score mixes base-fit and calibrator-fit rows, not unbiased internal assessment. QDA feasibility checked after Training preprocessing, never on Validation covariance.

## Bias–Variance、Ensembles 與 Assessment

Flexible methods can lower Training error but increase variance. Regularization, k, tree depth and minimum leaf size control complexity; observed Training–Validation gaps are diagnostics, not a direct numerical decomposition of bias and variance. Bagging averages bootstrapped predictors; RF further decorrelates trees via random features. Boosting adds weak learners sequentially against loss gradients, not independent bootstrap averaging. Ensemble gains are not guaranteed with only 60 Training team-seasons.

ROC/AUC measure ranking across thresholds, not calibrated probabilities. Log Loss and Brier measure overall probability quality, not calibration alone; 5-bin reliability curves and counts provide limited diagnostics. Classification Accuracy at fixed .5 may disagree with Log Loss ranking. A RMSE measures error in Winning Percentage units, MAE absolute error, R² improvement over the evaluation-target mean (which is not a fitted predictor).

## Course / ESLII 對照及 References

Week1–2: supervised/statistical learning, function class and loss; Week3: regression, regularization, multicollinearity (ESL3); Week4–5: risk, conditional mean and Bayes/posterior (ESL2/4); Week6: encoding and AI disclosure; Week7: question/data/EDA/model workflow and KNN (ESL13); Week8: Logistic/LDA/QDA/CART (ESL4/9); Week9: separating hyperplanes/SVM (ESL12); Week10–11: scores, probability and ROC/AUC; Week12–13: ensemble learning (ESL10/15/16). ESL7 supports model assessment/selection. Actual URLs/read boundaries: [first-stage course mapping](../prediction_stage1_20261206_v2/course_material_mapping.md).

Hastie, Tibshirani & Friedman (2009), [The Elements of Statistical Learning, 2nd ed.](https://link.springer.com/book/10.1007/978-0-387-84858-7). [ASML Posts](https://chtsao.gitlab.io/asml26/posts/). Chen & Guestrin (2016), [XGBoost](https://arxiv.org/abs/1603.02754); only metadata/abstract read in prior stage, not claimed full-paper reading. Local sklearn 1.7.2 implementation is pinned by environment manifest; calibration implementation is verified through local FrozenEstimator no-op fit. No new large data collection.

AI usage disclosure: OpenAI Codex assisted implementation, theory synthesis and verification. Human researcher must review assumptions, code and claims. Predictive value is not a causal salary effect; observed future-season performance need not generalize under season/team dependence or dataset revision.
"""
    (out/"model_theory_summary.md").write_text(theory,encoding="utf-8")
    for folder in (out,out/"figures",out/"logs",out/"models"):
        (folder/"README.md").write_text("# Phase 2 Research Outputs\n\n目的：Training／Validation EDA、有限調參與配置凍結；不讀 Testing。方法與限制見 [主報告]("+("./phase2_experiment_report.md" if folder==out else "../phase2_experiment_report.md")+")。本輪新增獨立結果，不改舊檔；依本次使用者要求同時輸出 300-dpi PNG 與 PDF vector plots。models 為 Training-fitted artifacts，未 final refit。logs 保存完整每次候選結果與 fit scope。\n\n從 ASML_2026 根目錄重現，必須使用全新 run ID：\n\n```powershell\n.\\.venv-nba\\Scripts\\python.exe -B nba_payroll_roster_project\\run_prediction_phase2.py --run-id NEW_UNIQUE_RUN_ID\n```\n",encoding="utf-8")
    with (out/'figures/README.md').open('a',encoding='utf-8') as f:f.write('\n## Figures\n\n'+figure_links+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run-id",required=True);args=parser.parse_args()
    assert args.run_id.replace("_","").replace("-","").isalnum()
    out=ROOT/"results"/args.run_id
    out.mkdir(exist_ok=False)
    for f in ("figures","logs","models"): (out/f).mkdir()
    install_read_guard(out)
    start=time.perf_counter()
    hashes={str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in ALLOWED}
    for p in ALLOWED:
        if p.suffix in (".md",".py"):
            target=out/"logs/input_documents"/p.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(p.read_bytes())
    versions={n:importlib.metadata.version(n) for n in ("numpy","pandas","scipy","scikit-learn","xgboost","matplotlib","seaborn","joblib","threadpoolctl")}
    write_json(out/"logs/pre_run_manifest.json",dict(inputs_sha256=hashes,packages=versions,seed=SEED,test_accessed=False))
    np.random.seed(SEED)
    with threadpool_limits(limits=1):
        data,sets,audit=load_data()
        missing,ranks=eda(data,sets,out)
        df,artifacts,preds=training(data,sets,out)
        frozen,selected=selection(df,sets,out)
        sens=diagnostics(data,sets,df,artifacts,preds,frozen,selected,out)
        reports(out,data,df,selected,frozen,missing,ranks,sens)
        pools=threadpool_info()
    assert all(sha(ROOT/k)==v for k,v in hashes.items()),"Input changed during run"
    write_json(out/"logs/project_read_audit.json",dict(unique_project_reads=sorted(set(READS)),test_feature_label_reads=0,guard="sys.audit open allowlist",scope="current Python process; subprocess git reads metadata only"))
    files={p.relative_to(out).as_posix():sha(p) for p in out.rglob("*") if p.is_file()}
    manifest=dict(status="complete_phase2_frozen",run_id=args.run_id,finished_utc=datetime.now(timezone.utc).isoformat(),
                  interpreter=sys.executable,python=platform.python_version(),packages=versions,seed=SEED,cpu_threads=1,threadpools=pools,
                  inputs_sha256=hashes,outputs_sha256=files,execution_seconds=time.perf_counter()-start,
                  git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  git_dirty=subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True),
                  final_refit_performed=False,test_features_read=False,test_labels_read=False,packages_installed=False,
                  total_candidates=len(df),successful_candidates=int((df.status=="ok").sum()),skipped_candidates=int((df.status=="skipped").sum()))
    write_json(out/"experiment_manifest.json",manifest)
    print(json.dumps(dict(run_id=args.run_id,candidates=len(df),winners={ex:{k:v for k,v in frozen['winners'][ex]['overall'].items() if k in ('model','feature_set','validation_RMSE','validation_Log_Loss')} for ex in ('A','B')})),flush=True)


if __name__=="__main__":main()
