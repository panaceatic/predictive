"""Train, tune, log and evaluate candidate models.

Reads the train/test splits produced by src.prepare_data (locally from
artifacts/data, or in GitHub Actions from the downloaded workflow artifact),
records EVERY hyper-parameter combination explored by GridSearchCV in
artifacts/experiment_log.csv, and saves the best model for deployment.
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

FEATURES = ["Engine rpm", "Lub oil pressure", "Fuel pressure",
            "Coolant pressure", "lub oil temp", "Coolant temp"]
TARGET = "Engine Condition"


def main(data_dir: str = "artifacts/data", out_dir: str = "artifacts"):
    data_dir, out = Path(data_dir), Path(out_dir)
    train_path, test_path = data_dir / "train.csv", data_dir / "test.csv"
    for p in (train_path, test_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found - run src.prepare_data first or download the workflow artifact.")
    print(f"Loading splits from {data_dir.resolve()}")
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    X_train, y_train = train[FEATURES], train[TARGET].astype(int)
    X_test, y_test = test[FEATURES], test[TARGET].astype(int)
    print(f"train={len(train)} rows, test={len(test)} rows")

    candidates = {
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=42),
            {"n_estimators": [100, 150], "learning_rate": [0.03, 0.05, 0.1],
             "max_depth": [2, 3], "subsample": [0.8, 1.0]}),
        "RandomForest": (
            RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            {"n_estimators": [200], "max_depth": [None, 12],
             "min_samples_leaf": [1, 2], "max_features": ["sqrt"]}),
        "ExtraTrees": (
            ExtraTreesClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            {"n_estimators": [200], "max_depth": [None, 12],
             "min_samples_leaf": [1, 2], "max_features": ["sqrt"]}),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows, log_rows, fitted = [], [], {}
    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(estimator, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_

        # --- experiment log: one row per parameter combination explored ---
        res = search.cv_results_
        for i, params in enumerate(res["params"]):
            log_rows.append({
                "model": name, "combination_id": i,
                "params": json.dumps(params, sort_keys=True),
                "cv_mean_f1": float(res["mean_test_score"][i]),
                "cv_std_f1": float(res["std_test_score"][i]),
                "rank_within_model": int(res["rank_test_score"][i]),
                "mean_fit_time_s": float(res["mean_fit_time"][i]),
                "is_best_for_model": bool(res["rank_test_score"][i] == 1),
            })

        pred = search.predict(X_test)
        prob = search.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name, "cv_best_f1": float(search.best_score_),
            "test_accuracy": float(accuracy_score(y_test, pred)),
            "test_precision": float(precision_score(y_test, pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, pred, zero_division=0)),
            "test_f1": float(f1_score(y_test, pred, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, prob)),
            "best_params": search.best_params_,
        })
        print(f"{name}: {len(res['params'])} combinations; best params={search.best_params_}; "
              f"CV F1={search.best_score_:.4f}; test F1={rows[-1]['test_f1']:.4f}")

    comparison = pd.DataFrame(rows).sort_values("cv_best_f1", ascending=False)
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]
    pred = best_model.predict(X_test)
    metrics = {
        "selected_model": best_name,
        "selection_metric": "5-fold cross-validation F1 on training split",
        "best_params": comparison.iloc[0]["best_params"],
        "combinations_evaluated": len(log_rows),
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision_class_1": float(precision_score(y_test, pred, zero_division=0)),
            "recall_class_1": float(recall_score(y_test, pred, zero_division=0)),
            "f1_class_1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1])),
        },
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "features": FEATURES, "target": TARGET,
        "label_note": "Confirm with the dataset owner whether 1 means maintenance required/faulty.",
    }
    out.mkdir(exist_ok=True)
    joblib.dump(best_model, out / "best_model.joblib")
    comparison.to_csv(out / "model_comparison.csv", index=False)
    pd.DataFrame(log_rows).to_csv(out / "experiment_log.csv", index=False)
    (out / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (out / "model_metadata.json").write_text(json.dumps(
        {"model": best_name, "features": FEATURES, "target": TARGET,
         "best_params": comparison.iloc[0]["best_params"]}, indent=2, default=str))
    print(f"Logged {len(log_rows)} parameter combinations to {out / 'experiment_log.csv'}")
    print(f"Best model ({best_name}) saved to {out / 'best_model.joblib'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="artifacts/data")
    ap.add_argument("--out-dir", default="artifacts")
    a = ap.parse_args()
    main(a.data_dir, a.out_dir)
