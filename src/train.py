from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold

FEATURES = [
    "Engine rpm", "Lub oil pressure", "Fuel pressure",
    "Coolant pressure", "lub oil temp", "Coolant temp"
]
TARGET = "Engine Condition"

def main():
    train = pd.read_csv("artifacts/data/train.csv")
    test = pd.read_csv("artifacts/data/test.csv")
    X_train, y_train = train[FEATURES], train[TARGET].astype(int)
    X_test, y_test = test[FEATURES], test[TARGET].astype(int)

    candidates = {
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=42),
            {"n_estimators": [100, 150], "learning_rate": [0.03, 0.05, 0.1],
             "max_depth": [2, 3], "subsample": [0.8, 1.0]}
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            {"n_estimators": [200], "max_depth": [None, 12],
             "min_samples_leaf": [1, 2], "max_features": ["sqrt"]}
        ),
        "ExtraTrees": (
            ExtraTreesClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
            {"n_estimators": [200], "max_depth": [None, 12],
             "min_samples_leaf": [1, 2], "max_features": ["sqrt"]}
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(estimator, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        pred = search.predict(X_test)
        prob = search.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name, "cv_best_f1": float(search.best_score_),
            "test_accuracy": float(accuracy_score(y_test, pred)),
            "test_precision": float(precision_score(y_test, pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, pred, zero_division=0)),
            "test_f1": float(f1_score(y_test, pred, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, prob)),
            "best_params": search.best_params_
        })
        print(f"{name}: CV F1={search.best_score_:.4f}; test F1={rows[-1]['test_f1']:.4f}")

    comparison = pd.DataFrame(rows).sort_values("cv_best_f1", ascending=False)
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]
    pred = best_model.predict(X_test)
    metrics = {
        "selected_model": best_name,
        "selection_metric": "5-fold cross-validation F1 on training split",
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision_class_1": float(precision_score(y_test, pred, zero_division=0)),
            "recall_class_1": float(recall_score(y_test, pred, zero_division=0)),
            "f1_class_1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1]))
        },
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "features": FEATURES,
        "target": TARGET,
        "label_note": "Confirm with the dataset owner whether 1 means maintenance required/faulty."
    }
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(best_model, "artifacts/best_model.joblib")
    comparison.to_csv("artifacts/model_comparison.csv", index=False)
    with open("artifacts/evaluation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    with open("artifacts/model_metadata.json", "w") as f:
        json.dump({"model": best_name, "features": FEATURES, "target": TARGET}, f, indent=2)
    print("Best model saved to artifacts/best_model.joblib")

if __name__ == "__main__":
    main()
