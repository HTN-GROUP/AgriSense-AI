from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PK = ROOT / "data" / "raw" / "Crop_recommendation_pk.csv"
DATA_RAW = ROOT / "data" / "raw" / "Crop_recommendation.csv"
MODEL_OUT = ROOT / "models" / "agrisense_crop_pipeline.joblib"
METRICS_OUT = ROOT / "models" / "cv_metrics.json"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def load_dataset() -> pd.DataFrame:
    src = DATA_PK if DATA_PK.exists() else DATA_RAW
    if not src.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PK} or {DATA_RAW}")
    df = pd.read_csv(src)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                FEATURES,
            )
        ]
    )
    return Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)),
    ])


def main() -> None:
    df = load_dataset()
    X = df[FEATURES]
    y = df["label"]

    # 1. Held-out split FIRST (stratified, fixed random_state) before any fitting/CV
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Baseline (DummyClassifier) inside a Pipeline
    baseline = Pipeline([
        ("prep", ColumnTransformer([("num", SimpleImputer(strategy="median"), FEATURES)])),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])
    baseline.fit(X_train, y_train)
    base_pred = baseline.predict(X_test)
    base_acc = accuracy_score(y_test, base_pred)
    base_f1 = f1_score(y_test, base_pred, average="macro", zero_division=0)

    # 3. Cross-validated hyperparameter search on training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    param_grid = {
        "model__n_estimators": [150, 300],
        "model__max_depth": [None, 20],
        "model__min_samples_split": [2, 5],
    }
    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    total_combinations = int(np.prod([len(v) for v in param_grid.values()]))
    total_fits = total_combinations * cv.get_n_splits()

    # 4. Held-out test set evaluation (used once at the end)
    best_pipe: Pipeline = search.best_estimator_
    test_pred = best_pipe.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, test_pred, labels=best_pipe.classes_)

    # 5. Save & reload verification with joblib
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_OUT)
    reloaded = joblib.load(MODEL_OUT)

    sample_row = X_test.iloc[[0]]
    sample_pred = reloaded.predict(sample_row)[0]
    sample_proba = float(reloaded.predict_proba(sample_row).max())

    cv_test_gap = float(search.best_score_ - test_f1)

    metrics = {
        "rows": int(len(df)),
        "classes": int(y.nunique()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "baseline_test_accuracy": round(float(base_acc), 4),
        "baseline_test_macro_f1": round(float(base_f1), 4),
        "cv_folds": cv.get_n_splits(),
        "grid_combinations": total_combinations,
        "total_fits": total_fits,
        "best_params": search.best_params_,
        "best_cv_macro_f1": round(float(search.best_score_), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_macro_f1": round(float(test_f1), 4),
        "cv_minus_test_f1_gap": round(cv_test_gap, 4),
        "reload_check_prediction": str(sample_pred),
        "reload_check_max_proba": round(sample_proba, 4),
    }
    METRICS_OUT.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== Baseline (Dummy most_frequent) ===")
    print(f"Test Accuracy: {base_acc:.4f} | Test Macro F1: {base_f1:.4f}")
    print("\n=== GridSearchCV Summary ===")
    print(f"Combinations: {total_combinations} | Folds: {cv.get_n_splits()} | Total fits: {total_fits}")
    print(f"Best params: {search.best_params_}")
    print(f"Best CV Macro F1: {search.best_score_:.4f}")
    print("\n=== Held-Out Test Evaluation ===")
    print(f"Test Accuracy: {test_acc:.4f} | Test Macro F1: {test_f1:.4f}")
    print(f"CV - Test Macro F1 gap: {cv_test_gap:+.4f}")
    print(f"Confusion matrix shape: {cm.shape}")
    print(classification_report(y_test, test_pred, zero_division=0))
    print("=== Joblib Reload Check ===")
    print(f"Saved to {MODEL_OUT} -> reloaded prediction: {sample_pred} ({sample_proba*100:.1f}%)")


if __name__ == "__main__":
    main()