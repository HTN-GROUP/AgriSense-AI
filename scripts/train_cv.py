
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
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw" / "Crop_recommendation.csv"
DATA_PK = ROOT / "data" / "raw" / "Crop_recommendation_pk.csv"

MODEL_OUT = ROOT / "models" / "agrisense_crop_pipeline.joblib"
METRICS_OUT = ROOT / "models" / "cv_metrics.json"
CM_OUT = ROOT / "models" / "confusion_matrix.csv"

FEATURES = [
    "N", "P", "K", "temperature",
    "humidity", "ph", "rainfall"
]

# Same profiles and augmentation settings as app.py
PAKISTAN_CROP_PROFILES = {
    "wheat": (110, 55, 45, 17.5, 55.0, 7.3, 85.0),
    "sugarcane": (145, 65, 90, 28.5, 72.0, 7.0, 195.0),
    "mustard": (80, 45, 40, 19.0, 52.0, 7.1, 70.0),
    "barley": (75, 40, 38, 16.5, 50.0, 7.5, 65.0),
    "millet": (70, 35, 35, 30.0, 58.0, 7.2, 95.0),
    "sorghum": (82, 42, 40, 29.0, 60.0, 7.1, 110.0),
    "sunflower": (88, 50, 55, 24.0, 58.0, 7.0, 105.0),
    "potato": (125, 75, 110, 18.0, 68.0, 6.2, 120.0),
    "onion": (95, 52, 65, 22.5, 62.0, 6.8, 90.0),
    "tomato": (105, 62, 75, 24.0, 66.0, 6.5, 130.0),
    "dates": (65, 35, 95, 33.5, 42.0, 7.6, 55.0),
    "kinnow": (95, 48, 60, 21.5, 64.0, 6.9, 135.0),
    "almonds": (70, 38, 65, 16.0, 45.0, 7.4, 80.0),
}


def load_dataset() -> pd.DataFrame:
    if not DATA_RAW.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_RAW}")

    df = pd.read_csv(DATA_RAW)
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    required = FEATURES + ["label"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    rng = np.random.default_rng(42)
    extra_rows = []

    existing_crops = set(df["label"])

    for crop, (n_m, p_m, k_m, t_m, h_m, ph_m, r_m) in PAKISTAN_CROP_PROFILES.items():

        if crop in existing_crops:
            continue

        for _ in range(100):
            extra_rows.append({
                "N": float(np.clip(rng.normal(n_m, 12), 0, 300)),
                "P": float(np.clip(rng.normal(p_m, 8), 0, 300)),
                "K": float(np.clip(rng.normal(k_m, 10), 0, 350)),
                "temperature": float(np.clip(rng.normal(t_m, 2.5), -10, 60)),
                "humidity": float(np.clip(rng.normal(h_m, 7.0), 0, 100)),
                "ph": float(np.clip(rng.normal(ph_m, 0.35), 0, 14)),
                "rainfall": float(np.clip(rng.normal(r_m, 22.0), 0, 1000)),
                "label": crop,
            })

    if extra_rows:
        df = pd.concat(
            [df, pd.DataFrame(extra_rows)],
            ignore_index=True
        )

    df = df[required].copy()

    # Save the augmented dataset for reproducibility
    DATA_PK.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PK, index=False)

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
        (
            "model",
            RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])


def main() -> None:
    df = load_dataset()

    X = df[FEATURES]
    y = df["label"]

    print("Dataset rows:", len(df))
    print("Crop classes:", y.nunique())

    # 1. Split before fitting or cross-validation
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 2. Baseline model
    baseline = Pipeline([
        (
            "prep",
            ColumnTransformer([
                ("num", SimpleImputer(strategy="median"), FEATURES)
            ]),
        ),
        ("model", DummyClassifier(strategy="most_frequent")),
    ])

    baseline.fit(X_train, y_train)

    base_pred = baseline.predict(X_test)

    base_acc = accuracy_score(y_test, base_pred)
    base_f1 = f1_score(
        y_test, base_pred,
        average="macro",
        zero_division=0,
    )

    # 3. GridSearchCV on training data only
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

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

    total_combinations = int(
        np.prod([len(values) for values in param_grid.values()])
    )

    total_fits = total_combinations * cv.get_n_splits()

    # 4. Final held-out test evaluation
    best_pipe: Pipeline = search.best_estimator_

    test_pred = best_pipe.predict(X_test)

    test_acc = accuracy_score(y_test, test_pred)

    test_f1 = f1_score(
        y_test,
        test_pred,
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(
        y_test,
        test_pred,
        labels=best_pipe.classes_,
    )

    # Save confusion matrix
    CM_OUT.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        cm,
        index=best_pipe.classes_,
        columns=best_pipe.classes_,
    ).to_csv(CM_OUT)

    # 5. Save and reload complete Pipeline
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipe, MODEL_OUT)

    reloaded = joblib.load(MODEL_OUT)

    sample_row = X_test.iloc[[0]]

    sample_pred = reloaded.predict(sample_row)[0]

    sample_proba = float(
        reloaded.predict_proba(sample_row).max()
    )

    cv_test_gap = float(search.best_score_ - test_f1)

    # Save evaluation metrics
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
        "confusion_matrix_file": "confusion_matrix.csv",
    }

    METRICS_OUT.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    # Display results
    print("\n=== Baseline ===")
    print(f"Test Accuracy: {base_acc:.4f}")
    print(f"Test Macro F1: {base_f1:.4f}")

    print("\n=== GridSearchCV ===")
    print("Combinations:", total_combinations)
    print("Folds:", cv.get_n_splits())
    print("Total fits:", total_fits)
    print("Best parameters:", search.best_params_)
    print(f"Best CV Macro F1: {search.best_score_:.4f}")

    print("\n=== Held-Out Test Results ===")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Macro F1: {test_f1:.4f}")
    print(f"CV - Test F1 Gap: {cv_test_gap:+.4f}")

    print("\n=== Classification Report ===")
    print(classification_report(
        y_test,
        test_pred,
        zero_division=0,
    ))

    print("\n=== Joblib Reload Check ===")
    print("Model loaded successfully:", MODEL_OUT)
    print("Reloaded prediction:", sample_pred)
    print(f"Prediction probability: {sample_proba:.4f}")

    print("\nSaved files:")
    print(MODEL_OUT)
    print(METRICS_OUT)
    print(CM_OUT)


if __name__ == "__main__":
    main()
