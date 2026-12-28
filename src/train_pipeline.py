from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COL = "label"


def build_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", numeric_pipe, numeric_features)],
        remainder="drop",
    )


def get_model_experiments(preprocessor: ColumnTransformer) -> dict[str, tuple[Pipeline, dict]]:
    experiments: dict[str, tuple[Pipeline, dict]] = {}

    lr_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    lr_grid = {
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__solver": ["lbfgs"],
    }
    experiments["Logistic Regression"] = (lr_pipe, lr_grid)

    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(random_state=42)),
        ]
    )
    rf_grid = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 15, 25],
        "classifier__min_samples_split": [2, 5],
    }
    experiments["Random Forest"] = (rf_pipe, rf_grid)

    svm_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", SVC(probability=True, random_state=42)),
        ]
    )
    svm_grid = {
        "classifier__C": [1.0, 10.0],
        "classifier__kernel": ["rbf"],
        "classifier__gamma": ["scale", "auto"],
    }
    experiments["SVM"] = (svm_pipe, svm_grid)

    return experiments


def main(data_path: str = "data/raw/Crop_recommendation.csv", output_dir: str = "models") -> None:
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preprocessor = build_preprocessor(FEATURE_COLS)
    experiments = get_model_experiments(preprocessor)

    best_name = ""
    best_estimator = None
    best_cv_f1 = -1.0
    cv_summary = []

    for name, (pipe, param_grid) in experiments.items():
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        cv_summary.append(
            {
                "model": name,
                "best_cv_macro_f1": round(float(search.best_score_), 4),
                "best_params": search.best_params_,
            }
        )
        if search.best_score_ > best_cv_f1:
            best_cv_f1 = float(search.best_score_)
            best_name = name
            best_estimator = search.best_estimator_

    print("=== Cross-Validation Comparison (Macro F1) ===")
    print(pd.DataFrame(cv_summary).to_string(index=False))
    print(f"\nSelected Best Model: {best_name} (CV Macro F1 = {best_cv_f1:.4f})")

    y_pred = best_estimator.predict(X_test)
    print("\n=== Held-Out Test Set Metrics ===")
    print(f"Accuracy       : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision Macro: {precision_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Recall Macro   : {recall_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
    print(f"F1 Macro       : {f1_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    artifact_file = out_path / "best_crop_pipeline.joblib"
    joblib.dump(best_estimator, artifact_file)
    print(f"\nSaved best fitted pipeline to: {artifact_file}")


if __name__ == "__main__":
    main()