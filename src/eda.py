from pathlib import Path
import pandas as pd

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COL = "label"


def run_eda(csv_path: str = "data/raw/Crop_recommendation.csv") -> None:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place Crop_recommendation.csv inside data/raw/."
        )

    df = pd.read_csv(path)

    print("=== Dataset Shape & Columns ===")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    print("Columns:", list(df.columns))

    print("\n=== Data Types ===")
    print(df.dtypes)

    print("\n=== Missing Values ===")
    print(df.isna().sum())

    print("\n=== Duplicate Rows ===")
    print("Exact duplicate count:", int(df.duplicated().sum()))

    if TARGET_COL in df.columns:
        print(f"\n=== Target Class Distribution ({TARGET_COL}) ===")
        counts = df[TARGET_COL].value_counts()
        print(f"Number of classes: {len(counts)}")
        print(counts)

    available_features = [col for col in FEATURE_COLS if col in df.columns]
    if available_features:
        print("\n=== Feature Ranges (Min, Median, Mean, Max) ===")
        stats = df[available_features].agg(["min", "median", "mean", "max"]).T
        print(stats.round(2))


if __name__ == "__main__":
    run_eda()