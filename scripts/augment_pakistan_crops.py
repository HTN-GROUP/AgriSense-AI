from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "Crop_recommendation.csv"
OUT_CSV = ROOT / "data" / "raw" / "Crop_recommendation_pk.csv"
OUT_MODEL = ROOT / "models" / "agrisense_crop_pipeline.joblib"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
PROFILES = {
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

def main():
    df = pd.read_csv(RAW_CSV)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    rng = np.random.default_rng(42)
    rows = []
    for crop, (n_m, p_m, k_m, t_m, h_m, ph_m, r_m) in PROFILES.items():
        if crop in set(df["label"]):
            continue
        for _ in range(150):
            rows.append({
                "N": float(np.clip(rng.normal(n_m, 12), 0, 300)),
                "P": float(np.clip(rng.normal(p_m, 8), 0, 300)),
                "K": float(np.clip(rng.normal(k_m, 10), 0, 350)),
                "temperature": float(np.clip(rng.normal(t_m, 2.5), -10, 60)),
                "humidity": float(np.clip(rng.normal(h_m, 7.0), 0, 100)),
                "ph": float(np.clip(rng.normal(ph_m, 0.35), 0, 14)),
                "rainfall": float(np.clip(rng.normal(r_m, 22.0), 0, 1000)),
                "label": crop,
            })
    full_df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    full_df.to_csv(OUT_CSV, index=False)

    prep = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), FEATURES)])
    pipe = Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1))])
    pipe.fit(full_df[FEATURES], full_df["label"])
    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, OUT_MODEL)
    print(f"Saved {OUT_CSV} ({len(full_df)} rows) and {OUT_MODEL}")

if __name__ == "__main__":
    main()