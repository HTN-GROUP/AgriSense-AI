from __future__ import annotations

from typing import Any
import pandas as pd

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

FEATURE_RANGES: dict[str, tuple[float, float, str]] = {
    "N": (0.0, 140.0, "kg/ha"),
    "P": (5.0, 145.0, "kg/ha"),
    "K": (5.0, 205.0, "kg/ha"),
    "temperature": (8.8, 43.7, "°C"),
    "humidity": (14.3, 99.9, "%"),
    "ph": (3.5, 9.9, "pH"),
    "rainfall": (20.2, 298.6, "mm"),
}


def predict_crop(pipeline: Any, inputs: dict[str, float]) -> dict[str, Any]:
    row = {col: float(inputs[col]) for col in FEATURE_COLS}
    X_df = pd.DataFrame([row], columns=FEATURE_COLS)

    primary_crop = str(pipeline.predict(X_df)[0])
    alternatives: list[tuple[str, float | None]] = []

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X_df)[0]
        classes = list(getattr(pipeline, "classes_", []))
        if classes and len(classes) == len(probs):
            ranked = sorted(
                zip(classes, probs),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            alternatives = [
                (str(crop_name), float(prob))
                for crop_name, prob in ranked[1:4]
            ]

    warnings: list[str] = []
    for col, (low, high, unit) in FEATURE_RANGES.items():
        val = row[col]
        if val < low or val > high:
            warnings.append(
                f"{col} ({val} {unit}) is outside typical training range [{low} – {high} {unit}]."
            )

    return {
        "primary_crop": primary_crop,
        "alternatives": alternatives,
        "range_warnings": warnings,
    }