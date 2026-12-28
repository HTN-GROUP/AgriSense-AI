from __future__ import annotations

import pandas as pd


def generate_chat_reply(
    query: str,
    inputs: dict[str, float],
    result: dict | None,
    df: pd.DataFrame | None,
    prefer_urdu: bool = False,
) -> str:
    q = query.lower().strip()
    crop = result["primary_crop"].title() if result else None

    if any(k in q for k in ["ph", "acid", "alkaline", "mitti"]):
        ph_val = inputs.get("ph", 6.5)
        if prefer_urdu:
            return f"موجودہ مٹی کی pH **{ph_val:.2f}** ہے۔ زیادہ تر فصلوں کے لیے 6.0 سے 7.5 مناسب سمجھی جاتی ہے۔"
        return (
            f"Current Soil pH is **{ph_val:.2f}**. Most crops prefer ~6.0–7.5; "
            "alkaline soil (>7.8) may limit micronutrient uptake."
        )

    if any(k in q for k in ["npk", "nitrogen", "phosphorus", "potassium", "khad", "fertilizer"]):
        n, p, k = inputs.get("N", 0), inputs.get("P", 0), inputs.get("K", 0)
        return (
            f"Current NPK inputs: **N={n:.0f}**, **P={p:.0f}**, **K={k:.0f} kg/ha**. "
            "Split nitrogen applications and confirm deficiencies with a lab soil test before applying extra fertilizer."
        )

    if crop and any(k in q for k in ["crop", "why", "fasal", "recommend", "alternative"]):
        alts = ", ".join(
            f"{name.title()} ({prob*100:.1f}%)" if prob is not None else name.title()
            for name, prob in (result or {}).get("alternatives", [])
        )
        alt_line = f"\nAlternatives: {alts}" if alts else ""
        return f"Recommended crop based on your current values is **{crop}**.{alt_line}"

    rows_info = f"{len(df):,} rows" if df is not None else "dataset not loaded"
    return (
        f"AgriBot ready ({rows_info}). Ask about **pH**, **NPK/fertilizer**, "
        f"**recommended crop**, or **model accuracy**."
    )