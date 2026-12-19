from __future__ import annotations

import base64, hashlib, hmac, io, json, re, secrets, sqlite3
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="AgriSense AI", page_icon=":material/agriculture:", layout="wide")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "Crop_recommendation.csv"
MODEL = ROOT / "models" / "agrisense_crop_pipeline.joblib"
DB = ROOT / "data" / "agrisense_users.db"
BG_IMAGE = ROOT / "agrisense_farm_background.jpg"
BG_DATA_URI = ("data:image/jpeg;base64," + base64.b64encode(BG_IMAGE.read_bytes()).decode("ascii")) if BG_IMAGE.exists() else ""

THEMES = {
    "Dark Neon": {
        "bg": "#0B120E",
        "surface": "#121D16",
        "surface_2": "#18271D",
        "input_bg": "#0A110D",
        "sidebar_bg": "linear-gradient(180deg, #0D1812 0%, #09110D 100%)",
        "accent": "#7CFF6B",
        "accent_soft": "rgba(124, 255, 107, 0.16)",
        "accent_border": "rgba(124, 255, 107, 0.42)",
        "primary_btn": "linear-gradient(110deg, #1E6B38, #7CFF6B)",
        "primary_btn_text": "#07120A",
        "heading": "#FFFFFF",
        "ink": "#F2F8F3",
        "muted": "#A9BEB0",
        "line": "rgba(124, 255, 107, 0.22)",
        "alert_bg": "#122619",
        "alert_text": "#E7F9EC",
        "overlay_grad": "linear-gradient(90deg, rgba(7, 15, 10, 0.94) 0%, rgba(14, 34, 21, 0.78) 60%, rgba(124, 255, 107, 0.14) 100%)",
        "bg_tint": "linear-gradient(rgba(9,16,12,.90), rgba(9,16,12,.96))",
        "chart_bar": "#7CFF6B",
        "chart_label": "#DCECE1",
        "chart_title": "#A9BEB0",
    },
    "Light": {
        "bg": "#F5F6EF",
        "surface": "#FFFFFF",
        "surface_2": "#EAF1E8",
        "input_bg": "#FFFFFF",
        "sidebar_bg": "linear-gradient(180deg, #123D2B 0%, #1B553A 100%)",
        "accent": "#2E7D4B",
        "accent_soft": "#E4F1E8",
        "accent_border": "#88B999",
        "primary_btn": "linear-gradient(110deg, #153D2B, #367A50)",
        "primary_btn_text": "#FFFFFF",
        "heading": "#153D2B",
        "ink": "#223328",
        "muted": "#5B6E61",
        "line": "#DCE6DB",
        "alert_bg": "#E9F4EC",
        "alert_text": "#153D2B",
        "overlay_grad": "linear-gradient(90deg, rgba(11,43,28,.93) 0%, rgba(21,61,43,.76) 56%, rgba(21,61,43,.24) 100%)",
        "bg_tint": "linear-gradient(rgba(245,246,239,.91), rgba(245,246,239,.95))",
        "chart_bar": "#367A50",
        "chart_label": "#223328",
        "chart_title": "#5B6E61",
    },
    "Dark": {
        "bg": "#0E1411",
        "surface": "#16201A",
        "surface_2": "#1F2C24",
        "input_bg": "#0C120E",
        "sidebar_bg": "linear-gradient(180deg, #101914 0%, #0B110E 100%)",
        "accent": "#4ADE80",
        "accent_soft": "rgba(74, 222, 128, 0.14)",
        "accent_border": "rgba(74, 222, 128, 0.36)",
        "primary_btn": "linear-gradient(110deg, #166534, #4ADE80)",
        "primary_btn_text": "#07130B",
        "heading": "#F3F7F4",
        "ink": "#E6EFE8",
        "muted": "#9EB0A4",
        "line": "rgba(255, 255, 255, 0.12)",
        "alert_bg": "#15251B",
        "alert_text": "#DCFCE7",
        "overlay_grad": "linear-gradient(90deg, rgba(10,16,12,.94) 0%, rgba(20,34,25,.78) 60%, rgba(74,222,128,.10) 100%)",
        "bg_tint": "linear-gradient(rgba(14,20,17,.92), rgba(14,20,17,.96))",
        "chart_bar": "#4ADE80",
        "chart_label": "#E6EFE8",
        "chart_title": "#9EB0A4",
    },
}

# feature: (label, unit, min, max, step, default)
META = {
    "N": ("Nitrogen", "kg/ha", 0.0, 300.0, 1.0, 90.0),
    "P": ("Phosphorus", "kg/ha", 0.0, 300.0, 1.0, 42.0),
    "K": ("Potassium", "kg/ha", 0.0, 350.0, 1.0, 43.0),
    "temperature": ("Temperature", "°C", -10.0, 60.0, 0.1, 21.0),
    "humidity": ("Humidity", "%", 0.0, 100.0, 0.1, 82.0),
    "ph": ("Soil pH", "pH", 0.0, 14.0, 0.05, 6.5),
    "rainfall": ("Rainfall", "mm", 0.0, 1000.0, 0.5, 203.0),
}
F = list(META)
DEFAULTS = {f: m[5] for f, m in META.items()}
PRESETS = {
    "Start from defaults": DEFAULTS,
    "Rice-like field": dict(N=85, P=48, K=41, temperature=23.5, humidity=82, ph=6.4, rainfall=235),
    "Chickpea-like field": dict(N=40, P=68, K=80, temperature=18.8, humidity=17, ph=7.3, rainfall=80),
    "Banana-like field": dict(N=100, P=82, K=50, temperature=27.3, humidity=80, ph=6.0, rainfall=105),
    "Cotton-like field": dict(N=118, P=46, K=20, temperature=24.5, humidity=79, ph=6.9, rainfall=82),
}
URDU = {"rice": "چاول", "maize": "مکئی", "chickpea": "چنا", "kidneybeans": "راجما", "pigeonpeas": "ارہر",
        "mothbeans": "موٹھ", "mungbean": "مونگ", "blackgram": "ماش", "lentil": "مسور", "pomegranate": "انار",
        "banana": "کیلا", "mango": "آم", "grapes": "انگور", "watermelon": "تربوز", "muskmelon": "خربوزہ",
        "apple": "سیب", "orange": "مالٹا", "papaya": "پپیتا", "coconut": "ناریل", "cotton": "کپاس",
        "jute": "پٹ سن", "coffee": "کافی"}


def current_theme() -> dict[str, str]:
    name = st.session_state.get("theme", "Dark Neon")
    return THEMES.get(name, THEMES["Dark Neon"])


def inject_theme_css() -> None:
    t = current_theme()
    is_neon = st.session_state.get("theme", "Dark Neon") == "Dark Neon"
    glow = "0 0 18px rgba(124, 255, 107, 0.28)" if is_neon else "0 8px 20px rgba(21, 61, 43, 0.14)"
    bg_rule = (
        f'.stApp, [data-testid="stAppViewContainer"] {{ background-image: {t["bg_tint"]}, url("{BG_DATA_URI}") !important; '
        f'background-size: cover !important; background-position: center !important; background-attachment: fixed !important; }}'
        if BG_DATA_URI else ""
    )
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {{
      --bg: {t["bg"]};
      --surface: {t["surface"]};
      --surface-2: {t["surface_2"]};
      --input-bg: {t["input_bg"]};
      --accent: {t["accent"]};
      --accent-soft: {t["accent_soft"]};
      --accent-border: {t["accent_border"]};
      --ink: {t["ink"]};
      --muted: {t["muted"]};
      --line: {t["line"]};
    }}

    html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"] {{
      font-family: "DM Sans", sans-serif !important;
      color: var(--ink) !important;
      background: var(--bg) !important;
    }}
    {bg_rule}
    [data-testid="stMain"] {{ background: transparent !important; }}
    .block-container {{ max-width: 1480px; padding: 1.75rem 2.25rem 3.5rem; }}
    h1, h2, h3, h4 {{ font-family: "Manrope", sans-serif !important; color: {t["heading"]} !important; letter-spacing: -.025em; }}
    [data-testid="stHeader"] {{ background: transparent !important; backdrop-filter: blur(10px); }}

    /* Sidebar */
    [data-testid="stSidebar"] {{ background: {t["sidebar_bg"]} !important; border-right: 1px solid var(--line) !important; }}
    [data-testid="stSidebar"] *, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {{ color: #F2F8F3 !important; }}
    [data-testid="stSidebarNav"] a {{ border-radius: 12px; margin: 3px 8px; color: #D5E4DA !important; font-weight: 600; }}
    [data-testid="stSidebarNav"] a[aria-current="page"] {{
      background: rgba(124, 255, 107, 0.18) !important;
      border: 1px solid rgba(124, 255, 107, 0.45) !important;
      color: #FFFFFF !important;
      font-weight: 800 !important;
    }}

    /* Cards & Forms */
    [data-testid="stMetric"] {{
      background: var(--surface) !important; border: 1px solid var(--line) !important;
      border-radius: 18px; padding: 18px 20px;
    }}
    [data-testid="stMetricLabel"] {{ color: var(--muted) !important; font-weight: 700 !important; }}
    [data-testid="stMetricValue"] {{ color: var(--accent) !important; font-weight: 800 !important; }}
    [data-testid="stVerticalBlockBorderWrapper"], [data-testid="stForm"], [data-testid="stChatMessage"] {{
      background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 18px !important;
    }}

    /* Inputs & Autofill */
    .stTextInput label, .stNumberInput label, .stSelectbox label,
    .stTextArea label, .stMultiSelect label, .stFileUploader label {{ color: var(--ink) !important; font-weight: 700 !important; }}
    .stTextInput input, .stNumberInput input, .stTextArea textarea,
    [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {{
      background: var(--input-bg) !important; color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
      caret-color: var(--accent) !important; border: 1px solid var(--accent-border) !important; border-radius: 12px !important; min-height: 46px;
    }}
    input:-webkit-autofill, input:-webkit-autofill:hover, input:-webkit-autofill:focus, textarea:-webkit-autofill {{
      -webkit-box-shadow: 0 0 0 1000px var(--input-bg) inset !important;
      -webkit-text-fill-color: var(--ink) !important;
      border: 1px solid var(--accent) !important;
    }}
    [data-baseweb="select"] > div {{
      background: var(--input-bg) !important; color: var(--ink) !important; border-color: var(--accent-border) !important; border-radius: 12px !important;
    }}

    /* Segmented control */
    [data-testid="stSegmentedControl"] button {{
      background: var(--input-bg) !important; color: var(--muted) !important; border: 1px solid var(--line) !important;
    }}
    [data-testid="stSegmentedControl"] button[aria-pressed="true"] {{
      background: var(--accent-soft) !important; color: var(--accent) !important; border-color: var(--accent) !important; font-weight: 800 !important;
    }}

    /* File uploader */
    [data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {{
      background: var(--input-bg) !important; border: 1.5px dashed var(--accent-border) !important; border-radius: 16px !important;
    }}
    [data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploader"] button {{
      background: {t["primary_btn"]} !important; color: {t["primary_btn_text"]} !important;
      -webkit-text-fill-color: {t["primary_btn_text"]} !important; font-weight: 800 !important; border: none !important;
    }}

    /* Buttons */
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
      border-radius: 12px !important; min-height: 2.9rem; font-weight: 800 !important;
      background: var(--surface-2) !important; color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
      border: 1px solid var(--accent-border) !important; opacity: 1 !important;
    }}
    .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {{
      background: {t["primary_btn"]} !important; color: {t["primary_btn_text"]} !important;
      -webkit-text-fill-color: {t["primary_btn_text"]} !important; border: none !important; box-shadow: {glow};
    }}

    /* Alerts & Tables */
    [data-testid="stAlert"] {{
      background: {t["alert_bg"]} !important; border: 1px solid var(--accent-border) !important; border-radius: 14px !important;
    }}
    [data-testid="stAlert"] * {{ color: {t["alert_text"]} !important; -webkit-text-fill-color: {t["alert_text"]} !important; }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{ border: 1px solid var(--line) !important; border-radius: 14px !important; overflow: hidden; }}

    /* Custom blocks */
    .agri-hero, .agri-chat-hero {{
      min-height: 240px; display: flex; flex-direction: column; justify-content: center;
      background: {t["overlay_grad"]}, url("https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=2000&q=88") center/cover;
      border: 1px solid var(--accent-border); border-radius: 22px; padding: 34px 38px; margin-bottom: 22px;
    }}
    .agri-hero h2, .agri-chat-hero h2 {{ color: #FFFFFF !important; }}
    .agri-hero p, .agri-chat-hero p {{ color: #EAF3E9 !important; }}
    .agri-eyebrow, .auth-kicker {{ color: var(--accent) !important; font-size: .72rem; letter-spacing: .16em; text-transform: uppercase; font-weight: 800; margin-bottom: 10px; }}
    .agri-section {{ display: flex; align-items: center; justify-content: space-between; margin: 22px 0 12px; }}
    .agri-section small {{ color: var(--accent); font-size: .7rem; letter-spacing: .1em; font-weight: 800; }}
    .agri-feature-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 16px; margin: 12px 0 20px; }}
    .agri-feature {{ background: var(--surface); border: 1px solid var(--line); border-radius: 18px; overflow: hidden; }}
    .agri-feature img {{ width: 100%; height: 168px; object-fit: cover; display: block; }}
    .agri-feature-body {{ padding: 16px 18px; }}
    .agri-feature-tag {{ color: var(--accent); font-size: .68rem; text-transform: uppercase; font-weight: 800; }}
    .agri-feature p {{ color: var(--muted); font-size: .84rem; margin: 6px 0 0; }}
    .agri-info-strip {{ display: flex; gap: 14px; background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 16px 18px; margin-bottom: 18px; color: var(--muted); }}
    .agri-crop, .crop {{ font-family: "Manrope", sans-serif; font-size: 2.2rem; font-weight: 800; color: var(--accent); margin: 4px 0 8px; }}
    .agri-pill {{ display: inline-block; background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-border); border-radius: 999px; padding: 5px 12px; font-size: .76rem; font-weight: 800; }}
    .agri-goal {{ background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.18); border-radius: 14px; padding: 13px; margin: 10px 0 14px; }}
    .agri-goal-track {{ height: 6px; background: rgba(255,255,255,0.16); border-radius: 20px; overflow: hidden; margin-top: 8px; }}
    .agri-goal-track span {{ display: block; width: 42%; height: 100%; background: var(--accent); box-shadow: {glow}; }}

    .auth-visual {{
      min-height: 600px; border-radius: 24px; padding: 36px; display: flex; flex-direction: column; justify-content: space-between;
      background: linear-gradient(180deg, rgba(7,15,10,.35), rgba(7,15,10,.92)),
        url("https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1500&q=88") center/cover;
      border: 1px solid var(--accent-border);
    }}
    .auth-chip {{ display: inline-flex; padding: 6px 12px; border: 1px solid var(--accent-border); background: var(--accent-soft); border-radius: 99px; color: var(--accent); font-size: .72rem; font-weight: 800; margin-bottom: 12px; }}
    .auth-stat-row {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 20px; }}
    .auth-stat {{ background: rgba(10,18,13,.82); border: 1px solid var(--accent-border); border-radius: 13px; padding: 12px 14px; min-width: 118px; color: #fff; }}
    .auth-stat b {{ display: block; color: var(--accent); }}
    .auth-sub {{ color: var(--muted); font-size: .9rem; margin-bottom: 16px; }}
    .auth-note {{ background: var(--input-bg); border: 1px solid var(--line); border-radius: 12px; padding: 11px 13px; color: var(--muted); font-size: .78rem; margin-top: 14px; }}
    .agri-chat-hint {{ background: var(--surface); border: 1px solid var(--line); padding: 12px 15px; border-radius: 13px; color: var(--accent); margin-bottom: 14px; }}
    .agri-chat-side {{ background: var(--surface); border: 1px solid var(--line); border-radius: 20px; padding: 20px; }}
    .agri-goal-item {{ background: var(--input-bg); border: 1px solid var(--line); border-radius: 13px; padding: 12px; margin: 9px 0; }}
    .agri-goal-item b {{ color: var(--accent); display: block; font-size: .85rem; }}
    .agri-goal-item span {{ color: var(--muted); font-size: .78rem; }}
    .urdu {{ font-family: "Noto Nastaliq Urdu", serif; font-size: 1.35rem; direction: rtl; color: var(--accent); }}

    @media (max-width: 900px) {{ .agri-feature-grid {{ grid-template-columns: 1fr; }} }}
    </style>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------- storage
def con():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS users(email TEXT PRIMARY KEY, full_name TEXT NOT NULL, password TEXT NOT NULL)")
    c.execute("CREATE TABLE IF NOT EXISTS predictions(id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT, created_at TEXT, crop TEXT, input_json TEXT)")
    try:
        c.execute("ALTER TABLE predictions ADD COLUMN confidence REAL")
    except sqlite3.OperationalError:
        pass
    return c


def pw_hash(pw, salt=None):
    salt = salt or secrets.token_hex(8)
    return f"{salt}${hashlib.pbkdf2_hmac('sha256', pw.encode(), salt.encode(), 120_000).hex()}"


def signup(name, email, pw):
    if not name.strip() or not re.match(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) or len(pw) < 8:
        return "Enter your name, a valid email and a password of at least 8 characters."
    try:
        with con() as c:
            c.execute("INSERT INTO users VALUES(?,?,?)", (email.strip().lower(), name.strip(), pw_hash(pw)))
    except sqlite3.IntegrityError:
        return "That email already has an account. Use Log in instead."


def login(email, pw):
    email = email.strip().lower()
    with con() as c:
        row = c.execute("SELECT full_name,password FROM users WHERE email=?", (email,)).fetchone()
        if not row:
            return None
        name, stored = row
        if "$" in stored:
            salt = stored.split("$")[0]
            ok = hmac.compare_digest(stored, pw_hash(pw, salt))
        else:
            ok = hmac.compare_digest(stored, pw)
            if ok:
                c.execute("UPDATE users SET password=? WHERE email=?", (pw_hash(pw), email))
    return (name, email) if ok else None


def save_prediction(values, res):
    row = {"Date": datetime.now().strftime("%Y-%m-%d %H:%M"), "Crop": res["crop"].title(),
           "Confidence": round(res["confidence"] * 100, 1), **values}
    email = st.session_state.email
    if email:
        with con() as c:
            c.execute("INSERT INTO predictions(email,created_at,crop,input_json,confidence) VALUES(?,?,?,?,?)",
                      (email, row["Date"], res["crop"], json.dumps(values), res["confidence"] * 100))
    else:
        st.session_state.guest_history.append(row)


def history() -> pd.DataFrame:
    if not st.session_state.email:
        return pd.DataFrame(st.session_state.guest_history)
    with con() as c:
        rows = c.execute("SELECT created_at,crop,confidence,input_json FROM predictions WHERE email=? ORDER BY id DESC",
                         (st.session_state.email,)).fetchall()
    return pd.DataFrame([{"Date": d, "Crop": cr.title(), "Confidence": cf, **json.loads(j)} for d, cr, cf, j in rows])


# ---------------------------------------------------------------- model
@st.cache_data
def load_data():
    if not DATA.exists():
        return None
    d = pd.read_csv(DATA)
    return d if "label" in d.columns and set(F) <= set(d.columns) else None


def new_pipe():
    prep = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), F)])
    return Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1))])


@st.cache_resource
def get_model():
    d = load_data()
    if MODEL.exists():
        try:
            return joblib.load(MODEL)
        except Exception:
            pass
    pipe = new_pipe().fit(d[F], d["label"])
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL)
    return pipe


@st.cache_data
def evaluate():
    d = load_data()
    xtr, xte, ytr, yte = train_test_split(d[F], d["label"], test_size=.2, random_state=42, stratify=d["label"])
    pipe = new_pipe().fit(xtr, ytr)
    pred = pipe.predict(xte)
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=[META[f][0] for f in F]).sort_values(ascending=False)
    return dict(acc=accuracy_score(yte, pred), f1=f1_score(yte, pred, average="macro"), y=yte.values, pred=pred, imp=imp)


def predict(values):
    p = get_model().predict_proba(pd.DataFrame([{f: float(values[f]) for f in F}]))[0]
    cls, order = get_model().classes_, np.argsort(p)[::-1]
    return {"crop": str(cls[order[0]]), "confidence": float(p[order[0]]),
            "top": [(str(cls[i]), float(p[i])) for i in order[:5]]}


def run(values):
    st.session_state.inputs, st.session_state.result = values, predict(values)
    save_prediction(values, st.session_state.result)


def match_label(res):
    c, gap = res["confidence"], res["confidence"] - res["top"][1][1]
    if c >= .8 and gap >= .4: return "Strong match", "success"
    if c >= .5: return "Likely match", "info"
    return "Several crops fit about equally well", "warning"


def field_vs_crop(values, crop):
    g = load_data().query("label == @crop")[F]
    rows = []
    for f in F:
        lo, hi = g[f].quantile(.1), g[f].quantile(.9)
        v = values[f]
        rows.append({"Measure": f"{META[f][0]} ({META[f][1]})", "Your value": round(v, 2),
                     "Typical range": f"{lo:.1f} – {hi:.1f}",
                     "Status": "Within range" if lo <= v <= hi else ("Below range" if v < lo else "Above range")})
    return pd.DataFrame(rows)


def range_warnings(values):
    d = load_data()
    return [f"{META[f][0]} of {values[f]:g} is outside the {d[f].min():g}–{d[f].max():g} seen in training data."
            for f in F if not d[f].min() <= values[f] <= d[f].max()]


def pdf_bytes(values, res):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    out = io.BytesIO(); c = canvas.Canvas(out, pagesize=A4); w, h = A4
    c.setFillColorRGB(.12, .36, .23); c.rect(0, h - 90, w, 90, fill=1, stroke=0)
    c.setFillColorRGB(1, 1, 1); c.setFont("Helvetica-Bold", 20); c.drawString(48, h - 56, "AgriSense AI - Crop recommendation")
    c.setFillColorRGB(.1, .1, .1); c.setFont("Helvetica-Bold", 16); c.drawString(48, h - 130, f"Recommended crop: {res['crop'].title()}")
    c.setFont("Helvetica", 11); c.drawString(48, h - 150, f"Model confidence: {res['confidence']*100:.1f}%   |   {datetime.now():%d %b %Y, %H:%M}")
    y = h - 190; c.setFont("Helvetica-Bold", 12); c.drawString(48, y, "Your field"); c.setFont("Helvetica", 11)
    for r in field_vs_crop(values, res["crop"]).itertuples(index=False):
        y -= 18; c.drawString(56, y, f"{r[0]}: {r[1]}   (typical {r[2]}, {r[3].lower()})")
    y -= 30; c.setFont("Helvetica-Bold", 12); c.drawString(48, y, "Other crops the model considered"); c.setFont("Helvetica", 11)
    for name, p in res["top"][1:]:
        y -= 18; c.drawString(56, y, f"{name.title()}: {p*100:.1f}%")
    c.setFont("Helvetica-Oblique", 9); c.drawString(48, 40, "Educational decision support. Confirm with a soil laboratory and a local agronomist.")
    c.save(); return out.getvalue()


def extract(upload):
    raw, name = upload.getvalue(), upload.name.lower()
    try:
        if name.endswith((".txt", ".csv")):
            text = raw.decode("utf-8", errors="ignore")
        elif name.endswith(".pdf"):
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(raw)).pages)
        else:
            import pytesseract
            from PIL import Image
            text = pytesseract.image_to_string(Image.open(io.BytesIO(raw)))
    except Exception:
        return {}, "This file couldn't be read. Enter the values by hand below."
    pats = {"N": r"(?:nitrogen|\bN)\s*[:=]?\s*(\d+(?:\.\d+)?)", "P": r"(?:phosphorus|\bP)\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "K": r"(?:potassium|\bK)\s*[:=]?\s*(\d+(?:\.\d+)?)", "temperature": r"temp(?:erature)?\s*[:=]?\s*(-?\d+(?:\.\d+)?)",
            "humidity": r"humidity\s*[:=]?\s*(\d+(?:\.\d+)?)", "ph": r"pH\s*[:=]?\s*(\d+(?:\.\d+)?)",
            "rainfall": r"rainfall\s*[:=]?\s*(\d+(?:\.\d+)?)"}
    found = {k: float(m.group(1)) for k, p in pats.items() if (m := re.search(p, text, re.I))}
    return found, f"Found {len(found)} of 7 values. Check each one before predicting."


# ---------------------------------------------------------------- shared widgets
def bars(df, x, y, title, fmt=",.0f", height=None):
    t = current_theme()
    ch = alt.Chart(df).mark_bar(color=t["chart_bar"], cornerRadiusEnd=3).encode(
        x=alt.X(x, title=title, axis=alt.Axis(grid=True, format=fmt, labelColor=t["chart_label"], titleColor=t["chart_title"])),
        y=alt.Y(y, sort="-x", title=None, axis=alt.Axis(labelColor=t["chart_label"])),
        tooltip=[y, alt.Tooltip(x, format=fmt)])
    return ch.configure_view(strokeOpacity=0).properties(height=height or max(120, 28 * len(df)))


def input_form(key, base, cta):
    v = {}
    sig = "_".join(f"{float(base[f]):.2f}" for f in F)
    with st.form(key):
        cols = st.columns(4)
        for i, f in enumerate(F):
            lab, unit, lo, hi, step, _ = META[f]
            v[f] = cols[i % 4].number_input(f"{lab} ({unit})", lo, hi, float(min(max(base[f], lo), hi)), step, key=f"{key}_{f}_{sig}")
        go = st.form_submit_button(cta, type="primary")
    return v, go


def show_result(values, res):
    if not res:
        st.info("No recommendation yet. Enter your field readings and select Get recommendation.")
        return
    crop = res["crop"]
    label, kind = match_label(res)
    with st.container(border=True):
        st.caption("Best match for your field")
        st.markdown(f'<div class="crop">{crop.title()}</div>', unsafe_allow_html=True)
        if st.session_state.urdu and crop in URDU:
            st.markdown(f'<div class="urdu">{URDU[crop]}</div>', unsafe_allow_html=True)
        getattr(st, kind)(f"**{label}.** The model gives {crop.title()} {res['confidence']*100:.0f}% of its probability. "
                          "This is a model score, not a chance of success in the field.")
        for w in range_warnings(values):
            st.warning(w)
    a, b = st.columns([1, 1.25], gap="large")
    with a:
        st.subheader("Other crops considered")
        top = pd.DataFrame([(c.title(), p * 100) for c, p in res["top"]], columns=["Crop", "Probability (%)"])
        st.altair_chart(bars(top, "Probability (%)", "Crop", "Probability (%)", ".0f"), use_container_width=True)
    with b:
        st.subheader(f"Your field compared with typical {crop.title()} fields")
        st.dataframe(field_vs_crop(values, crop), hide_index=True, use_container_width=True)
        st.caption("Typical range = the middle 80% of training records for this crop.")
    st.download_button("Download PDF report", pdf_bytes(values, res), "AgriSense_report.pdf", "application/pdf", icon=":material/download:")


# ---------------------------------------------------------------- pages
def page_dashboard():
    h, ev = history(), evaluate()
    t = current_theme()
    st.markdown(f"""
    <div class="agri-hero">
      <div class="agri-eyebrow">AGRISENSE INTELLIGENCE / OVERVIEW</div>
      <h2>Grow Smarter, Farm Better.</h2>
      <p>Welcome back, {st.session_state.name.split()[0]}. Turn field data into clearer crop decisions with one connected workspace.</p>
    </div>""", unsafe_allow_html=True)
    c = st.columns(4, gap="medium")
    c[0].metric("Total recommendations", f"{len(h):,}")
    c[1].metric("Latest crop", h["Crop"].iloc[0] if len(h) else "—")
    c[2].metric("Avg. model confidence", f"{h['Confidence'].mean():.1f}%" if len(h) else "—")
    c[3].metric("Model accuracy", f"{ev['acc']*100:.1f}%")

    st.markdown('<div class="agri-section"><h3>Modern agriculture technology</h3><small>SMART FARMING / FIELD OPERATIONS</small></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="agri-feature-grid">
      <article class="agri-feature">
        <img src="https://images.unsplash.com/photo-1782852666003-e4aaedb6a29d?auto=format&fit=crop&w=900&q=85" alt="Agricultural tractor spraying a crop field">
        <div class="agri-feature-body">
          <div class="agri-feature-tag">01 / Field operations</div>
          <h4>Precision crop spraying</h4>
          <p>Modern boom sprayers help cover crop rows evenly. Correct calibration and local label directions remain essential.</p>
        </div>
      </article>
      <article class="agri-feature">
        <img src="https://images.unsplash.com/photo-1717992609715-c4fdae4faadf?auto=format&fit=crop&w=900&q=85" alt="Aerial view of tractor working in a field">
        <div class="agri-feature-body">
          <div class="agri-feature-tag">02 / Smart machinery</div>
          <h4>Mechanised farming</h4>
          <p>Tractors and field equipment support timely land preparation, planting and crop management operations.</p>
        </div>
      </article>
      <article class="agri-feature">
        <img src="https://images.unsplash.com/photo-1760635190909-14dda99fae73?auto=format&fit=crop&w=900&q=85" alt="Tractor and agricultural field at morning">
        <div class="agri-feature-body">
          <div class="agri-feature-tag">03 / Farm monitoring</div>
          <h4>Field observation</h4>
          <p>Regular field checks and soil-test records help farmers track crop conditions and make informed decisions.</p>
        </div>
      </article>
    </div>
    <div class="agri-info-strip">
      <div style="font-size:22px;">📋</div>
      <div><b>Soil report to crop recommendation</b><br>
      <span>Upload a soil report, confirm the extracted NPK, pH and weather values, then run the model. Treat its output as educational decision support and confirm field decisions with a qualified local agriculture professional.</span></div>
    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown('<div class="agri-section"><h3>Latest field recommendation</h3><small>YOUR MOST RECENT RESULT</small></div>', unsafe_allow_html=True)
        if st.session_state.result:
            r = st.session_state.result
            st.markdown(f'<div style="background:{t["surface"]};border:1px solid {t["accent_border"]};border-radius:18px;padding:22px 24px;"><div style="font-size:.72rem;text-transform:uppercase;letter-spacing:.1em;color:{t["accent"]};font-weight:800;">Best crop match</div><div class="agri-crop">{r["crop"].title()}</div><span class="agri-pill">{match_label(r)[0]} · {r["confidence"]*100:.1f}% model score</span><p style="margin:13px 0 0;color:{t["muted"]};font-size:.86rem;">Based on seven soil and weather measurements entered for your field.</p></div>', unsafe_allow_html=True)
            st.dataframe(field_vs_crop(st.session_state.inputs, r["crop"]), hide_index=True, use_container_width=True)
        else:
            with st.container(border=True):
                st.markdown("**Your first recommendation is one step away.**")
                st.caption("Enter soil nutrients and local weather measurements to get a crop match.")
                st.page_link(pages[1], label="Start crop analysis", icon=":material/arrow_forward:")
    with right:
        st.markdown('<div class="agri-section"><h3>Recommendation mix</h3><small>HISTORY BREAKDOWN</small></div>', unsafe_allow_html=True)
        if len(h):
            cnt = h["Crop"].value_counts().rename_axis("Crop").reset_index(name="Times")
            st.altair_chart(bars(cnt, "Times", "Crop", "Recommendations", "d", height=230), use_container_width=True)
        else:
            with st.container(border=True):
                st.markdown("**Track patterns across your fields**")
                st.caption("Your crop distribution will appear here after your first analysis.")
    st.markdown('<div class="agri-section"><h3>Recent activity</h3><small>LATEST SAVED ANALYSES</small></div>', unsafe_allow_html=True)
    if len(h):
        st.dataframe(h[["Date", "Crop", "Confidence"]].head(6), hide_index=True, use_container_width=True,
                     column_config={"Confidence": st.column_config.NumberColumn(format="%.1f%%")})
    else:
        st.caption("No activity recorded yet.")


def page_recommend():
    st.title("Crop recommendation")
    st.caption("Enter measurements from your field. Not sure what to enter? Start from an example field.")
    preset = st.selectbox("Starting point", list(PRESETS))
    base = {**DEFAULTS, **PRESETS[preset]} if preset != "Start from defaults" else st.session_state.inputs
    v, go = input_form("rec", base, "Get recommendation")
    if go:
        run(v)
    show_result(st.session_state.inputs, st.session_state.result)


def page_report():
    st.title("Soil report")
    st.caption("Upload a lab report (text, CSV, PDF or image). We read what we can, you confirm the values.")
    up = st.file_uploader("Report file", type=["txt", "csv", "pdf", "png", "jpg", "jpeg"])
    base = dict(st.session_state.inputs)
    if up:
        found, msg = extract(up)
        base.update(found)
        st.info(msg)
    v, go = input_form("rep", base, "Confirm values and get recommendation")
    if go:
        run(v)
    show_result(st.session_state.inputs, st.session_state.result)


def page_compare():
    st.title("Compare crops")
    d = load_data()
    crops = sorted(d["label"].unique())
    sel = st.multiselect("Crops to compare (up to 6)", crops, default=crops[:3], max_selections=6)
    if not sel:
        st.info("Choose at least one crop.")
        return
    avg = d[d["label"].isin(sel)].groupby("label")[F].mean().round(1)
    st.dataframe(avg.rename(columns={f: f"{META[f][0]} ({META[f][1]})" for f in F}), use_container_width=True)
    f = st.selectbox("Chart this measure", F, format_func=lambda k: f"{META[k][0]} ({META[k][1]})")
    df = avg[f].rename_axis("Crop").reset_index(name="Average")
    st.altair_chart(bars(df, "Average", "Crop", f"Average {META[f][0].lower()} ({META[f][1]})", ",.1f"), use_container_width=True)
    st.download_button("Download comparison (CSV)", avg.to_csv().encode(), "AgriSense_comparison.csv", "text/csv")


def page_model():
    st.title("Model insights")
    ev = evaluate()
    st.caption("Scores come from a model trained on 80% of the data and tested on the other 20%, so they are not inflated.")
    c = st.columns(3)
    c[0].metric("Accuracy", f"{ev['acc']*100:.1f}%")
    c[1].metric("Macro F1", f"{ev['f1']:.3f}")
    c[2].metric("Crop classes", load_data()["label"].nunique())
    a, b = st.columns([1, 1.4], gap="large")
    with a:
        st.subheader("What drives the recommendation")
        imp = (ev["imp"] * 100).rename_axis("Measure").reset_index(name="Importance (%)")
        st.altair_chart(bars(imp, "Importance (%)", "Measure", "Importance (%)", ".0f"), use_container_width=True)
    with b:
        st.subheader("Where the model confuses crops")
        ct = pd.crosstab(ev["y"], ev["pred"]).stack().reset_index()
        ct.columns = ["Actual", "Predicted", "Count"]
        ct = ct[ct["Actual"] != ct["Predicted"]].query("Count > 0")
        if ct.empty:
            st.success("No mistakes on the test set.")
        else:
            st.dataframe(ct.sort_values("Count", ascending=False).head(10), hide_index=True, use_container_width=True)
    st.subheader("Accuracy by crop")
    rep = pd.DataFrame(classification_report(ev["y"], ev["pred"], output_dict=True, zero_division=0)).T.iloc[:-3]
    st.dataframe(rep.round(2).rename(columns={"f1-score": "F1", "precision": "Precision", "recall": "Recall", "support": "Tests"}),
                 use_container_width=True)


def page_data():
    st.title("Dataset")
    d = load_data()
    c = st.columns(3)
    c[0].metric("Rows", f"{len(d):,}"); c[1].metric("Crops", d["label"].nunique()); c[2].metric("Missing values", int(d.isna().sum().sum()))
    crop = st.selectbox("Filter by crop", ["All crops"] + sorted(d["label"].unique()))
    view = d if crop == "All crops" else d[d["label"] == crop]
    st.dataframe(view, hide_index=True, use_container_width=True)
    st.download_button("Download this view (CSV)", view.to_csv(index=False).encode(), "AgriSense_dataset.csv", "text/csv")


def page_history():
    st.title("History")
    h = history()
    if h.empty:
        st.info("Your recommendations will be listed here.")
        return
    if not st.session_state.email:
        st.caption("You're using a guest session. Create an account to keep history between visits.")
    st.dataframe(h, hide_index=True, use_container_width=True)
    st.download_button("Download history (CSV)", h.to_csv(index=False).encode(), "AgriSense_history.csv", "text/csv")


HELP = {"npk": "N, P and K are nitrogen, phosphorus and potassium, the three main plant nutrients. Take them from a soil lab report.",
        "ph": "Soil pH measures acidity: below 7 is acidic, above 7 is alkaline, 7 is neutral. Most crops prefer 6 to 7.5.",
        "confidence": "Confidence is the share of the model's probability on the top crop. It is not a chance of success.",
        "rain": "Enter rainfall in millimetres for the growing season, as in the training data."}


def page_help():
    st.title("Help")
    q = st.text_input("Ask about a term", placeholder="What does NPK mean?")
    if q:
        ql = q.lower()
        hit = next((a for k, a in HELP.items() if k in ql or (k == "npk" and "nitrogen" in ql)), None)
        st.info(hit or "I can explain NPK, pH, rainfall and confidence. For decisions about your own field, ask a local agronomist.")
    st.subheader("About")
    st.write("AgriSense AI suggests a suitable crop from seven soil and weather measurements, using a Random Forest "
             "trained on a public crop-recommendation dataset. It is a learning tool, not a replacement for soil testing or local advice.")
    st.dataframe(pd.DataFrame([{"Measure": m[0], "Unit": m[1], "Accepted range": f"{m[2]:g} – {m[3]:g}"} for m in META.values()]),
                 hide_index=True, use_container_width=True)
    st.subheader("Send feedback")
    with st.form("contact"):
        msg = st.text_area("Message")
        if st.form_submit_button("Save feedback"):
            if msg.strip():
                p = ROOT / "data" / "contact_inquiries.csv"
                pd.DataFrame([{"Date": datetime.now().isoformat(timespec="seconds"), "Name": st.session_state.name,
                               "Email": st.session_state.email, "Message": msg}]).to_csv(p, mode="a", header=not p.exists(), index=False)
                st.success("Saved. Thank you.")
            else:
                st.error("Write a message first.")


# ---------------------------------------------------------------- app shell
for k, v in dict(logged_in=False, name="Guest", email="", inputs=DEFAULTS.copy(), result=None, urdu=False, guest_history=[], theme="Dark Neon").items():
    st.session_state.setdefault(k, v)

inject_theme_css()

if load_data() is None:
    st.error("Dataset not found. Place Crop_recommendation.csv in data/raw/ (it needs the 7 measures plus a 'label' column).")
    st.stop()

if not st.session_state.logged_in:
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown("""
        <section class="auth-visual">
          <div style="display:flex;align-items:center;gap:10px;color:#fff;font-weight:800;font-size:1.1rem;"><span>🌱</span><span>AgriSense AI</span></div>
          <div>
            <div class="auth-chip">Smart farming · Multi-Theme Telemetry</div>
            <h1>Grow Smarter.<br>Farm Better.</h1>
            <p>Turn soil and weather readings into clear crop insights. Explore field analysis, soil reports and model-powered recommendations in one place.</p>
            <div class="auth-stat-row">
              <div class="auth-stat"><b>7 inputs</b><span>Soil & weather</span></div>
              <div class="auth-stat"><b>AI powered</b><span>Crop matching</span></div>
              <div class="auth-stat"><b>3 themes</b><span>Light · Dark · Neon</span></div>
            </div>
          </div>
        </section>
        """, unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown('<div class="auth-kicker">WELCOME TO AGRISENSE</div>', unsafe_allow_html=True)
            st.subheader("Your farm, informed.")
            st.markdown('<div class="auth-sub">Continue as a guest or sign in to save your crop analysis history.</div>', unsafe_allow_html=True)
            st.session_state.theme = st.segmented_control("Theme", list(THEMES.keys()), default=st.session_state.theme)
            if st.button("Continue as guest  →", type="primary", use_container_width=True):
                st.session_state.logged_in = True
                st.rerun()
            st.caption("OR ACCESS YOUR ACCOUNT")
            mode = st.segmented_control("Account", ["Log in", "Create account"], default="Log in", label_visibility="collapsed")
            with st.form("auth"):
                name = st.text_input("Full name", placeholder="Your full name") if mode == "Create account" else ""
                email = st.text_input("Email address", placeholder="name@example.com")
                pw = st.text_input("Password", type="password", placeholder="Enter your password")
                go = st.form_submit_button("Log in to AgriSense" if mode == "Log in" else "Create my account", type="primary", use_container_width=True)
            if go:
                if mode == "Create account":
                    err = signup(name, email, pw)
                    user = None if err else (name.strip(), email.strip().lower())
                else:
                    user = login(email, pw)
                    err = None if user else "Email or password is incorrect."
                if err:
                    st.error(err)
                else:
                    st.session_state.update(logged_in=True, name=user[0], email=user[1])
                    st.rerun()
            st.markdown('<div class="auth-note">🔒 Your account keeps your saved recommendations and analysis history available between visits.</div>', unsafe_allow_html=True)
    st.stop()


def agri_assistant_reply(question: str) -> str:
    q = question.lower().strip()
    if any(x in q for x in ["hello", "hi", "salam", "assalam"]):
        return "Assalam-o-alaikum! Main AgriSense Assistant hoon. Aap soil readings, crop recommendation, NPK, pH ya app ke features ke baare mein pooch sakte hain."
    if any(x in q for x in ["npk", "nitrogen", "phosphorus", "potassium"]):
        return "N, P aur K soil ke bunyadi nutrients hain. Sahi fertilizer dose ke liye local soil test aur agriculture expert ki recommendation follow karein."
    if "ph" in q or "acid" in q or "alkaline" in q:
        return "Soil pH mitti ki acidity ya alkalinity batata hai. 7 neutral, <7 acidic, >7 alkaline."
    if any(x in q for x in ["recommend", "crop", "fasal", "which crop"]):
        return "Recommend page par 7 soil/weather values dein aur model 22 crops mein se best match batayega."
    return "Main AgriSense project ke crop recommendations, soil reports, NPK, pH aur model insights mein help kar sakta hoon."


def page_chat():
    st.markdown("""
    <div class="agri-chat-hero">
      <div class="agri-eyebrow">AGRI SENSE · FIELD KNOWLEDGE</div>
      <h2>AI Farm Assistant</h2>
      <p>Ask about soil readings, crop recommendations, reports and AgriSense features.</p>
    </div>
    """, unsafe_allow_html=True)
    chat_col, side_col = st.columns([2.15, 1], gap="large")
    with chat_col:
        st.markdown('<div class="agri-chat-hint">🌿 You can ask in English, Urdu or Roman Urdu — e.g. “NPK ka kya matlab hai?”</div>', unsafe_allow_html=True)
        if "agri_chat_history" not in st.session_state:
            st.session_state.agri_chat_history = [
                {"role": "assistant", "content": "Assalam-o-alaikum! Main AgriSense Assistant hoon."}
            ]
        for msg in st.session_state.agri_chat_history:
            with st.chat_message(msg["role"], avatar="🌱" if msg["role"] == "assistant" else "👤"):
                st.markdown(msg["content"])
        prompt = st.chat_input("Apna farming ya AgriSense se related sawal likhein...")
        if prompt:
            st.session_state.agri_chat_history.append({"role": "user", "content": prompt})
            st.session_state.agri_chat_history.append({"role": "assistant", "content": agri_assistant_reply(prompt)})
            st.rerun()
        if st.button("Clear conversation", key="clear_agri_chat"):
            st.session_state.agri_chat_history = []
            st.rerun()
    with side_col:
        st.markdown("""
        <div class="agri-chat-side">
          <h3>Farm Goals</h3>
          <div class="agri-goal-item"><b>🌱 Understand your soil</b><span>Check NPK values and soil pH before selecting a crop.</span></div>
          <div class="agri-goal-item"><b>💧 Plan water wisely</b><span>Review rainfall and humidity alongside crop needs.</span></div>
          <div class="agri-goal-item"><b>📈 Improve decisions</b><span>Save recommendations and compare suitable crops.</span></div>
        </div>
        """, unsafe_allow_html=True)


pages = [st.Page(page_dashboard, title="Dashboard", icon=":material/dashboard:", default=True),
         st.Page(page_recommend, title="Recommend", icon=":material/eco:"),
         st.Page(page_report, title="Soil report", icon=":material/description:"),
         st.Page(page_compare, title="Compare crops", icon=":material/compare_arrows:"),
         st.Page(page_model, title="Model insights", icon=":material/insights:"),
         st.Page(page_data, title="Dataset", icon=":material/table:"),
         st.Page(page_history, title="History", icon=":material/history:"),
         st.Page(page_chat, title="AI Farm Assistant", icon=":material/smart_toy:"),
         st.Page(page_help, title="Help", icon=":material/help:")]
nav = st.navigation(pages)
with st.sidebar:
    t = current_theme()
    st.markdown(f"""
    <div style="padding:4px 2px 14px;">
      <div style="font-weight:800;color:{t["accent"]};font-size:1.1rem;">🌱 AgriSense AI</div>
      <div style="font-size:.7rem;color:#CBE0D1;letter-spacing:.08em;">MULTI-THEME INTELLIGENCE</div>
    </div>
    <div class="agri-goal"><strong>Today's focus</strong>
      <p style="color:#DCECE1;font-size:.78rem;margin:5px 0 0;">Complete a field analysis and review the crop match.</p>
      <div class="agri-goal-track"><span></span></div>
    </div>""", unsafe_allow_html=True)
    selected_theme = st.selectbox("Theme", list(THEMES.keys()), index=list(THEMES.keys()).index(st.session_state.theme))
    if selected_theme != st.session_state.theme:
        st.session_state.theme = selected_theme
        st.rerun()
    st.caption(f"ACCOUNT · {st.session_state.name}")
    st.session_state.urdu = st.toggle("Crop names in Urdu", st.session_state.urdu)
    st.divider()
    if st.button("Log out", use_container_width=True):
        for k in ("logged_in", "result", "guest_history"):
            st.session_state.pop(k, None)
        st.rerun()
nav.run()
st.caption("Educational decision support. Confirm real farm decisions with soil testing and a local agronomist.")