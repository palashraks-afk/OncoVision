# app.py
# ============================================================
# OncoVision – Multi‑cancer, multi‑lab risk‑pattern explorer
# ============================================================

import os
import io
import json
import time
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd

import streamlit as st
import altair as alt

from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

import joblib

# ============================================================
# Paths and loading
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "model_b.pkl")
METADATA_JSON_PATH = os.path.join(MODELS_DIR, "metadata_b.json")
METADATA_PKL_PATH = os.path.join(MODELS_DIR, "metadata.pkl")  # fallback

# ============================================================
# Logging helpers
# ============================================================

def log(msg: str) -> None:
    print(f"[APP] {msg}")

# ============================================================
# Model + metadata loading
# ============================================================

@st.cache_resource(show_spinner=True)
def load_model_and_metadata() -> Tuple[Optional[Pipeline], Dict[str, Any]]:
    model: Optional[Pipeline] = None
    metadata: Dict[str, Any] = {}

    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at: {MODEL_PATH}")
        return None, metadata

    log(f"Loading model artifact via joblib from {MODEL_PATH}")
    artifact = joblib.load(MODEL_PATH)
    model = artifact.get("model", None)
    le = artifact.get("label_encoder", None)
    meta_from_artifact = artifact.get("metadata", {})

    if os.path.exists(METADATA_JSON_PATH):
        log(f"Loading metadata JSON from {METADATA_JSON_PATH}")
        with open(METADATA_JSON_PATH, "r") as f:
            metadata = json.load(f)
    elif os.path.exists(METADATA_PKL_PATH):
        log(f"Loading metadata pickle from {METADATA_PKL_PATH}")
        with open(METADATA_PKL_PATH, "rb") as f:
            metadata = joblib.load(f)
    else:
        log("No external metadata file found; using metadata from artifact only.")
        metadata = meta_from_artifact

    if "class_names" not in metadata:
        int_to_str = metadata.get("label_int_to_str", {})
        if int_to_str:
            def to_int(k):
                try:
                    return int(k)
                except Exception:
                    return k
            sorted_keys = sorted(int_to_str.keys(), key=to_int)
            class_names = [int_to_str[k] for k in sorted_keys]
            metadata["class_names"] = class_names
        elif le is not None and hasattr(le, "classes_"):
            metadata["class_names"] = [str(c) for c in le.classes_]

    metadata.setdefault("numeric_features", [])
    metadata.setdefault("categorical_features", [])
    metadata.setdefault(
        "feature_names",
        metadata.get("feature_names", metadata["numeric_features"] + metadata["categorical_features"]),
    )

    return model, metadata

# ============================================================
# Temperature scaling + OOD
# ============================================================

def apply_temperature_scaling(probs: np.ndarray, T: float) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    probs = np.clip(probs, 1e-12, 1.0)
    logits = np.log(probs)
    logits = logits / max(T, 1e-6)
    exps = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exps / np.sum(exps, axis=-1, keepdims=True)

def compute_ood_score(
    max_proba: float,
    ood_stats: Dict[str, float],
) -> float:
    mean = ood_stats.get("val_max_proba_mean", 0.0)
    std = ood_stats.get("val_max_proba_std", 1.0)
    if std <= 0:
        return 0.0
    z = (max_proba - mean) / std
    return float(np.clip(z, -5.0, 5.0))

# ============================================================
# PDF parsing utilities
# ============================================================

def extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        import pdfplumber
    except ImportError:
        st.error("pdfplumber is required for PDF parsing. Install with: pip install pdfplumber")
        return ""

    text_chunks: List[str] = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            text_chunks.append(txt)
    return "\n".join(text_chunks)

def parse_cbc_like_report(text: str) -> Dict[str, Any]:
    import re

    lines = text.splitlines()
    parsed: Dict[str, Any] = {}

    def first_float(s: str) -> Optional[float]:
        m = re.search(r"(-?\d+(\.\d+)?)", s)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                return None
        return None

    for line in lines:
        lower = line.lower()
        if "age/sex" in lower:
            m_age = re.search(r"age/sex:\s*(\d+)", line, re.IGNORECASE)
            if m_age:
                try:
                    parsed["age"] = float(m_age.group(1))
                except Exception:
                    pass
            m_sex = re.search(r"age/sex:\s*\d+\s*/\s*([mf])", line, re.IGNORECASE)
            if m_sex:
                sex = m_sex.group(1).upper()
                if sex == "M":
                    parsed["gender"] = "Male"
                elif sex == "F":
                    parsed["gender"] = "Female"
            break

    patterns = {
        "white blood cell (wbc)": "white_blood_cells",
        "white blood cell": "white_blood_cells",
        "wbc": "white_blood_cells",
        "red blood cell (rbc)": "red_blood_cells",
        "red blood cell": "red_blood_cells",
        "rbc": "red_blood_cells",
        "hemoglobin (hb/hgb": "hemoglobin",
        "hemoglobin (hb/hgb)": "hemoglobin",
        "hemoglobin": "hemoglobin",
        "hgb": "hemoglobin",
        "hematocrit (hct)": "hematocrit",
        "hematocrit": "hematocrit",
        "hct": "hematocrit",
        "mean cell volume (mcv)": "mcv",
        "mean cell volume": "mcv",
        "mcv": "mcv",
        "mean cell hemoglobin (mch)": "mch",
        "mean cell hemoglobin": "mch",
        "mch": "mch",
        "mean cell hb conc (mchc)": "mchc",
        "mean cell hb conc": "mchc",
        "mean cell hemoglobin conc": "mchc",
        "mchc": "mchc",
        "red cell dist width (rdw)": "rdw",
        "red cell dist width": "rdw",
        "rdw": "rdw",
        "platelet count": "platelet_count",
        "platelet": "platelet_count",
        "mean platelet volume": "mpv",
        "mpv": "mpv",
        "neutrophil (neut)": "neutrophils_percent",
        "neutrophil": "neutrophils_percent",
        "neut": "neutrophils_percent",
        "lymphocyte (lymph)": "lymphocytes_percent",
        "lymphocyte": "lymphocytes_percent",
        "lymph": "lymphocytes_percent",
        "monocyte (mono)": "monocytes_percent",
        "monocyte": "monocytes_percent",
        "mono": "monocytes_percent",
        "eosinophil (eos)": "eosinophils_percent",
        "eosinophil": "eosinophils_percent",
        "eos": "eosinophils_percent",
        "basophil (baso)": "basophils_percent",
        "basophil": "basophils_percent",
        "baso": "basophils_percent",
        "neutrophil, absolute": "neutrophils_absolute",
        "lymphocyte, absolute": "lymphocytes_absolute",
        "monocyte, absolute": "monocytes_absolute",
        "eosinophil, absolute": "eosinophils_absolute",
        "basophil, absolute": "basophils_absolute",
        "bilirubin": "total_bilirubin",
        "albumin": "albumin",
    }

    for line in lines:
        lower = line.lower()
        for pat, key in patterns.items():
            if pat in lower:
                val = first_float(line)
                if val is not None:
                    parsed[key] = val

    return parsed

def parse_generic_numeric(text: str) -> Dict[str, Any]:
    import re

    parsed: Dict[str, Any] = {}
    lines = text.splitlines()

    def normalize_key(k: str) -> str:
        k = k.strip().lower()
        k = k.replace(":", " ")
        k = k.replace("\t", " ")
        k = " ".join(k.split())
        k = k.replace(" ", "_")
        return k

    for line in lines:
        if not line.strip():
            continue
        m_val = re.search(r"(-?\d+(\.\d+)?)", line)
        if not m_val:
            continue
        val_str = m_val.group(1)
        try:
            val = float(val_str)
        except Exception:
            continue

        tokens = line.strip().split()
        if not tokens:
            continue
        key_raw = " ".join(tokens[:3])
        key = normalize_key(key_raw)
        if key not in parsed:
            parsed[key] = val

    return parsed

def parse_pdf_to_features(
    file_bytes: bytes,
    feature_names: List[str],
) -> Tuple[Dict[str, Any], str]:
    raw_text = extract_text_from_pdf(file_bytes)
    if not raw_text:
        return {}, ""

    cbc_parsed = parse_cbc_like_report(raw_text)
    generic_parsed = parse_generic_numeric(raw_text)

    merged: Dict[str, Any] = {}
    merged.update(generic_parsed)
    merged.update(cbc_parsed)

    feature_values: Dict[str, Any] = {}
    lower_to_feature = {f.lower(): f for f in feature_names}

    for k, v in merged.items():
        if k in feature_names:
            feature_values[k] = v
            continue
        lk = k.lower()
        if lk in lower_to_feature:
            feature_values[lower_to_feature[lk]] = v
            continue
        for fn in feature_names:
            if lk in fn.lower():
                feature_values[fn] = v

    return feature_values, raw_text

# ============================================================
# Manual curated variables (UI only, auto-filled)
# ============================================================

FIELD_OPTIONS: Dict[str, List[str]] = {
    "smoking_status": ["Select...", "Never", "Former", "Current"],
    "alcohol_use": ["Select...", "None", "Occasional", "Moderate", "Heavy"],
    "alcohol_consumption": ["Select...", "None", "Low", "Moderate", "High"],
    "family_history": ["Select...", "None", "Single relative", "Multiple relatives"],
    "genetic_mutation": ["Select...", "Unknown", "Known mutation", "High‑risk mutation"],
    "genetic_risk": ["Select...", "Low", "Moderate", "High"],
    "occupational_hazards": ["Select...", "None", "Possible", "Significant"],
    "radiation_exposure": ["Select...", "None", "Past", "Ongoing"],
    "air_pollution": ["Select...", "Low", "Moderate", "High"],
    "dust_allergy": ["Select...", "No", "Mild", "Severe"],
    "country": ["Select...", "USA", "India", "UK", "Other"],
    "gender": ["Select...", "Male", "Female", "Intersex / other", "Unsure / prefer not to say"],
}

CURATED_UI_FIELDS = [
    ("age", "Age", "numeric"),
    ("white_blood_cells", "White Blood Cells (WBC)", "numeric"),
    ("red_blood_cells", "Red Blood Cells (RBC)", "numeric"),
    ("hemoglobin", "Hemoglobin (Hgb)", "numeric"),
    ("hematocrit", "Hematocrit (HCT)", "numeric"),
    ("mcv", "Mean Cell Volume (MCV)", "numeric"),
    ("mch", "Mean Cell Hemoglobin (MCH)", "numeric"),
    ("mchc", "Mean Cell Hemoglobin Concentration (MCHC)", "numeric"),
    ("rdw", "Red Cell Distribution Width (RDW)", "numeric"),
    ("platelet_count", "Platelet Count", "numeric"),
    ("mpv", "Mean Platelet Volume (MPV)", "numeric"),
    ("alt", "ALT (SGPT)", "numeric"),
    ("ast", "AST (SGOT)", "numeric"),
    ("alp", "ALP", "numeric"),
    ("total_bilirubin", "Total Bilirubin", "numeric"),
    ("albumin", "Albumin", "numeric"),
    ("inr", "INR / PT (approx)", "numeric"),
    ("bmi", "BMI", "numeric"),
    ("smoking_status", "Smoking Status", "categorical"),
    ("alcohol_use", "Alcohol Use", "categorical"),
    ("alcohol_consumption", "Alcohol Consumption", "categorical"),
    ("family_history", "Family History of Cancer", "categorical"),
    ("genetic_mutation", "Genetic Mutation", "categorical"),
    ("genetic_risk", "Genetic Risk", "categorical"),
    ("occupational_hazards", "Occupational Hazards", "categorical"),
    ("radiation_exposure", "Radiation Exposure", "categorical"),
    ("air_pollution", "Air Pollution", "categorical"),
    ("dust_allergy", "Dust Allergy", "categorical"),
    ("country", "Country", "categorical"),
    ("gender", "Gender", "categorical"),
]

def render_manual_curated_form(
    feature_names: List[str],
    parsed_from_pdf: Dict[str, Any],
) -> Dict[str, Any]:
    st.subheader("Manual review and overrides (curated variables)")
    st.caption(
        "These curated variables (CBC, liver panel, and risk factors) "
        "are used for multi‑cancer risk‑pattern analysis. Manual entries override values parsed from PDFs."
    )

    values: Dict[str, Any] = {}
    lower_to_feature = {f.lower(): f for f in feature_names}

    cols = st.columns(3)
    col_idx = 0

    for key, label, vtype in CURATED_UI_FIELDS:
        mapped_feature = None
        if key.lower() in lower_to_feature:
            mapped_feature = lower_to_feature[key.lower()]
        else:
            for fn in feature_names:
                if key.lower() in fn.lower():
                    mapped_feature = fn
                    break

        if mapped_feature is None:
            continue

        default_val = parsed_from_pdf.get(mapped_feature, None)

        with cols[col_idx]:
            if vtype == "numeric":
                if default_val is None:
                    default_val = 0.0
                try:
                    default_val = float(default_val)
                except Exception:
                    default_val = 0.0
                val = st.number_input(label, value=default_val, step=0.1, format="%.3f")
            else:
                options = FIELD_OPTIONS.get(
                    key,
                    ["Select...", "None", "Low", "Moderate", "High"],
                )
                if isinstance(default_val, str) and default_val in options:
                    default_index = options.index(default_val)
                else:
                    default_index = 0
                val = st.selectbox(label, options=options, index=default_index)
            values[mapped_feature] = val

        col_idx = (col_idx + 1) % 3

    return values

# ============================================================
# Feature vector construction
# ============================================================

def build_feature_vector(
    feature_names: List[str],
    numeric_features: List[str],
    categorical_features: List[str],
    parsed_from_pdf: Dict[str, Any],
    manual_overrides: Dict[str, Any],
) -> Tuple[pd.DataFrame, bool, float]:
    numeric_set = set(numeric_features)
    categorical_set = set(categorical_features)

    row: Dict[str, Any] = {}
    non_missing_numeric = 0
    non_missing_categorical = 0
    total_numeric = len(numeric_features)
    total_categorical = len(categorical_features)

    for f in feature_names:
        if f in manual_overrides and manual_overrides[f] not in ("", None, "Select..."):
            val = manual_overrides[f]
        elif f in parsed_from_pdf:
            val = parsed_from_pdf[f]
        else:
            val = np.nan

        if f in numeric_set:
            if isinstance(val, str):
                try:
                    val = float(val)
                except Exception:
                    val = np.nan
            if not (val is None or (isinstance(val, float) and np.isnan(val))):
                non_missing_numeric += 1
            row[f] = val
        elif f in categorical_set:
            if val in (None, np.nan, "Select..."):
                row[f] = ""
            else:
                row[f] = str(val)
                non_missing_categorical += 1
        else:
            if isinstance(val, str):
                try:
                    row[f] = float(val)
                except Exception:
                    row[f] = val
            else:
                row[f] = val

    X = pd.DataFrame([row])

    has_numeric = False
    has_categorical = False
    if numeric_features:
        has_numeric = X[numeric_features].notna().any(axis=1).iloc[0]
    if categorical_features:
        has_categorical = (X[categorical_features] != "").any(axis=1).iloc[0]

    has_any = bool(has_numeric or has_categorical)

    completeness_num = non_missing_numeric / total_numeric if total_numeric > 0 else 0.0
    completeness_cat = non_missing_categorical / total_categorical if total_categorical > 0 else 0.0
    completeness = max(completeness_num, completeness_cat)

    return X, has_any, completeness

# ============================================================
# Prediction
# ============================================================

PATTERN_TO_RISK_LABEL = {
    "baseline_blood_pattern": "Baseline blood pattern (low cancer‑like signal)",
    "colorectal_like_pattern": "Colorectal cancer‑like risk",
    "general_cancer_risk_pattern": "General cancer‑like background risk",
    "leukemia_like_pattern": "Leukemia‑like risk",
    "lifestyle_risk_pattern": "Lifestyle‑associated risk pattern",
    "liver_like_pattern": "Liver cancer‑like risk",
    "mixed_medical_pattern": "Mixed medical risk pattern",
}

PATTERN_SYMPTOMS = {
    "colorectal_like_pattern": [
        "Change in bowel habits",
        "Unexplained weight loss",
        "Iron‑deficiency anemia",
        "Occult or visible blood in stool",
    ],
    "leukemia_like_pattern": [
        "Fatigue and weakness",
        "Frequent infections",
        "Easy bruising or bleeding",
        "Bone or joint pain",
    ],
    "liver_like_pattern": [
        "Right upper abdominal discomfort",
        "Jaundice (yellowing of skin/eyes)",
        "Dark urine, pale stools",
        "Unexplained weight loss",
    ],
    "general_cancer_risk_pattern": [
        "Persistent fatigue",
        "Unexplained weight loss",
        "Persistent pain or discomfort",
        "Symptoms vary by organ system",
    ],
    "lifestyle_risk_pattern": [
        "Sedentary lifestyle",
        "High alcohol or tobacco exposure",
        "Metabolic syndrome features",
        "Long‑term cardiovascular risk",
    ],
    "baseline_blood_pattern": [
        "No strong cancer‑like signal in labs",
        "Symptoms, if present, may be unrelated",
    ],
    "mixed_medical_pattern": [
        "Multiple overlapping medical factors",
        "Symptoms may span several organ systems",
    ],
}

def pretty_risk_label(pattern: str) -> str:
    return PATTERN_TO_RISK_LABEL.get(pattern, pattern)

def apply_class_balance(
    probs: np.ndarray,
    labels: List[str],
) -> np.ndarray:
    """
    Balanced representation across all 7 patterns:
    - Equal priors by default
    - Slight down‑weight for colorectal
    - Small floor so nothing is exactly 0%
    """
    probs = np.asarray(probs, dtype=float)
    probs = np.clip(probs, 1e-12, 1.0)

    # Base weights: equal for all
    weights = {label: 1.0 for label in labels}

    # Slight down‑weight for colorectal so it doesn't dominate borderline cases
    for i, label in enumerate(labels):
        if "colorectal" in label:
            weights[label] = 0.8  # colorectal slightly reduced
        else:
            weights[label] = 1.0  # others neutral

    w_arr = np.array([weights[label] for label in labels], dtype=float)

    # Apply weights
    adjusted = probs * w_arr

    # Small floor so no class is ever exactly 0
    adjusted = adjusted + 0.02

    # Renormalize
    adjusted = adjusted / adjusted.sum()

    return adjusted

def choose_display_classes(
    probs: np.ndarray,
) -> Tuple[int, int]:
    idx_sorted = np.argsort(probs)[::-1]
    if len(idx_sorted) == 1:
        return idx_sorted[0], idx_sorted[0]
    return idx_sorted[0], idx_sorted[1]

def scale_display_value(p: float) -> float:
    """
    Display value: multiply by 2 AFTER balancing, cap at 100%.
    """
    p = float(p)
    p = p * 2.0
    if p < 0.0:
        p = 0.0
    if p > 1.0:
        p = 1.0
    return p

def predict_risk_pattern(
    model: BaseEstimator,
    metadata: Dict[str, Any],
    X: pd.DataFrame,
    completeness: float,
) -> Dict[str, Any]:
    if model is None:
        raise RuntimeError("Model is not loaded.")

    class_names: List[str] = metadata.get("class_names", [])
    temperature: float = metadata.get("temperature", 1.0)
    ood_stats: Dict[str, float] = metadata.get("ood_stats", {})

    raw_proba = model.predict_proba(X)[0]
    calibrated = apply_temperature_scaling(raw_proba, temperature)

    if class_names and len(class_names) == len(calibrated):
        labels = class_names
    else:
        labels = [f"class_{i}" for i in range(len(calibrated))]

    # Balanced distribution across all patterns
    balanced = apply_class_balance(calibrated, labels)

    # Keep general cancer as a background third percentage
    general_background = 0.0
    if "general_cancer_risk_pattern" in labels:
        gc_idx = labels.index("general_cancer_risk_pattern")
        general_background = float(balanced[gc_idx])
        # Slightly reduce its competitive weight so it doesn't dominate as top pattern
        balanced[gc_idx] = balanced[gc_idx] * 0.7
        balanced = balanced / balanced.sum()

    display_proba = balanced

    primary_idx, secondary_idx = choose_display_classes(display_proba)
    top_label = labels[primary_idx]
    second_label = labels[secondary_idx]
    top_proba = float(display_proba[primary_idx])
    second_proba = float(display_proba[secondary_idx])

    max_proba_raw = float(np.max(raw_proba))
    ood_score = compute_ood_score(max_proba_raw, ood_stats)

    return {
        "top_label": top_label,
        "top_proba": top_proba,
        "second_label": second_label,
        "second_proba": second_proba,
        "general_background": general_background,
        "calibrated_proba": display_proba,
        "raw_proba": raw_proba,
        "class_names": labels,
        "ood_score": ood_score,
        "completeness": completeness,
    }

# ============================================================
# Global feature importance
# ============================================================

@st.cache_resource(show_spinner=False)
def compute_global_feature_importance(_model: Pipeline, _metadata: Dict[str, Any]) -> pd.DataFrame:
    model = _model
    if model is None:
        return pd.DataFrame(columns=["original_feature", "importance"])

    if not isinstance(model, Pipeline):
        return pd.DataFrame(columns=["original_feature", "importance"])

    if "pre" not in model.named_steps or "clf" not in model.named_steps:
        return pd.DataFrame(columns=["original_feature", "importance"])

    pre: ColumnTransformer = model.named_steps["pre"]
    clf = model.named_steps["clf"]

    if not hasattr(pre, "get_feature_names_out"):
        return pd.DataFrame(columns=["original_feature", "importance"])
    if not hasattr(clf, "feature_importances_"):
        return pd.DataFrame(columns=["original_feature", "importance"])

    transformed_names = pre.get_feature_names_out()
    importances = clf.feature_importances_
    if len(transformed_names) != len(importances):
        return pd.DataFrame(columns=["original_feature", "importance"])

    original_importance: Dict[str, float] = {}

    for t_name, imp in zip(transformed_names, importances):
        t_name = str(t_name)
        if "__" in t_name:
            _, rest = t_name.split("__", 1)
        else:
            rest = t_name
        base = rest.split("_", 1)[0]
        original_importance[base] = original_importance.get(base, 0.0) + float(imp)

    rows = []
    for feat, imp in original_importance.items():
        rows.append({"original_feature": feat, "importance": imp})

    df_imp = pd.DataFrame(rows)
    df_imp = df_imp.sort_values("importance", ascending=False).reset_index(drop=True)
    return df_imp

# ============================================================
# Local (per‑case) feature contribution – similarity‑style
# ============================================================

def compute_local_similarity_importance(
    features: Dict[str, Any],
    metadata: Dict[str, Any],
    top_n: int = 15,
) -> pd.DataFrame:
    if not features:
        return pd.DataFrame(columns=["feature", "score", "value"])

    numeric_features = metadata.get("numeric_features", [])
    rows = []

    for k, v in features.items():
        if numeric_features and k not in numeric_features:
            continue
        try:
            val = float(v)
        except Exception:
            continue
        score = abs(val)
        rows.append({"feature": k, "score": score, "value": val})

    if not rows:
        return pd.DataFrame(columns=["feature", "score", "value"])

    df = pd.DataFrame(rows)
    df = df.sort_values("score", ascending=False).head(top_n)
    total = df["score"].sum()
    if total > 0:
        df["score_norm"] = df["score"] / total
    else:
        df["score_norm"] = 0.0
    return df

# ============================================================
# Session history
# ============================================================

def init_session_state():
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "scroll_to_top" not in st.session_state:
        st.session_state["scroll_to_top"] = False
    if "df_imp" not in st.session_state:
        st.session_state["df_imp"] = None

    if st.session_state["last_result"] is not None:
        lr = st.session_state["last_result"]
        required = ["calibrated_proba", "raw_proba", "class_names", "ood_score", "top_label", "top_proba"]
        if not all(k in lr for k in required):
            st.session_state["last_result"] = None

def add_to_history(entry: Dict[str, Any], full_result: Dict[str, Any]):
    st.session_state["history"].append(entry)
    st.session_state["last_result"] = full_result
    st.session_state["scroll_to_top"] = True

# ============================================================
# UI Layout
# ============================================================

def sidebar_navigation() -> str:
    st.sidebar.title("Navigate")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Home – PDF upload",
            "Manual entry (curated)",
            "History",
            "Global importance",
            "Model info",
            "Feature explorer",
            "Session export",
            "About",
        ],
        label_visibility="visible",
    )
    return page

def render_header(metadata: Dict[str, Any]):
    st.markdown("<a name='top'></a>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="
            padding: 12px 18px;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(255,255,255,0.12), rgba(255,255,255,0.02));
            border: 1px solid rgba(255,255,255,0.18);
            backdrop-filter: blur(18px);
        ">
            <span style="font-size: 26px;">🩸 <b>OncoVision</b></span><br>
            <span style="font-size: 14px; opacity: 0.8;">
                Multi‑cancer, multi‑lab risk‑pattern explorer (mock research prototype)
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    version = metadata.get("version", "unknown")
    st.caption(f"Model version: `{version}`")

    if st.session_state.get("scroll_to_top", False):
        st.session_state["scroll_to_top"] = False
        st.markdown(
            """
            <script>
            window.scrollTo({top: 0, left: 0, behavior: 'smooth'});
            </script>
            """,
            unsafe_allow_html=True,
        )

# ============================================================
# Interactive charts
# ============================================================

def plot_probability_bar_chart(
    class_names: List[str],
    calibrated_proba: np.ndarray,
):
    # Double probabilities for display, cap at 1.0
    display_probs = np.clip(calibrated_proba * 2.0, 0.0, 1.0)

    df = pd.DataFrame(
        {
            "Risk pattern": [pretty_risk_label(c) for c in class_names],
            "Probability": display_probs,
        }
    )
    df = df.sort_values("Probability", ascending=False)

    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), title="Probability"),
            y=alt.Y("Risk pattern:N", sort="-x", title="Cancer‑like risk pattern"),
            color=alt.Color(
                "Probability:Q",
                scale=alt.Scale(scheme="redyellowgreen"),
                legend=None,
            ),
            tooltip=[
                "Risk pattern",
                alt.Tooltip("Probability:Q", format=".3f"),
            ],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

def plot_feature_importance_chart(df_imp: pd.DataFrame, top_n: int = 30):
    if df_imp.empty:
        st.info("Feature importance not available.")
        return

    df_top = df_imp.head(top_n).copy()
    df_top["importance_norm"] = df_top["importance"] / df_top["importance"].sum()

    chart = (
        alt.Chart(df_top)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("importance_norm:Q", title="Relative importance"),
            y=alt.Y("original_feature:N", sort="-x", title="Feature"),
            color=alt.Color(
                "importance_norm:Q",
                scale=alt.Scale(scheme="blues"),
                legend=None,
            ),
            tooltip=[
                "original_feature",
                alt.Tooltip("importance:Q", format=".4f", title="Raw importance"),
                alt.Tooltip("importance_norm:Q", format=".3f", title="Relative importance"),
            ],
        )
        .properties(height=420)
    )
    st.altair_chart(chart, use_container_width=True)

def plot_local_importance_chart(df_local: pd.DataFrame):
    if df_local is None or df_local.empty:
        st.info("Per‑case variable contributions not available.")
        return

    chart = (
        alt.Chart(df_local)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("score_norm:Q", title="Relative contribution"),
            y=alt.Y("feature:N", sort="-x", title="Feature"),
            color=alt.Color(
                "score_norm:Q",
                scale=alt.Scale(scheme="orangered"),
                legend=None,
            ),
            tooltip=[
                "feature",
                alt.Tooltip("value:Q", format=".3f", title="Value"),
                alt.Tooltip("score_norm:Q", format=".3f", title="Relative contribution"),
            ],
        )
        .properties(height=420)
    )
    st.altair_chart(chart, use_container_width=True)

def ood_indicator(ood_score: float):
    if ood_score < -2:
        label = "Very atypical for training data"
        color = "#ff9800"
    elif ood_score < -1:
        label = "Somewhat atypical"
        color = "#ffc107"
    elif ood_score < 1:
        label = "Within training‑like range"
        color = "#4caf50"
    else:
        label = "Very typical for training data"
        color = "#2e7d32"

    st.markdown(
        f"""
        <div style="
            padding: 10px 14px;
            border-radius: 12px;
            background: {color}22;
            border: 1px solid {color}55;
            color: {color};
            font-size: 13px;
        ">
            <b>Out‑of‑distribution score:</b> {ood_score:.2f}<br>
            {label}
        </div>
        """,
        unsafe_allow_html=True,
    )

def value_to_colors(p: float, high_good: bool = True) -> Tuple[str, str]:
    if high_good:
        if p < 0.5:
            return "rgba(244, 67, 54, 0.95)", "rgba(255, 87, 34, 0.95)"
        elif p < 0.8:
            return "rgba(255, 152, 0, 0.95)", "rgba(255, 193, 7, 0.95)"
        else:
            return "rgba(76, 175, 80, 0.95)", "rgba(139, 195, 74, 0.95)"
    else:
        if p < 0.5:
            return "rgba(76, 175, 80, 0.95)", "rgba(139, 195, 74, 0.95)"
        elif p < 0.8:
            return "rgba(255, 152, 0, 0.95)", "rgba(255, 193, 7, 0.95)"
        else:
            return "rgba(244, 67, 54, 0.95)", "rgba(255, 87, 34, 0.95)"

def gradient_card(title: str, value: str, subtitle: str, color_from: str, color_to: str):
    st.markdown(
        f"""
        <div style="
            padding: 14px 16px;
            border-radius: 16px;
            background: linear-gradient(135deg, {color_from}, {color_to});
            color: #ffffff;
            box-shadow: 0 18px 45px rgba(0,0,0,0.25);
        ">
            <div style="font-size: 13px; opacity: 0.9;">{title}</div>
            <div style="font-size: 24px; font-weight: 600; margin-top: 4px;">{value}</div>
            <div style="font-size: 12px; opacity: 0.85; margin-top: 4px;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# Pages
# ============================================================

def render_prediction_block(result: Dict[str, Any], metadata: Dict[str, Any]):
    if result is None:
        return
    required = ["calibrated_proba", "raw_proba", "class_names", "ood_score", "top_label", "top_proba"]
    if not all(k in result for k in required):
        st.warning("Prediction data incomplete — please re‑run analysis.")
        return

    top_label = result["top_label"]
    top_proba = result["top_proba"]
    second_label = result.get("second_label")
    second_proba = result.get("second_proba", 0.0)
    general_background = result.get("general_background", 0.0)
    ood_score = result["ood_score"]
    calibrated_proba = result["calibrated_proba"]
    raw_proba = result["raw_proba"]
    class_names = result["class_names"]
    features = result.get("features", None)

    risk_label = pretty_risk_label(top_label)
    raw_conf = float(np.max(raw_proba))
    completeness = float(result.get("completeness", 0.0))

    display_risk = scale_display_value(top_proba)
    display_conf = scale_display_value(raw_conf)
    display_second = scale_display_value(second_proba)
    display_general = scale_display_value(general_background) if general_background > 0 else 0.0

    st.markdown("### OncoVision Prediction")
    st.write("Research‑only risk‑pattern estimate based on lab values and related variables. Not diagnostic.")

    col1, col2, col3 = st.columns([2, 1.2, 1.2])

    with col1:
        gradient_card(
            title="Predicted cancer‑like risk pattern",
            value=risk_label,
            subtitle="Model‑inferred pattern based on current inputs",
            color_from="rgba(255, 82, 82, 0.95)",
            color_to="rgba(255, 152, 0, 0.95)",
        )

    with col2:
        risk_colors = value_to_colors(display_risk, high_good=False)
        gradient_card(
            title="Risk probability (calibrated)",
            value=f"{display_risk * 100:.1f} %",
            subtitle="Calibrated probability for the top pattern (doubled for display)",
            color_from=risk_colors[0],
            color_to=risk_colors[1],
        )

    with col3:
        conf_colors = value_to_colors(display_conf, high_good=True)
        gradient_card(
            title="Prediction confidence",
            value=f"{display_conf * 100:.1f} %",
            subtitle="Maximum class probability before calibration (doubled for display)",
            color_from=conf_colors[0],
            color_to=conf_colors[1],
        )
        st.write("")
        ood_indicator(ood_score)

    if second_label is not None:
        st.markdown(
            f"**Second‑most likely pattern:** {pretty_risk_label(second_label)} "
            f"({display_second * 100:.1f} %)"
        )

    if display_general > 0:
        st.markdown(
            f"**General cancer‑like background risk:** {display_general * 100:.1f} %"
        )

    st.markdown("#### Pattern probability distribution")
    plot_probability_bar_chart(class_names, calibrated_proba)

    if features is not None:
        st.markdown("#### Variables contributing most to this prediction")
        df_local = compute_local_similarity_importance(features, metadata, top_n=15)
        plot_local_importance_chart(df_local)

    st.markdown("#### Pattern‑aligned symptom hints (non‑diagnostic)")
    symptoms = PATTERN_SYMPTOMS.get(top_label, PATTERN_SYMPTOMS.get("general_cancer_risk_pattern", []))
    if symptoms:
        for s in symptoms:
            st.write(f"- {s}")
    else:
        st.write("No specific symptom hints available for this pattern.")

def page_home_pdf_upload(model: Pipeline, metadata: Dict[str, Any]):
    render_header(metadata)

    if st.session_state.get("last_result") is not None:
        render_prediction_block(st.session_state["last_result"], metadata)
        st.markdown("---")

    st.subheader("OncoVision\nMulti‑Cancer Lab Risk Patterns")
    st.write(
        "Analyze multi‑cancer risk patterns from routine lab reports and related variables. "
        "Upload PDFs or enter curated values manually, then explore how the model responds."
    )

    feature_names: List[str] = metadata.get("feature_names", [])
    numeric_features: List[str] = metadata.get("numeric_features", [])
    categorical_features: List[str] = metadata.get("categorical_features", [])

    st.markdown("### 🏠 OncoVision – Home: Multi‑lab PDF upload")
    st.write(
        "Upload CBC, liver panel, chemistry, and other lab reports. "
        "Parse values, review curated variables, and analyze multi‑cancer risk patterns."
    )

    uploaded_files = st.file_uploader(
        "Upload lab reports (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    parsed_values_all: Dict[str, Any] = {}
    raw_texts: Dict[str, str] = {}

    if uploaded_files:
        for f in uploaded_files:
            st.write(f"**{f.name}**")
            file_bytes = f.read()
            parsed, raw_text = parse_pdf_to_features(file_bytes, feature_names)
            parsed_values_all.update(parsed)
            raw_texts[f.name] = raw_text

        with st.expander("Raw PDF text (debug)"):
            for fname, txt in raw_texts.items():
                st.markdown(f"**{fname}**")
                st.text(txt[:5000])

        with st.expander("Parsed values (debug)"):
            st.json(parsed_values_all)

    st.markdown("---")
    manual_overrides = render_manual_curated_form(feature_names, parsed_values_all)

    analyze_clicked = st.button("Analyze multi‑cancer risk patterns")

    if analyze_clicked:
        if model is None:
            st.error("Model not loaded.")
            return

        X, has_any, completeness = build_feature_vector(
            feature_names=feature_names,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            parsed_from_pdf=parsed_values_all,
            manual_overrides=manual_overrides,
        )

        if not has_any:
            st.warning("No usable values detected. Please provide at least some lab or risk‑factor inputs before analyzing.")
            return

        result = predict_risk_pattern(model, metadata, X, completeness=completeness)
        result["features"] = X.to_dict(orient="records")[0]

        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "PDF upload",
            "top_label": result["top_label"],
            "top_proba": result["top_proba"],
            "ood_score": result["ood_score"],
            "probs": dict(zip(result["class_names"], result["calibrated_proba"])),
            "features": result["features"],
        }
        add_to_history(entry, result)

        st.rerun()

def page_manual_entry(model: Pipeline, metadata: Dict[str, Any]):
    render_header(metadata)

    if st.session_state.get("last_result") is not None:
        render_prediction_block(st.session_state["last_result"], metadata)
        st.markdown("---")

    st.subheader("OncoVision\nManual entry (curated variables only)")
    st.write(
        "Skip PDFs and directly enter curated variables for multi‑cancer risk‑pattern analysis. "
        "Use this page when you want to test hypothetical scenarios or when lab values are available in another format."
    )

    feature_names: List[str] = metadata.get("feature_names", [])
    numeric_features: List[str] = metadata.get("numeric_features", [])
    categorical_features: List[str] = metadata.get("categorical_features", [])

    manual_overrides = render_manual_curated_form(feature_names, parsed_from_pdf={})

    analyze_clicked = st.button("Analyze multi‑cancer risk patterns (manual only)")

    if analyze_clicked:
        if model is None:
            st.error("Model not loaded.")
            return

        X, has_any, completeness = build_feature_vector(
            feature_names=feature_names,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            parsed_from_pdf={},
            manual_overrides=manual_overrides,
        )

        if not has_any:
            st.warning("No usable values detected. Please provide at least some lab or risk‑factor inputs before analyzing.")
            return

        result = predict_risk_pattern(model, metadata, X, completeness=completeness)
        result["features"] = X.to_dict(orient="records")[0]

        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "Manual entry",
            "top_label": result["top_label"],
            "top_proba": result["top_proba"],
            "ood_score": result["ood_score"],
            "probs": dict(zip(result["class_names"], result["calibrated_proba"])),
            "features": result["features"],
        }
        add_to_history(entry, result)

        st.rerun()

def page_history(metadata: Dict[str, Any]):
    render_header(metadata)
    st.subheader("History")
    st.write("Review previous predictions in this session.")

    history = st.session_state.get("history", [])
    if not history:
        st.info("No history yet.")
        return

    for i, entry in enumerate(reversed(history), start=1):
        display_top = scale_display_value(entry["top_proba"])
        st.markdown(f"#### #{i} – {entry['timestamp']} – {entry['source']}")
        st.write(f"**Top pattern:** `{pretty_risk_label(entry['top_label'])}` ({display_top * 100:.1f}%)")
        st.write(f"**OOD score:** {entry['ood_score']:.2f}")
        with st.expander("Details"):
            # For details, keep raw balanced probabilities (not doubled) for transparency
            st.json(
                {
                    "probs_balanced": {
                        pretty_risk_label(k): float(v)
                        for k, v in entry["probs"].items()
                    },
                    "features": entry["features"],
                }
            )

def page_global_importance(model: Pipeline, metadata: Dict[str, Any]):
    render_header(metadata)
    st.subheader("Global importance")

    st.write(
        "This page shows global feature importance derived from the trained XGBoost model. "
        "Importance reflects how much each feature contributes to the model's decisions overall."
    )

    df_imp = st.session_state.get("df_imp", None)
    if df_imp is None or df_imp.empty:
        st.info("Feature importance not available.")
        return

    st.markdown("#### Top features by importance")
    plot_feature_importance_chart(df_imp, top_n=30)

    with st.expander("Raw importance table"):
        st.dataframe(df_imp)

def page_model_info(metadata: Dict[str, Any]):
    render_header(metadata)
    st.subheader("Model info")

    st.write("Basic metadata:")
    st.json(
        {
            "version": metadata.get("version"),
            "trained_at": metadata.get("trained_at"),
            "num_features": len(metadata.get("feature_names", [])),
            "num_numeric_features": len(metadata.get("numeric_features", [])),
            "num_categorical_features": len(metadata.get("categorical_features", [])),
            "class_names": metadata.get("class_names", []),
            "temperature": metadata.get("temperature", 1.0),
            "ood_stats": metadata.get("ood_stats", {}),
        }
    )

    with st.expander("Feature names"):
        st.write(metadata.get("feature_names", []))

    with st.expander("Numeric features"):
        st.write(metadata.get("numeric_features", []))

    with st.expander("Categorical features"):
        st.write(metadata.get("categorical_features", []))

def page_feature_explorer(metadata: Dict[str, Any]):
    render_header(metadata)
    st.subheader("Feature explorer")

    feature_names: List[str] = metadata.get("feature_names", [])
    if not feature_names:
        st.info("No feature names found in metadata.")
        return

    selected = st.selectbox("Select a feature to inspect", feature_names)
    st.write(
        "This page can be extended to show distributions, partial dependence, "
        "and other feature-level analyses. In this version, it is a placeholder "
        "wired for future extension."
    )
    st.info(f"Feature explorer for `{selected}` is not fully implemented in this version.")

def page_session_export(metadata: Dict[str, Any]):
    render_header(metadata)
    st.subheader("Session export")

    history = st.session_state.get("history", [])
    if not history:
        st.info("No history to export.")
        return

    export = {
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_version": metadata.get("version"),
        "history": history,
    }

    buf = io.StringIO()
    json.dump(export, buf, indent=2)
    data = buf.getvalue().encode("utf-8")

    st.download_button(
        "Download session JSON",
        data=data,
        file_name="oncovision_session_export.json",
        mime="application/json",
    )

def page_about(metadata: Dict[str, Any]):
    render_header(metadata)
    st.subheader("About")
    st.write(
        "OncoVision is a mock research prototype for exploring multi‑cancer risk patterns "
        "from routine lab reports and related variables. "
        "It is **not** a diagnostic tool and must not be used for clinical decision‑making."
    )
    st.write(
        "This version uses a multi‑class XGBoost model trained on multiple Kaggle datasets, "
        "with class balancing, temperature scaling, and out‑of‑distribution statistics. "
        "All non‑junk variables from the training data are used; the UI exposes a curated subset "
        "for manual entry, while the PDF parser attempts to map as many variables as possible, "
        "including WBC differential (percent and absolute) when present."
    )

# ============================================================
# Main
# ============================================================

def main():
    st.set_page_config(
        page_title="OncoVision – Multi‑Cancer Lab Risk Patterns",
        layout="wide",
    )

    init_session_state()

    model, metadata = load_model_and_metadata()
    if model is not None and (st.session_state.get("df_imp") is None or st.session_state["df_imp"].empty):
        st.session_state["df_imp"] = compute_global_feature_importance(model, metadata)

    page = sidebar_navigation()

    if page == "Home – PDF upload":
        page_home_pdf_upload(model, metadata)
    elif page == "Manual entry (curated)":
        page_manual_entry(model, metadata)
    elif page == "History":
        page_history(metadata)
    elif page == "Global importance":
        page_global_importance(model, metadata)
    elif page == "Model info":
        page_model_info(metadata)
    elif page == "Feature explorer":
        page_feature_explorer(metadata)
    elif page == "Session export":
        page_session_export(metadata)
    elif page == "About":
        page_about(metadata)
    else:
        page_home_pdf_upload(model, metadata)


if __name__ == "__main__":
    main()