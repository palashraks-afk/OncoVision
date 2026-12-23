# train_model.py
# ============================================================
# OncoVision – Final XGBoost training pipeline (balanced, all vars)
# - All Kaggle datasets
# - Optional embedded synthetic seeds
# - Optional GSE PCA merge
# - Unified __label__ via LABEL_MAP
# - Junk column dropping
# - Likely numeric coercion
# - Use ALL remaining variables (CBC, WBC diff, liver, risk factors, etc.)
# - Class balancing: oversample minority + downsample majority
# - Sparse OneHotEncoder
# - Optional numeric PCA
# - XGBoost classifier (multi:softprob)
# - LabelEncoder for y (0..K-1)
# - Temperature scaling
# - OOD stats
# - Metadata for app (feature_names, class_names, temperature, etc.)
# ============================================================

import os
import time
import pickle
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import log_loss, classification_report
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

import joblib
from xgboost import XGBClassifier

# ============================================================
# Global config
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

KAGGLE_DIR = os.path.join(BASE_DIR, "kaggle")
GSE_DIR = os.path.join(BASE_DIR, "gse")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.pkl")

MODEL_VERSION = "oncovision.xgb.multicancer.v1"

EXPECTED_KAGGLE_FILES = [
    "biased_leukemia_dataset.csv",
    "blood_count_dataset.csv",
    "cancer patient data sets.csv",
    "colorectal_cancer_dataset.csv",
    "dataset_med.csv",
    "holistic_health_lifestyle_dataset.csv",
    "liver_cancer_prediction.csv",
    "synthetic_liver_cancer_dataset.csv",
]

LABEL_MAP: Dict[str, str] = {
    "biased_leukemia_dataset.csv": "leukemia_like_pattern",
    "blood_count_dataset.csv": "baseline_blood_pattern",
    "cancer patient data sets.csv": "mixed_medical_pattern",
    "colorectal_cancer_dataset.csv": "colorectal_like_pattern",
    "dataset_med.csv": "general_cancer_risk_pattern",
    "holistic_health_lifestyle_dataset.csv": "lifestyle_risk_pattern",
    "liver_cancer_prediction.csv": "liver_like_pattern",
    "synthetic_liver_cancer_dataset.csv": "liver_like_pattern",
}

JUNK_COL_KEYWORDS = [
    "id",
    "patientid",
    "patient_id",
    "recordid",
    "record_id",
    "unnamed",
    "index",
]

LIKELY_NUMERIC_HINTS = [
    "age",
    "count",
    "level",
    "rate",
    "ratio",
    "index",
    "volume",
    "width",
    "bmi",
    "height",
    "weight",
    "wbc",
    "rbc",
    "hgb",
    "hct",
    "mcv",
    "mch",
    "mchc",
    "plt",
    "ldh",
    "crp",
    "%",
]

# This is UI-only; training uses ALL non-junk variables.
CURATED_25_FOR_UI = [
    "Age",
    "White Blood Cells",
    "Hemoglobin",
    "Platelet Count",
    "Mch",
    "Rdw",
    "Neutrophil %",
    "Monocyte %",
    "Basophil %",
    "Esr Rate",
    "Albumin Level",
    "Family History Of Cancer",
    "Chronic Condition Flag",
    "Bmi",
    "Red Blood Cells",
    "Hematocrit",
    "Mcv",
    "Mchc",
    "Mean Platelet Volume",
    "Lymphocyte %",
    "Eosinophil %",
    "Crp Level",
    "Ldh Level",
    "Smoking Status",
    "Genetic Mutation Flag",
]

# ============================================================
# Logging
# ============================================================

def log(msg: str) -> None:
    print(f"[INFO] {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def err(msg: str) -> None:
    print(f"[ERROR] {msg}")


# ============================================================
# Helpers
# ============================================================

def is_junk_column(col: str) -> bool:
    lc = col.strip().lower()
    for kw in JUNK_COL_KEYWORDS:
        if kw in lc:
            return True
    return False


def discover_kaggle_files() -> List[str]:
    if not os.path.exists(KAGGLE_DIR):
        warn(f"Kaggle directory not found: {KAGGLE_DIR}")
        return []
    files = []
    for fname in os.listdir(KAGGLE_DIR):
        if fname.lower().endswith(".csv"):
            files.append(os.path.join(KAGGLE_DIR, fname))
    if not files:
        warn("No CSV files found in kaggle/ directory.")
    else:
        log(f"Discovered {len(files)} Kaggle CSV files.")
    return files


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    original_cols = df.columns.tolist()
    new_cols = []
    for c in original_cols:
        nc = c.strip()
        nc = nc.replace("\n", " ")
        nc = nc.replace("\r", " ")
        nc = " ".join(nc.split())
        nc = nc.lower().replace(" ", "_")
        new_cols.append(nc)
    df = df.copy()
    df.columns = new_cols
    return df


def coerce_likely_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        lc = col.lower()
        if any(hint in lc for hint in LIKELY_NUMERIC_HINTS):
            try:
                df[col] = pd.to_numeric(df[col])
            except Exception:
                pass
    return df


def get_embedded_synthetic_seed_df() -> pd.DataFrame:
    warn("get_embedded_synthetic_seed_df() stub used – returning empty DataFrame.")
    return pd.DataFrame()


def maybe_load_gse_pca() -> Tuple[pd.DataFrame, List[str]]:
    gse_path = os.path.join(GSE_DIR, "gse_pca_components.csv")
    if not os.path.exists(gse_path):
        log("No GSE PCA file found – skipping GSE integration.")
        return pd.DataFrame(), []

    log(f"Loading GSE PCA components from: {gse_path}")
    gse_df = pd.read_csv(gse_path)
    gse_df = normalize_column_names(gse_df)

    pca_cols = [c for c in gse_df.columns if c.lower().startswith("gse_pca_")]
    if not pca_cols:
        warn("GSE PCA file found but no gse_pca_* columns detected – skipping.")
        return pd.DataFrame(), []

    return gse_df, pca_cols


def apply_temperature_scaling(probs: np.ndarray, T: float) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    probs = np.clip(probs, 1e-12, 1.0)
    logits = np.log(probs)
    logits = logits / max(T, 1e-6)
    exps = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exps / np.sum(exps, axis=-1, keepdims=True)


def find_optimal_temperature(val_proba: np.ndarray, val_labels: np.ndarray) -> float:
    best_T = 1.0
    best_loss = float("inf")
    Ts = np.linspace(0.5, 3.0, 26)
    for T in Ts:
        calibrated = apply_temperature_scaling(val_proba, T)
        loss = log_loss(val_labels, calibrated)
        if loss < best_loss:
            best_loss = loss
            best_T = T
    log(f"Optimal temperature T = {best_T:.3f} (val NLL = {best_loss:.4f})")
    return float(best_T)


def load_single_kaggle_csv(path: str) -> pd.DataFrame:
    fname = os.path.basename(path)
    log(f"Loading Kaggle CSV: {path}")
    df = pd.read_csv(path)

    df = normalize_column_names(df)

    drop_cols = [c for c in df.columns if is_junk_column(c)]
    if drop_cols:
        log(f"Dropping junk columns from {fname}: {drop_cols}")
        df = df.drop(columns=drop_cols)

    df = coerce_likely_numeric(df)

    if fname in LABEL_MAP:
        df["__label__"] = LABEL_MAP[fname]
    else:
        warn(f"No label mapping defined for file: {fname}. Assigning 'general_cancer_risk_pattern'.")
        df["__label__"] = "general_cancer_risk_pattern"

    return df


def load_kaggle_tabular() -> pd.DataFrame:
    paths = discover_kaggle_files()
    if not paths:
        raise RuntimeError("No Kaggle CSVs found in kaggle/ directory.")

    all_dfs: List[pd.DataFrame] = []
    for path in paths:
        df = load_single_kaggle_csv(path)
        all_dfs.append(df)

    tabular = pd.concat(all_dfs, ignore_index=True)
    log(f"Combined real + synthetic tabular shape (before embedded seeds): {tabular.shape}")
    return tabular


def infer_feature_types(df: pd.DataFrame, label_col: str = "__label__") -> Tuple[List[str], List[str]]:
    feature_cols = [c for c in df.columns if c != label_col]
    numeric_features = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in feature_cols if c not in numeric_features]
    log(f"Inferred numeric features: {len(numeric_features)}")
    log(f"Inferred categorical features: {len(categorical_features)}")
    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
    use_numeric_pca: bool = True,
    numeric_pca_components: int = 20,
) -> ColumnTransformer:
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ]
    if use_numeric_pca and numeric_features:
        numeric_steps.append(("pca", PCA(n_components=min(numeric_pca_components, len(numeric_features)))))

    numeric_transformer = Pipeline(steps=numeric_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def downsample_if_needed(
    df: pd.DataFrame,
    label_col: str,
    max_rows: int = 500000,
    random_state: int = 42,
) -> pd.DataFrame:
    n = len(df)
    if n <= max_rows:
        log(f"No global downsampling needed (rows={n} <= {max_rows}).")
        return df

    log(f"Downsampling from {n} to {max_rows} rows (stratified by {label_col}).")
    frac = max_rows / float(n)
    df_small, _ = train_test_split(
        df,
        train_size=frac,
        stratify=df[label_col],
        random_state=random_state,
    )
    log(f"Downsampled shape: {df_small.shape}")
    return df_small


def balanced_resample(
    df: pd.DataFrame,
    label_col: str,
    target_min: int = 3000,
    target_max: int = 6000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Balance classes by:
    - Oversampling minority classes up to target_min.
    - Downsampling majority classes down to target_max.
    """
    if label_col not in df.columns:
        return df

    rng = np.random.default_rng(random_state)
    counts = df[label_col].value_counts()
    log(f"Class counts before balancing:\n{counts}")

    balanced_parts = []
    for cls, cnt in counts.items():
        cls_df = df[df[label_col] == cls]
        if cnt < target_min:
            needed = target_min - cnt
            idx = rng.integers(0, len(cls_df), size=needed)
            sampled = cls_df.iloc[idx].copy()
            cls_bal = pd.concat([cls_df, sampled], ignore_index=True)
        elif cnt > target_max:
            cls_bal = cls_df.sample(n=target_max, random_state=random_state)
        else:
            cls_bal = cls_df
        balanced_parts.append(cls_bal)

    df_bal = pd.concat(balanced_parts, ignore_index=True)
    counts_after = df_bal[label_col].value_counts()
    log(f"Class counts after balancing:\n{counts_after}")
    return df_bal


# ============================================================
# Main
# ============================================================

def main():
    # 1. Load Kaggle tabular
    tabular = load_kaggle_tabular()

    # 2. Embedded synthetic seeds (stub)
    seed_df = get_embedded_synthetic_seed_df()
    if not seed_df.empty:
        log(f"Adding embedded synthetic seed rows: {seed_df.shape[0]} rows.")
        tabular = pd.concat([tabular, seed_df], ignore_index=True)
    else:
        log("No embedded synthetic seed rows added.")

    # 3. Optional GSE PCA
    gse_df, gse_pca_cols = maybe_load_gse_pca()
    if not gse_df.empty and "patient_id" in tabular.columns and "patient_id" in gse_df.columns:
        log("Merging GSE PCA components into tabular data on 'patient_id'.")
        tabular = tabular.merge(gse_df[["patient_id"] + gse_pca_cols], on="patient_id", how="left")
    elif not gse_df.empty:
        warn("GSE PCA loaded but 'patient_id' not found in both tables – skipping merge.")

    # 4. Ensure label
    if "__label__" not in tabular.columns:
        raise RuntimeError("Combined tabular data has no '__label__' column. Label mapping is broken.")

    tabular = tabular[~tabular["__label__"].isna()].copy()
    tabular["__label__"] = tabular["__label__"].astype(str)

    # 5. Class balancing (oversample minority + downsample majority)
    tabular = balanced_resample(tabular, "__label__", target_min=3000, target_max=6000)

    # 6. Global downsampling if too large (memory safety)
    tabular = downsample_if_needed(tabular, label_col="__label__", max_rows=500000)

    # 7. Split features/labels
    y_labels_str = tabular["__label__"].astype(str).values
    X = tabular.drop(columns=["__label__"])

    # 8. Label encode y to integers 0..K-1 for XGBoost
    le = LabelEncoder()
    y_labels_int = le.fit_transform(y_labels_str)
    class_ints = np.unique(y_labels_int)
    class_strs = le.inverse_transform(class_ints)
    log(f"LabelEncoder classes (int -> str): {dict(zip(class_ints, class_strs))}")

    # 9. Infer feature types (use ALL remaining variables)
    numeric_features, categorical_features = infer_feature_types(tabular, label_col="__label__")

    # 10. Force categoricals to string
    for col in categorical_features:
        if col in X.columns:
            X[col] = X[col].astype(str)

    # 11. Train/val split (on encoded labels)
    X_train, X_val, y_train_int, y_val_int = train_test_split(
        X, y_labels_int, test_size=0.2, random_state=42, stratify=y_labels_int
    )

    # 12. Preprocessor + XGBoost
    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        use_numeric_pca=True,
        numeric_pca_components=20,
    )

    clf = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        num_class=len(class_ints),
    )

    model = Pipeline(
        steps=[
            ("pre", preprocessor),
            ("clf", clf),
        ]
    )

    log("Fitting XGBoost model (with integer-encoded labels)...")
    model.fit(X_train, y_train_int)

    # 13. Validation
    log("Computing validation probabilities for temperature scaling...")
    val_proba = model.predict_proba(X_val)
    y_val_pred_int = model.predict(X_val)
    y_val_pred_str = le.inverse_transform(y_val_pred_int)
    y_val_str = le.inverse_transform(y_val_int)

    log("Validation classification report (pre-calibration, decoded to string labels):")
    print(classification_report(y_val_str, y_val_pred_str))

    # 14. Temperature scaling (on integer labels)
    T_opt = find_optimal_temperature(val_proba, y_val_int)

    # 15. OOD stats
    max_proba = val_proba.max(axis=1)
    ood_stats = {
        "val_max_proba_mean": float(max_proba.mean()),
        "val_max_proba_std": float(max_proba.std()),
        "val_max_proba_q05": float(np.quantile(max_proba, 0.05)),
        "val_max_proba_q95": float(np.quantile(max_proba, 0.95)),
    }
    log(f"Validation max-proba stats: {ood_stats}")

    # 16. Feature names and class names for metadata
    feature_names = X.columns.tolist()
    class_names = list(class_strs)

    # 17. Label maps
    int_to_str = {int(i): str(lbl) for i, lbl in zip(class_ints, class_strs)}
    str_to_int = {str(lbl): int(i) for i, lbl in zip(class_ints, class_strs)}

    # 18. Metadata
    metadata: Dict[str, Any] = {
        "version": MODEL_VERSION,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "feature_names": feature_names,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "curated_25_for_ui": CURATED_25_FOR_UI,
        "label_int_to_str": int_to_str,
        "label_str_to_int": str_to_int,
        "class_names": class_names,
        "temperature": T_opt,
        "ood_stats": ood_stats,
        "notes": (
            "Final XGBClassifier with sklearn ColumnTransformer; "
            "Kaggle + optional synthetic seeds; optional GSE PCA; "
            "numeric PCA; temperature scaling; OOD stats. "
            "Labels are integer-encoded for XGBoost (0..K-1) and "
            "decoded to strings via LabelEncoder. "
            "All available non-junk variables used for training; "
            "UI exposes a curated subset for manual entry."
        ),
    }

    # 19. Save artifacts
    artifact = {
        "model": model,
        "label_encoder": le,
    }

    log(f"Saving model artifact to: {MODEL_PATH}")
    joblib.dump(artifact, MODEL_PATH)

    log(f"Saving metadata pickle to: {METADATA_PATH}")
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)

    log("Training complete.")


if __name__ == "__main__":
    main()