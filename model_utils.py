# model_utils.py

import json
import os
from typing import Any, Dict, Optional, Tuple

import joblib


BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler_pipeline.pkl")
META_PATH = os.path.join(MODELS_DIR, "feature_metadata.json")


def artifacts_exist() -> bool:
    """Check if all required model artifacts exist."""
    return (
        os.path.exists(MODEL_PATH)
        and os.path.exists(SCALER_PATH)
        and os.path.exists(META_PATH)
    )


def load_artifacts() -> Tuple[Optional[Any], Optional[Any], Optional[Dict]]:
    """Load model, scaler pipeline, and metadata if they exist."""
    if not artifacts_exist():
        return None, None, None

    model = joblib.load(MODEL_PATH)
    scaler_pipeline = joblib.load(SCALER_PATH)

    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return model, scaler_pipeline, meta