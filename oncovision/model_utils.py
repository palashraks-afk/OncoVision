import os
import json
import pickle
from .config import MODEL_PATH, SCALER_PATH, FEATURE_META_PATH

def save_artifacts(model, scaler_pipeline, feature_names, class_names):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler_pipeline, f)

    meta = {
        "feature_names": list(feature_names),
        "class_names": list(class_names)
    }

    with open(FEATURE_META_PATH, "w") as f:
        json.dump(meta, f)

def load_artifacts():
    if not (
        os.path.exists(MODEL_PATH)
        and os.path.exists(SCALER_PATH)
        and os.path.exists(FEATURE_META_PATH)
    ):
        return None, None, None

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(SCALER_PATH, "rb") as f:
        scaler_pipeline = pickle.load(f)

    with open(FEATURE_META_PATH, "r") as f:
        feature_meta = json.load(f)

    return model, scaler_pipeline, feature_meta