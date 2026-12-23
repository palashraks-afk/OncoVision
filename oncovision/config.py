import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
NHANES_DIR = os.path.join(DATA_ROOT, "nhanes")
KAGGLE_DIR = os.path.join(DATA_ROOT, "kaggle")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURE_META_PATH = os.path.join(MODELS_DIR, "feature_metadata.json")

TARGET_COLUMN = "label"
RANDOM_STATE = 42

CANCER_TYPES = [
    "Colorectal cancer",
    "Liver cancer",
    "Lung cancer",
    "Breast cancer",
    "Leukemia"
]