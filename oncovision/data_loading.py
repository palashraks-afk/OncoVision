import os
import pandas as pd
import pyreadstat
from .config import NHANES_DIR, KAGGLE_DIR

def _load_single_xpt(path):
    try:
        df, _ = pyreadstat.read_xport(path)
        return df
    except:
        try:
            df, _ = pyreadstat.read_xport(path, encoding="latin1")
            return df
        except Exception as e:
            print(f"Skipping unreadable XPT {path}: {e}")
            return None

def load_all_datasets():
    dfs = []

    # NHANES
    for root, _, files in os.walk(NHANES_DIR):
        for f in files:
            if f.lower().endswith(".xpt"):
                df = _load_single_xpt(os.path.join(root, f))
                if df is not None:
                    dfs.append(df)

    # Kaggle
    for root, _, files in os.walk(KAGGLE_DIR):
        for f in files:
            if f.lower().endswith(".csv"):
                try:
                    df = pd.read_csv(os.path.join(root, f))
                    dfs.append(df)
                except Exception as e:
                    print(f"Skipping unreadable CSV {f}: {e}")

    if not dfs:
        raise RuntimeError("No usable datasets found.")

    # Union of numeric columns
    numeric_union = set()
    for df in dfs:
        numeric_union |= set(df.select_dtypes(include="number").columns)

    feature_cols = sorted(list(numeric_union))

    aligned = []
    for df in dfs:
        aligned.append(df.reindex(columns=feature_cols))

    combined = pd.concat(aligned, ignore_index=True)
    print("Loaded datasets:", combined.shape)
    return combined