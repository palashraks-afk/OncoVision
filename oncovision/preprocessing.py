import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from .config import TARGET_COLUMN, RANDOM_STATE, CANCER_TYPES

def prepare_features_and_target(df):
    numeric_cols = df.select_dtypes(include="number").columns
    X = df[numeric_cols]

    if TARGET_COLUMN in df.columns:
        y = df[TARGET_COLUMN]
    else:
        base = numeric_cols[0]
        q = df[base].quantile([0.2, 0.4, 0.6, 0.8]).values
        y = np.digitize(df[base], q)
        y = np.clip(y, 0, 4)

    return X, y, list(numeric_cols), CANCER_TYPES

def train_val_split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

def build_preprocessing_pipeline(X_train):
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_train)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    return imputer, scaler, X_scaled