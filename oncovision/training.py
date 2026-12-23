from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

from .data_loading import load_all_datasets
from .preprocessing import prepare_features_and_target, train_val_split, build_preprocessing_pipeline
from .model_utils import save_artifacts

def train_models():
    df = load_all_datasets()
    X, y, feature_names, class_names = prepare_features_and_target(df)
    X_train, X_val, y_train, y_val = train_val_split(X, y)

    imputer, scaler, X_train_proc = build_preprocessing_pipeline(X_train)
    X_val_proc = scaler.transform(imputer.transform(X_val))

    rf = RandomForestClassifier(n_estimators=250, n_jobs=-1)
    rf.fit(X_train_proc, y_train)
    rf_acc = rf.score(X_val_proc, y_val)

    xgb = XGBClassifier(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss"
    )
    xgb.fit(X_train_proc, y_train)
    xgb_acc = xgb.score(X_val_proc, y_val)

    best_model = xgb if xgb_acc > rf_acc else rf

    save_artifacts(best_model, (imputer, scaler), feature_names, class_names)

    print("RF:", rf_acc, "XGB:", xgb_acc)