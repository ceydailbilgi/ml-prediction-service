"""Train the Telco churn model and save it as one scikit-learn Pipeline.

Usage:  python train.py
Outputs: model.joblib, metrics.json
"""
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET_COLUMN

SEED = 42


def load_data(path: str = "telco.csv"):
    df = pd.read_csv(path)
    # "None" is read as missing by pandas, but it is a real category here (no offer / no internet).
    df["Offer"] = df["Offer"].fillna("None")
    df["Internet Type"] = df["Internet Type"].fillna("None")
    X = df[FEATURES]
    y = (df[TARGET_COLUMN].str.strip().str.lower() == "yes").astype(int)
    return X, y


def build_pipeline(**rf_params) -> Pipeline:
    """Encoding lives inside the pipeline, so training and serving use exactly the same steps."""
    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
    ])
    params = dict(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                  random_state=SEED, n_jobs=-1)
    params.update(rf_params)
    return Pipeline([("preprocessor", preprocessor), ("classifier", RandomForestClassifier(**params))])


def main() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    cv_auc = cross_val_score(
        build_pipeline(), X_train, y_train,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="roc_auc").mean()

    model = build_pipeline().fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "dataset": "IBM Telco Customer Churn (7,043 customers)",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_roc_auc": round(float(cv_auc), 4),
        "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
        "test_accuracy": round(accuracy_score(y_test, pred), 4),
        "test_precision_churn": round(precision_score(y_test, pred), 4),
        "test_recall_churn": round(recall_score(y_test, pred), 4),
        "test_f1_churn": round(f1_score(y_test, pred), 4),
    }
    print(json.dumps(metrics, indent=2))

    joblib.dump(model, "model.joblib", compress=3)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved model.joblib and metrics.json")


if __name__ == "__main__":
    main()
