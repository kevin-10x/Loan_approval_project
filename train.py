"""Training script for Loan Approval Prediction.

This script loads data/data.csv, preprocesses features, trains a
RandomForest pipeline, evaluates it, and saves the fitted pipeline
and feature column list into the models/ folder.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from loan_utils import ensure_dense


def load_data(path: str = "data/data.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def build_pipeline(num_cols, cat_cols):
    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ]
    )

    # Some sklearn versions return sparse matrices from OneHotEncoder by default.
    # Convert to dense if needed before the classifier for broad compatibility.
    to_dense = FunctionTransformer(ensure_dense)

    pipeline = Pipeline(
        steps=[("preproc", preprocessor), ("to_dense", to_dense), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))]
    )
    return pipeline


def main():
    repo_root = Path(__file__).resolve().parent
    df = load_data(repo_root / "data" / "data.csv")

    # Basic cleaning and target encoding
    df = df.copy()
    df['Loan_Status'] = df['Loan_Status'].map({"Y": 1, "N": 0})

    # Drop identifier if present
    if 'Loan_ID' in df.columns:
        df = df.drop(columns=['Loan_ID'])

    # Separate X/y
    X = df.drop(columns=['Loan_Status'])
    y = df['Loan_Status']

    # Detect column types
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    pipeline = build_pipeline(numeric_cols, categorical_cols)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc:.4f}")
    print("Classification report:\n", classification_report(y_test, preds))

    # Save artifacts
    models_dir = repo_root / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "loan_model.pkl"
    joblib.dump(pipeline, model_path)

    features_path = models_dir / "feature_columns.json"
    with open(features_path, "w", encoding="utf8") as fh:
        json.dump(X.columns.tolist(), fh)

    print(f"Saved model to {model_path}")


if __name__ == '__main__':
    main()