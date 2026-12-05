"""Glue code for the Streamlit app: train once, then score customers.

Uses the team's modules (preprocessing, classification, clustering,
recommender). Sensitive features are excluded by model.exclude_features.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.classification import (
    evaluate_model, fit_classifier, predict_churn, split_data, to_binary_target,
)
from src.clustering import assign_clusters, train_clustering
from src.load_data import load_data
from src.logger import get_logger
from src.preprocessing import clean_data, fit_preprocessor, transform_data
from src.recommender import add_recommendations

logger = get_logger(__name__)


def load_training_data(config: dict) -> tuple[pd.DataFrame, Path]:
    """Use the full Kaggle file if present, otherwise the small sample file."""
    for key in ("raw_data", "sample_data"):
        path = Path(config["paths"][key])
        if path.exists():
            logger.info("Training data: %s", path)
            return load_data(str(path)), path
    raise FileNotFoundError(
        "No training data found. Put the Kaggle CSV in data/raw/ "
        "or check paths in config.yaml."
    )


def train_artifacts(config: dict) -> dict:
    """Clean, split, fit preprocessor + model + clustering. Returns a dict."""
    raw_df, source = load_training_data(config)
    target = config["dataset"]["target_column"]

    cleaned = clean_data(raw_df, training=True, config=config)
    y = to_binary_target(cleaned[target])
    X_train, X_test, y_train, y_test = split_data(cleaned, y, config=config)

    preprocessor = fit_preprocessor(X_train, config)  # training part only
    f_train = transform_data(X_train, preprocessor, config)
    f_test = transform_data(X_test, preprocessor, config)

    model = fit_classifier(f_train, y_train, config=config)
    metrics = evaluate_model(model, f_test, y_test)
    kmeans, scaler = train_clustering(cleaned, config=config)

    logger.info("Artifacts ready (train=%d, test=%d)", len(X_train), len(X_test))
    return {
        "preprocessor": preprocessor,
        "model": model,
        "metrics": metrics,
        "kmeans": kmeans,
        "scaler": scaler,
        "F_test": f_test,
        "y_test": y_test,
        "training_source": str(source),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def score_customers(df: pd.DataFrame, artifacts: dict, config: dict) -> pd.DataFrame:
    """Clean, predict, assign segments and add risk level + offer."""
    cleaned = clean_data(df, training=False, config=config)  # keeps every row
    features = transform_data(cleaned, artifacts["preprocessor"], config)

    result = cleaned.copy()
    result["churn_probability"] = predict_churn(artifacts["model"], features).round(3)

    cluster_cols = list(config["clustering"]["features"])
    temp = result.copy()
    for col in cluster_cols:
        temp[col] = temp[col].fillna(temp[col].median())
    temp = assign_clusters(temp, artifacts["kmeans"], artifacts["scaler"], config=config)
    result["cluster"] = temp["cluster"]
    if "cluster_name" in temp.columns:
        result["cluster_name"] = temp["cluster_name"]

    return add_recommendations(result, config=config)