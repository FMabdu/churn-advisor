"""Churn classification: training, evaluation, prediction, and plots."""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
)
from sklearn.model_selection import train_test_split

from src.logger import get_logger
from src.settings import get_section

logger = get_logger(__name__)

MODEL_TYPES = ("logistic", "random_forest")
_YES_NO = {"yes": 1, "no": 0}


def to_binary_target(y) -> pd.Series:
    """Convert a Yes/No (or already 0/1) target into integers 0/1."""
    y = pd.Series(y)
    if pd.api.types.is_numeric_dtype(y):  # also covers bool
        return y.astype(int)
    mapped = y.astype(str).str.strip().str.lower().map(_YES_NO)
    if mapped.isna().any():
        bad = sorted(set(y[mapped.isna()].astype(str)))
        raise ValueError(f"Target must be Yes/No or 0/1, found: {bad}")
    return mapped.astype(int)


def drop_excluded_features(X: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Drop columns listed in model.exclude_features (e.g. sensitive attributes).

    Works for one-hot columns too: excluding 'gender' also drops 'gender_Male'.
    """
    exclude = get_section("model", config).get("exclude_features") or []
    to_drop = [c for c in X.columns
               if any(c == e or c.startswith(f"{e}_") for e in exclude)]
    if to_drop:
        logger.info("Excluding features from the model: %s", to_drop)
    return X.drop(columns=to_drop)


def split_data(X, y, test_size=None, random_state=None, config=None):
    """Stratified train/test split (settings come from config.yaml)."""
    cfg = get_section("model", config)
    test_size = cfg["test_size"] if test_size is None else test_size
    random_state = cfg["random_state"] if random_state is None else random_state
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def evaluate_model(model, X_test, y_test) -> dict:
    """Return accuracy, precision, recall, f1, roc_auc, confusion matrix."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def train_classifier(X, y, model_type=None, config=None):
    """Train a model and return (model, metrics, X_test, y_test).

    model_type: "logistic" or "random_forest". If None, uses
    model.default_model from config.yaml. Anything else raises ValueError.
    y can be Yes/No or 0/1.
    """
    cfg = get_section("model", config)
    model_type = model_type or cfg["default_model"]
    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Use one of {MODEL_TYPES}."
        )
    y = to_binary_target(y)
    try:
        X = drop_excluded_features(X, config)
        X_train, X_test, y_train, y_test = split_data(X, y, config=config)
        if model_type == "logistic":
            model = LogisticRegression(
                max_iter=cfg["logistic_max_iter"],
                class_weight="balanced",
                random_state=cfg["random_state"],
            )
        else:  # random_forest
            model = RandomForestClassifier(
                n_estimators=cfg["random_forest_trees"],
                class_weight="balanced",
                random_state=cfg["random_state"],
            )
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        logger.info("Trained %s | recall=%.3f auc=%.3f",
                    model_type, metrics["recall"], metrics["roc_auc"])
        return model, metrics, X_test, y_test
    except Exception:
        logger.exception("Training failed")
        raise


def predict_churn(model, X) -> np.ndarray:
    """Return churn risk scores (between 0 and 1).

    If X is a DataFrame it is aligned to the columns the model was trained on
    (extra columns are ignored, order is fixed). Missing columns raise a
    clear error.
    """
    if isinstance(X, pd.DataFrame) and hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        missing = [c for c in expected if c not in X.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        X = X[expected]
    return model.predict_proba(X)[:, 1]


def get_feature_importance(model, feature_names=None, top_n=10) -> pd.Series:
    """Top features (Random Forest importances or |LR coefficients|)."""
    if feature_names is None:
        feature_names = model.feature_names_in_
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.abs(model.coef_[0])
    return pd.Series(values, index=feature_names).nlargest(top_n)


def get_coefficients(model, feature_names=None) -> pd.Series:
    """Signed Logistic Regression coefficients, sorted.

    Positive = raises churn risk, negative = lowers it.
    """
    if not hasattr(model, "coef_"):
        raise ValueError("Signed coefficients are only available for Logistic Regression.")
    if feature_names is None:
        feature_names = model.feature_names_in_
    return pd.Series(model.coef_[0], index=feature_names).sort_values()


def plot_confusion_matrix(model, X_test, y_test):
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax)
    return fig


def plot_roc_curve(model, X_test, y_test):
    fig, ax = plt.subplots()
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    return fig


def _default_model_path(config=None) -> Path:
    return Path(get_section("paths", config)["models_dir"]) / "classifier.joblib"


def save_model(model, path=None, config=None):
    path = Path(path) if path else _default_model_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)


def load_model(path=None, config=None):
    path = Path(path) if path else _default_model_path(config)
    return joblib.load(path)