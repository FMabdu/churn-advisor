"""Clean, transform and export the data (Member 2).

clean_data(df) -> df
add_features(df) -> df
fit_preprocessor(train_df) -> fitted transformer
transform_data(df, preprocessor) -> numeric df

All paths, ranges and allowed values come from config.yaml.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.load_data import load_config
from src.logger import get_logger

logger = get_logger(__name__)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
NEW_NUMERIC = "num_services"
NEW_CATEGORY = "tenure_group"
# SeniorCitizen is numeric in the schema but is a 0/1 flag, so it is not scaled.
BINARY_COLUMN = "SeniorCitizen"


def _config(config):
    return config if config is not None else load_config(str(CONFIG_PATH))


def _columns(config):
    """Return (numeric, text) feature columns from the schema."""
    skip = {config["dataset"]["id_column"], config["dataset"]["target_column"],
            BINARY_COLUMN}
    schema = {c: k for c, k in config["schema"].items() if c not in skip}
    numeric = [c for c, kind in schema.items() if kind == "numeric"]
    text = [c for c, kind in schema.items() if kind == "text"]
    return numeric, text


def _allowed(config):
    return {**config["allowed_values"], **config["preprocessing"]["allowed_values"]}


def _normalize_text(series, allowed):
    """Trim spaces, fix letter case and turn unknown values into NaN."""
    lookup = {value.lower(): value for value in allowed}
    cleaned = series.map(
        lambda v: lookup.get(str(v).strip().lower(), np.nan), na_action="ignore"
    ).astype(object)
    # Blank strings are missing values, not invalid ones.
    present = series.notna() & series.astype(str).str.strip().ne("")
    invalid = int((cleaned.isna() & present).sum())
    if invalid:
        logger.warning("%s: %d invalid value(s) set to missing", series.name, invalid)
    return cleaned


def _clean_number(series, rule):
    """Convert to numbers and set values outside the configured range to NaN."""
    values = pd.to_numeric(series, errors="coerce").astype(float)
    invalid = values.isin([np.inf, -np.inf])
    if rule.get("min") is not None:
        invalid |= values < rule["min"]
    if rule.get("max") is not None:
        invalid |= values > rule["max"]
    if invalid.any():
        logger.warning("%s: %d out-of-range value(s) set to missing",
                       series.name, int(invalid.sum()))
    return values.mask(invalid)


def clean_data(df: pd.DataFrame, training: bool = True,
               config: dict | None = None) -> pd.DataFrame:
    """Return a cleaned, readable copy of the data.

    training=True (historical data) removes duplicates and rows without a valid
    Churn label. Use training=False in the app so every uploaded row is kept.
    """
    config = _config(config)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input data is empty.")

    id_column = config["dataset"]["id_column"]
    target = config["dataset"]["target_column"]
    missing = [c for c in config["schema"]
               if c not in (id_column, target) and c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data = df.copy()
    logger.info("Cleaning %d rows (training=%s)", len(data), training)

    if training:
        before = len(data)
        data = data.drop_duplicates()
        if id_column in data.columns:
            repeated = data[id_column].notna() & data.duplicated(subset=id_column)
            data = data[~repeated]
        logger.info("Removed %d duplicate row(s)", before - len(data))

    for column, allowed in _allowed(config).items():
        if column in data.columns:
            data[column] = _normalize_text(data[column], allowed)

    numeric, _ = _columns(config)
    for column in [*numeric, BINARY_COLUMN]:
        data[column] = _clean_number(data[column], config["ranges"].get(column, {}))
    data[BINARY_COLUMN] = data[BINARY_COLUMN].where(data[BINARY_COLUMN].isin([0, 1]))

    # A new customer (tenure 0) has not been billed yet. Otherwise estimate the
    # total as tenure x monthly charge.
    blank = data["TotalCharges"].isna()
    estimate = (data["tenure"] * data["MonthlyCharges"]).mask(data["tenure"] == 0, 0.0)
    data.loc[blank, "TotalCharges"] = estimate[blank]
    logger.info("Filled %d TotalCharges value(s)",
                int(blank.sum() - data["TotalCharges"].isna().sum()))

    if training and target in data.columns:
        before = len(data)
        data = data.dropna(subset=[target])
        logger.info("Removed %d row(s) without a valid label", before - len(data))

    if data.empty:
        raise ValueError("No valid rows left after cleaning.")
    return data.reset_index(drop=True)


def add_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Add num_services and tenure_group to cleaned data."""
    settings = _config(config)["preprocessing"]
    data = df.copy()
    data[NEW_NUMERIC] = (data[settings["service_columns"]] == "Yes").sum(axis=1)

    edges = settings["tenure_bins"]
    starts = [0] + [edge + 1 for edge in edges]
    labels = [f"{a}-{b}" for a, b in zip(starts, edges)] + [f"{starts[-1]}+"]
    groups = pd.cut(data["tenure"], bins=[-1, *edges, np.inf], labels=labels)
    data[NEW_CATEGORY] = groups.astype(object)
    return data


def fit_preprocessor(df: pd.DataFrame, config: dict | None = None):
    """Fit imputation, scaling and one-hot encoding on cleaned TRAINING data.

    Never fit on test data (data leakage). Save the result with joblib so the
    app can reuse it.
    """
    config = _config(config)
    numeric, text = _columns(config)
    number_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    text_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(
            handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        [
            ("num", number_steps, [*numeric, NEW_NUMERIC]),
            ("cat", text_steps, [*text, NEW_CATEGORY]),
            ("binary", SimpleImputer(strategy="most_frequent"), [BINARY_COLUMN]),
        ],
        verbose_feature_names_out=False,
    )
    return preprocessor.fit(add_features(df, config))


def transform_data(df: pd.DataFrame, preprocessor,
                   config: dict | None = None) -> pd.DataFrame:
    """Turn cleaned data into numeric features (the target is not included)."""
    data = add_features(df, config)
    try:
        values = preprocessor.transform(data)
    except Exception:
        logger.exception("Transformation failed")
        raise
    return pd.DataFrame(values, columns=preprocessor.get_feature_names_out(),
                        index=data.index)


def summarize(raw: pd.DataFrame, cleaned: pd.DataFrame, features: pd.DataFrame,
              config: dict | None = None) -> dict:
    """Compare the data before and after processing."""
    id_column = _config(config)["dataset"]["id_column"]
    blanks = raw.replace(r"^\s*$", np.nan, regex=True)
    without_id = [c for c in raw.columns if c != id_column]
    return {
        "rows_before": len(raw),
        "rows_after": len(cleaned),
        "columns_before": raw.shape[1],
        "columns_after_cleaning": cleaned.shape[1],
        "encoded_feature_columns": features.shape[1],
        "missing_before": {k: int(v) for k, v in blanks.isna().sum().items() if v},
        "missing_after_cleaning": int(cleaned.isna().sum().sum()),
        "exact_duplicates_before": int(raw.duplicated().sum()),
        "same_values_different_id": int(raw.duplicated(subset=without_id).sum()),
        "new_columns": [NEW_NUMERIC, NEW_CATEGORY],
    }


def run_preprocessing(df: pd.DataFrame, config: dict | None = None) -> dict:
    """Clean, transform and export df to the paths in config.yaml."""
    config = _config(config)
    target = config["dataset"]["target_column"]
    cleaned = add_features(clean_data(df, config=config), config)
    # Fitted on all rows: for inspection only, not for model evaluation.
    features = transform_data(cleaned, fit_preprocessor(cleaned, config), config)
    summary = summarize(df, cleaned, features, config)

    paths = {
        "clean": Path(config["paths"]["processed_data"]),
        "features": Path(config["preprocessing"]["features_data"]),
        "summary": Path(config["preprocessing"]["summary_report"]),
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(paths["clean"], index=False)
    if target in cleaned.columns:
        features = features.assign(**{target: cleaned[target]})
    features.to_csv(paths["features"], index=False)
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Processed files saved")
    return summary
