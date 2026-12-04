"""اختبارات pytest لمرحلتي Load و Validate.
شغّليها بالأمر:  pytest -v
"""
import io

import pandas as pd
import pytest

from src.load_data import DataLoadError, load_config, load_data
from src.validation import (ValidationError, check_allowed_values, check_duplicates,
                            check_missing_values, check_ranges, check_required_columns,
                            validate_data)


@pytest.fixture
def config():
    return load_config("config.yaml")


@pytest.fixture
def sample_df():
    return load_data("data/sample/sample_customers.csv")


# ---------- load_data ----------
def test_load_sample_ok(sample_df):
    assert len(sample_df) == 10 and "Churn" in sample_df.columns


def test_load_missing_file_raises():
    with pytest.raises(DataLoadError):
        load_data("data/not_a_real_file.csv")


def test_load_empty_file_raises():
    with pytest.raises(DataLoadError):
        load_data(io.StringIO(""))


def test_load_headers_only_raises():
    with pytest.raises(DataLoadError):
        load_data(io.StringIO("a,b,c\n"))


def test_load_config_missing_raises():
    with pytest.raises(DataLoadError):
        load_config("no_config.yaml")


# ---------- validate_data ----------
def test_valid_sample_has_no_errors(sample_df, config):
    report = validate_data(sample_df, config)
    assert report["is_valid"] is True and report["errors"] == []


def test_blank_total_charges_detected_as_missing(sample_df):
    assert check_missing_values(sample_df).get("TotalCharges") == 1


def test_missing_columns_is_error(sample_df, config):
    report = validate_data(sample_df.drop(columns=["Churn", "tenure"]), config)
    assert report["is_valid"] is False
    assert "Churn" in report["details"]["missing_columns"]


def test_raise_on_error(sample_df, config):
    with pytest.raises(ValidationError):
        validate_data(sample_df.drop(columns=["Churn"]), config, raise_on_error=True)


def test_empty_dataframe_is_error(config):
    assert validate_data(pd.DataFrame(), config)["is_valid"] is False


def test_negative_values_flagged(sample_df, config):
    df = sample_df.copy()
    df.loc[0, "tenure"] = -5
    df.loc[1, "MonthlyCharges"] = -10
    out = check_ranges(df, config["ranges"])
    assert "tenure" in out and "MonthlyCharges" in out


def test_unexpected_category_flagged(sample_df, config):
    df = sample_df.copy()
    df.loc[0, "Contract"] = "Weekly"
    assert "Contract" in check_allowed_values(df, config["allowed_values"])


def test_duplicates_detected(sample_df):
    df = pd.concat([sample_df, sample_df.iloc[[0]]], ignore_index=True)
    assert check_duplicates(df, "customerID")["duplicate_rows"] == 1


def test_non_numeric_text_in_numeric_column(sample_df, config):
    df = sample_df.copy()
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(object)
    df.loc[0, "MonthlyCharges"] = "abc"
    report = validate_data(df, config)
    assert "MonthlyCharges" in report["details"]["bad_types"]


def test_required_columns_helper(sample_df, config):
    assert check_required_columns(sample_df, config["schema"]) == []
