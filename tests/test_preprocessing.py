import pandas as pd
import pytest

from src.load_data import load_config, load_data
from src.preprocessing import (add_features, clean_data, fit_preprocessor,
                               run_preprocessing, transform_data)


@pytest.fixture
def config():
    return load_config("config.yaml")


@pytest.fixture
def sample():
    return load_data("data/sample/sample_customers.csv")


@pytest.fixture
def row(sample):
    """One valid customer, with object columns so tests can inject bad values."""
    return sample.iloc[[0]].astype(object).reset_index(drop=True)


def test_clean_sample_has_no_missing_values(sample):
    assert clean_data(sample).isna().sum().sum() == 0


def test_blank_total_charges_new_customer_is_zero(row):
    row.loc[0, ["tenure", "TotalCharges"]] = [0, " "]
    assert clean_data(row).loc[0, "TotalCharges"] == 0


def test_blank_total_charges_is_estimated(row):
    row.loc[0, ["tenure", "MonthlyCharges", "TotalCharges"]] = [10, 50, ""]
    assert clean_data(row).loc[0, "TotalCharges"] == 500


def test_text_is_normalized(row):
    row.loc[0, ["gender", "Contract"]] = [" male ", "two YEAR"]
    cleaned = clean_data(row)
    assert cleaned.loc[0, "gender"] == "Male"
    assert cleaned.loc[0, "Contract"] == "Two year"


def test_invalid_values_become_missing(row):
    row.loc[0, ["MonthlyCharges", "tenure", "Contract"]] = [-5, 500, "Weekly"]
    cleaned = clean_data(row)
    assert cleaned[["MonthlyCharges", "tenure", "Contract"]].isna().all().all()


def test_duplicates_removed_only_in_training(sample):
    doubled = pd.concat([sample, sample.iloc[[0]]], ignore_index=True)
    assert len(clean_data(doubled)) == len(sample)
    assert len(clean_data(doubled, training=False)) == len(sample) + 1


def test_input_is_not_modified(sample):
    original = sample.copy()
    clean_data(sample)
    pd.testing.assert_frame_equal(sample, original)


def test_missing_column_raises(sample):
    with pytest.raises(ValueError, match="Contract"):
        clean_data(sample.drop(columns="Contract"))


def test_empty_data_raises(sample):
    with pytest.raises(ValueError, match="empty"):
        clean_data(sample.iloc[0:0])


def test_new_features(row):
    row.loc[0, "tenure"] = 60
    featured = add_features(clean_data(row))
    assert featured.loc[0, "tenure_group"] == "49+"
    assert 0 <= featured.loc[0, "num_services"] <= 6


def test_single_customer_matches_training_columns(sample, row):
    train = clean_data(sample)
    preprocessor = fit_preprocessor(train)
    one = row.drop(columns=["Churn", "customerID"])
    one.loc[0, "MonthlyCharges"] = None
    result = transform_data(clean_data(one, training=False), preprocessor)
    assert list(result.columns) == list(transform_data(train, preprocessor).columns)
    assert not result.isna().any().any()


def test_export_creates_files(sample, config, tmp_path):
    config["paths"]["processed_data"] = str(tmp_path / "clean.csv")
    config["preprocessing"]["features_data"] = str(tmp_path / "features.csv")
    config["preprocessing"]["summary_report"] = str(tmp_path / "summary.json")
    summary = run_preprocessing(sample, config)
    assert summary["rows_after"] == len(sample)
    for name in ("clean.csv", "features.csv", "summary.json"):
        assert (tmp_path / name).exists()
