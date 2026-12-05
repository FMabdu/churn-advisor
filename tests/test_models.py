"""Tests for the AI part: classification, clustering, recommender.

All tests use small synthetic data and a small in-test config, so they run in
seconds and do not depend on the real dataset or on model results.
One test (test_real_config_...) checks that the real config.yaml contains
every setting the AI modules need.

Run from the project root:   pytest -v
"""
import inspect

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.classification import (
    split_data, train_classifier, predict_churn, evaluate_model,
    get_feature_importance, get_coefficients, to_binary_target,
    drop_excluded_features, plot_confusion_matrix, plot_roc_curve,
    save_model, load_model,
)
from src.clustering import (
    find_best_k, train_clustering, assign_clusters, profile_clusters,
    plot_elbow_silhouette, plot_clusters, save_clustering, load_clustering,
)
from src.load_data import load_config
from src.recommender import (
    get_risk_level, recommend_offer, add_recommendations,
)


# ============================ fixtures ============================
@pytest.fixture(scope="module")
def cfg():
    """Small config used by the tests (independent of config.yaml)."""
    return {
        "paths": {"models_dir": "models"},
        "dataset": {"target_column": "Churn"},
        "model": {
            "random_state": 42, "test_size": 0.2, "default_model": "logistic",
            "logistic_max_iter": 1000, "random_forest_trees": 50,
            "exclude_features": ["gender", "SeniorCitizen"],
        },
        "clustering": {
            "features": ["tenure", "MonthlyCharges", "TotalCharges"],
            "k": 3, "k_range": [2, 4],
            "names": {0: "Segment A", 1: "Segment B"},
        },
        "recommender": {
            "high_risk": 0.70, "medium_risk": 0.35,
            "high_charges": 80, "new_customer_months": 12,
        },
    }


@pytest.fixture(scope="module")
def xy():
    """Small imbalanced classification problem (about 30% positives)."""
    X, y = make_classification(
        n_samples=500, n_features=6, n_informative=4,
        weights=[0.7, 0.3], random_state=0,
    )
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    return X, pd.Series(y, name="Churn")


@pytest.fixture(scope="module")
def customers():
    """Fake customer table with the columns clustering needs (Churn is Yes/No)."""
    rng = np.random.default_rng(0)
    n = 300
    tenure = rng.integers(1, 72, n)
    monthly = rng.uniform(20, 110, n).round(2)
    return pd.DataFrame({
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": (tenure * monthly).round(2),
        "Churn": rng.choice(["Yes", "No"], n),
    })


# ============================== config ==============================
def test_real_config_has_all_ai_settings():
    """config.yaml (the real file) must contain every setting the AI modules read."""
    real = load_config()
    assert {"random_state", "test_size", "default_model",
            "logistic_max_iter", "random_forest_trees"} <= set(real["model"])
    assert {"features", "k", "k_range"} <= set(real["clustering"])
    assert {"high_risk", "medium_risk", "high_charges",
            "new_customer_months"} <= set(real["recommender"])
    assert "models_dir" in real["paths"]
    assert real["dataset"]["target_column"]


# ========================== classification ==========================
@pytest.mark.parametrize("model_type", ["logistic", "random_forest"])
def test_train_returns_model_and_valid_metrics(xy, cfg, model_type):
    X, y = xy
    model, metrics, X_test, y_test = train_classifier(X, y, model_type, config=cfg)
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0 <= metrics[key] <= 1
    assert len(metrics["confusion_matrix"]) == 2
    assert len(X_test) == len(y_test)


def test_default_model_comes_from_config(xy, cfg):
    X, y = xy
    model, _, _, _ = train_classifier(X, y, config=cfg)
    assert model.__class__.__name__ == "LogisticRegression"


def test_unknown_model_type_raises(xy, cfg):
    X, y = xy
    with pytest.raises(ValueError):
        train_classifier(X, y, model_type="randomforest", config=cfg)


def test_yes_no_target_is_accepted(xy, cfg):
    X, y = xy
    y_text = y.map({0: "No", 1: "Yes"})
    _, metrics, _, _ = train_classifier(X, y_text, config=cfg)
    assert 0 <= metrics["recall"] <= 1


def test_to_binary_target_rejects_unknown_labels():
    assert list(to_binary_target(["Yes", "No", "yes"])) == [1, 0, 1]
    with pytest.raises(ValueError):
        to_binary_target(["Yes", "Maybe"])


def test_split_is_stratified(xy, cfg):
    X, y = xy
    _, _, y_train, y_test = split_data(X, y, config=cfg)
    assert abs(y_train.mean() - y.mean()) < 0.02
    assert abs(y_test.mean() - y.mean()) < 0.02


def test_split_is_reproducible(xy, cfg):
    X, y = xy
    a = split_data(X, y, config=cfg)[1].index
    b = split_data(X, y, config=cfg)[1].index
    assert list(a) == list(b)


def test_sensitive_features_are_excluded(xy, cfg):
    X, y = xy
    X = X.copy()
    X["gender_Male"] = (X["f0"] > 0).astype(int)
    X["SeniorCitizen"] = (X["f1"] > 0).astype(int)
    assert "gender_Male" not in drop_excluded_features(X, cfg).columns
    model, _, _, _ = train_classifier(X, y, config=cfg)
    assert "gender_Male" not in model.feature_names_in_
    assert "SeniorCitizen" not in model.feature_names_in_
    # predicting with the full table (extra columns) still works
    assert len(predict_churn(model, X)) == len(X)


def test_predict_churn_range_and_shape(xy, cfg):
    X, y = xy
    model, _, X_test, _ = train_classifier(X, y, config=cfg)
    proba = predict_churn(model, X_test)
    assert proba.shape == (len(X_test),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_predict_churn_missing_column_raises(xy, cfg):
    X, y = xy
    model, _, X_test, _ = train_classifier(X, y, config=cfg)
    with pytest.raises(ValueError):
        predict_churn(model, X_test.drop(columns=["f0"]))


@pytest.mark.parametrize("model_type", ["logistic", "random_forest"])
def test_feature_importance_top_n(xy, cfg, model_type):
    X, y = xy
    model, _, _, _ = train_classifier(X, y, model_type, config=cfg)
    top = get_feature_importance(model, top_n=3)
    assert len(top) == 3
    assert set(top.index) <= set(X.columns)


def test_signed_coefficients_sorted_and_logistic_only(xy, cfg):
    X, y = xy
    lr, _, _, _ = train_classifier(X, y, "logistic", config=cfg)
    coefs = get_coefficients(lr)
    assert len(coefs) == X.shape[1]
    assert coefs.is_monotonic_increasing
    rf, _, _, _ = train_classifier(X, y, "random_forest", config=cfg)
    with pytest.raises(ValueError):
        get_coefficients(rf)


def test_classification_plots_return_figures(xy, cfg):
    X, y = xy
    model, _, X_test, y_test = train_classifier(X, y, config=cfg)
    for fig in (plot_confusion_matrix(model, X_test, y_test),
                plot_roc_curve(model, X_test, y_test)):
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_model_save_and_load_give_same_predictions(xy, cfg, tmp_path):
    X, y = xy
    model, _, X_test, _ = train_classifier(X, y, config=cfg)
    path = tmp_path / "clf.joblib"
    save_model(model, path)
    loaded = load_model(path)
    assert np.allclose(predict_churn(model, X_test), predict_churn(loaded, X_test))


# ============================ clustering ============================
def test_find_best_k_uses_config_range(customers, cfg):
    res = find_best_k(customers, config=cfg)          # k_range [2, 4] inclusive
    assert list(res["k"]) == [2, 3, 4]
    assert {"inertia", "silhouette"} <= set(res.columns)
    assert res["silhouette"].between(-1, 1).all()


def test_assign_clusters_adds_valid_column(customers, cfg):
    kmeans, scaler = train_clustering(customers, config=cfg)   # k = 3 from config
    out = assign_clusters(customers, kmeans, scaler, config=cfg)
    assert "cluster" in out.columns
    assert len(out) == len(customers)
    assert set(out["cluster"].unique()) <= {0, 1, 2}


def test_cluster_names_come_from_config(customers, cfg):
    kmeans, scaler = train_clustering(customers, config=cfg)
    out = assign_clusters(customers, kmeans, scaler, config=cfg)
    assert "cluster_name" in out.columns
    assert out["cluster_name"].notna().all()
    # cluster 2 has no name in the test config, so it falls back to 'Cluster 2'
    assert set(out.loc[out["cluster"] == 2, "cluster_name"]) <= {"Cluster 2"}


def test_assign_clusters_does_not_modify_input(customers, cfg):
    kmeans, scaler = train_clustering(customers, config=cfg)
    assign_clusters(customers, kmeans, scaler, config=cfg)
    assert "cluster" not in customers.columns


def test_missing_feature_column_raises(customers, cfg):
    with pytest.raises(ValueError):
        train_clustering(customers.drop(columns=["tenure"]), config=cfg)


def test_profile_has_size_and_churn_rate_with_yes_no_target(customers, cfg):
    kmeans, scaler = train_clustering(customers, config=cfg)
    out = assign_clusters(customers, kmeans, scaler, config=cfg)
    prof = profile_clusters(out, config=cfg)
    assert {"size", "churn_rate"} <= set(prof.columns)
    assert prof["size"].sum() == len(customers)
    assert prof["churn_rate"].between(0, 1).all()


def test_clustering_plots_return_figures(customers, cfg):
    kmeans, scaler = train_clustering(customers, config=cfg)
    out = assign_clusters(customers, kmeans, scaler, config=cfg)
    figs = [plot_elbow_silhouette(find_best_k(customers, config=cfg)),
            plot_clusters(out)]
    for fig in figs:
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_clustering_save_and_load(customers, cfg, tmp_path):
    kmeans, scaler = train_clustering(customers, config=cfg)
    path = tmp_path / "clu.joblib"
    save_clustering(kmeans, scaler, path)
    k2, s2 = load_clustering(path)
    a = assign_clusters(customers, kmeans, scaler, config=cfg)["cluster"]
    b = assign_clusters(customers, k2, s2, config=cfg)["cluster"]
    assert (a == b).all()


# ============================ recommender ============================
def test_risk_levels(cfg):
    assert get_risk_level(0.1, cfg) == "low"
    assert get_risk_level(0.5, cfg) == "medium"
    assert get_risk_level(0.95, cfg) == "high"


def test_thresholds_are_read_from_config(cfg):
    stricter = {**cfg, "recommender": {**cfg["recommender"], "high_risk": 0.40}}
    assert get_risk_level(0.5, cfg) == "medium"
    assert get_risk_level(0.5, stricter) == "high"


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan")])
def test_invalid_probability_raises(bad, cfg):
    with pytest.raises(ValueError):
        get_risk_level(bad, cfg)


def test_offer_is_text_for_any_cluster(cfg):
    for c in [0, 1, 2, 3, None]:
        assert isinstance(recommend_offer(c, 0.9, config=cfg), str)


def test_high_risk_monthly_gets_contract_offer(cfg):
    offer = recommend_offer(2, 0.95, contract="Month-to-month", config=cfg)
    assert "annual contract" in offer


def test_high_risk_new_monthly_customer_gets_welcome_offer(cfg):
    offer = recommend_offer(3, 0.95, contract="Month-to-month",
                            monthly_charges=40, tenure=3, config=cfg)
    assert "new customer" in offer


def test_high_charges_get_plan_review(cfg):
    offer = recommend_offer(1, 0.95, contract="One year",
                            monthly_charges=95, tenure=40, config=cfg)
    assert "review the plan" in offer


def test_low_risk_gets_loyalty_offer(cfg):
    assert "loyalty" in recommend_offer(1, 0.05, config=cfg).lower()


def test_offers_do_not_depend_on_sensitive_attributes():
    params = inspect.signature(recommend_offer).parameters
    assert "gender" not in params
    assert "SeniorCitizen" not in params


def test_batch_adds_columns(cfg):
    df = pd.DataFrame({"churn_probability": [0.1, 0.95], "cluster": [0, 1]})
    out = add_recommendations(df, config=cfg)
    assert {"risk_level", "recommended_offer"} <= set(out.columns)
    assert list(out["risk_level"]) == ["low", "high"]


def test_batch_without_probability_column_raises(cfg):
    with pytest.raises(ValueError):
        add_recommendations(pd.DataFrame({"cluster": [0, 1]}), config=cfg)