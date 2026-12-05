"""Customer segmentation with K-Means: training, evaluation, and profiling."""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.classification import to_binary_target
from src.logger import get_logger
from src.settings import get_section

logger = get_logger(__name__)


def _settings(config=None) -> dict:
    return get_section("clustering", config)


def _features(features, config=None) -> list:
    return list(features) if features is not None else list(_settings(config)["features"])


def _random_state(config=None) -> int:
    return get_section("model", config)["random_state"]


def _check_features(df: pd.DataFrame, features: list) -> None:
    """Raise a clear error if required columns are missing."""
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for clustering: {missing}")


def find_best_k(df, features=None, k_range=None, config=None) -> pd.DataFrame:
    """Try several k values; return inertia and silhouette for each.

    k_range defaults to clustering.k_range in config.yaml ([min, max], inclusive).
    """
    features = _features(features, config)
    if k_range is None:
        lo, hi = _settings(config)["k_range"]
        k_range = range(lo, hi + 1)
    _check_features(df, features)
    X = StandardScaler().fit_transform(df[features])
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=_random_state(config), n_init=10).fit(X)
        sil = silhouette_score(X, km.labels_)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
        logger.info("k=%d inertia=%.1f silhouette=%.3f", k, km.inertia_, sil)
    return pd.DataFrame(rows)


def train_clustering(df, k=None, features=None, config=None):
    """Fit scaler + KMeans. Returns (kmeans, scaler)."""
    features = _features(features, config)
    k = _settings(config)["k"] if k is None else k
    try:
        _check_features(df, features)
        scaler = StandardScaler()
        X = scaler.fit_transform(df[features])
        kmeans = KMeans(n_clusters=k, random_state=_random_state(config), n_init=10)
        kmeans.fit(X)
        sil = silhouette_score(X, kmeans.labels_)
        logger.info("Clustering trained | k=%d silhouette=%.3f", k, sil)
        return kmeans, scaler
    except Exception:
        logger.exception("Clustering failed")
        raise


def assign_clusters(df, kmeans, scaler, features=None, config=None) -> pd.DataFrame:
    """Return a copy of df with a 'cluster' column.

    If clustering.names is set in config.yaml, a 'cluster_name' column is added too.
    """
    features = _features(features, config)
    _check_features(df, features)
    out = df.copy()
    out["cluster"] = kmeans.predict(scaler.transform(out[features]))
    names = _settings(config).get("names") or {}
    if names:
        out["cluster_name"] = out["cluster"].map(
            lambda c: names.get(int(c), f"Cluster {int(c)}")
        )
    return out


def profile_clusters(df_with_clusters, features=None, churn_col=None,
                     config=None) -> pd.DataFrame:
    """Mean of each feature per cluster, plus size and churn rate.

    The churn column can be Yes/No or 0/1 (default: dataset.target_column).
    """
    features = _features(features, config)
    if churn_col is None:
        churn_col = get_section("dataset", config)["target_column"]
    data = df_with_clusters.copy()
    grouped = data.groupby("cluster")
    profile = grouped[features].mean().round(2)
    profile["size"] = grouped.size()
    if churn_col in data.columns:
        data["_churn"] = to_binary_target(data[churn_col]).values
        profile["churn_rate"] = data.groupby("cluster")["_churn"].mean().round(3)
    return profile


def plot_elbow_silhouette(k_results: pd.DataFrame):
    """Two side-by-side plots to help choose k."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(k_results["k"], k_results["inertia"], marker="o")
    axes[0].set(title="Elbow method", xlabel="k", ylabel="Inertia")
    axes[1].plot(k_results["k"], k_results["silhouette"], marker="o")
    axes[1].set(title="Silhouette score", xlabel="k", ylabel="Silhouette")
    fig.tight_layout()
    return fig


def plot_clusters(df_with_clusters, x="tenure", y="MonthlyCharges"):
    """Scatter plot of customers colored by cluster."""
    fig, ax = plt.subplots()
    scatter = ax.scatter(df_with_clusters[x], df_with_clusters[y],
                         c=df_with_clusters["cluster"], cmap="tab10", alpha=0.6)
    ax.set(xlabel=x, ylabel=y, title="Customer segments")
    ax.legend(*scatter.legend_elements(), title="Cluster")
    return fig


def _default_path(config=None) -> Path:
    return Path(get_section("paths", config)["models_dir"]) / "clustering.joblib"


def save_clustering(kmeans, scaler, path=None, config=None):
    path = Path(path) if path else _default_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"kmeans": kmeans, "scaler": scaler}, path)
    logger.info("Clustering saved to %s", path)


def load_clustering(path=None, config=None):
    path = Path(path) if path else _default_path(config)
    bundle = joblib.load(path)
    return bundle["kmeans"], bundle["scaler"]