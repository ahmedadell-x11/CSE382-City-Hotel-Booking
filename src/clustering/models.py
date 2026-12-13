"""Clustering model construction."""

from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans


def get_model(algorithm: str, config: dict) -> BaseEstimator:
    """Create an unfitted clustering model using the configuration."""

    settings = config["task_settings"]["clustering"]

    if algorithm == "kmeans":
        return KMeans(**settings["models"]["kmeans"])

    raise ValueError(f"Unsupported clustering algorithm: {algorithm}")
    