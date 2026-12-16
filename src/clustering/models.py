"""Clustering model construction."""

from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture


def get_model(algorithm: str, config: dict) -> BaseEstimator:
    """Create an unfitted clustering model using the configuration."""

    settings = config["task_settings"]["clustering"]

    if algorithm == "kmeans":
        return KMeans(**settings["models"]["kmeans"])

    if algorithm == "gmm":
        return GaussianMixture(**settings["models"]["gmm"])

    if algorithm == "agglomerative":
        return AgglomerativeClustering(
            **settings["models"]["agglomerative"]
        )

    raise ValueError(f"Unsupported clustering algorithm: {algorithm}")