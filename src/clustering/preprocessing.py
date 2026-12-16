"""Reusable clustering-specific preprocessing."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

from src.preprocessing.pipelines import build_preprocessor


LOG_FEATURES = ("PreviousBookingsNotCanceled", "PreviousCancellations")


def alternative_representation(sample, preprocessor, numeric_features):
    """Compress historical counts and retain the imputed baby count unscaled."""
    original = np.asarray(preprocessor.transform(sample), dtype=float)
    alternative = original.copy()
    names = list(preprocessor.get_feature_names_out())
    imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
    imputed = pd.DataFrame(
        imputer.transform(sample[numeric_features]),
        columns=numeric_features,
        index=sample.index,
    )
    for feature in (*LOG_FEATURES, "Babies"):
        values = imputed[feature].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid imputed counts: {feature}")
        col = names.index("numeric__" + feature)
        alternative[:, col] = np.log1p(values) if feature in LOG_FEATURES else values
    if not np.isfinite(alternative).all():
        raise ValueError("Nonfinite transformed features.")
    return original, alternative




class AdjustedClusteringPreprocessor(
    TransformerMixin, BaseEstimator
):
    """Apply the approved clustering representation."""

    def __init__(self, base_preprocessor, numeric_features):
        self.base_preprocessor = base_preprocessor
        self.numeric_features = numeric_features

    def fit(self, X, y=None):

        self.preprocessor_ = clone(
            self.base_preprocessor
        )

        self.preprocessor_.fit(X)

        self.n_features_in_ = (
            self.preprocessor_.n_features_in_
        )

        self.feature_names_in_ = (
            self.preprocessor_.feature_names_in_
        )

        return self

    def transform(self, X):

        check_is_fitted(self, "preprocessor_")

        _, adjusted = alternative_representation(
            X,
            self.preprocessor_,
            list(self.numeric_features)
        )

        return adjusted

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "preprocessor_")

        return self.preprocessor_.get_feature_names_out(
            input_features
        )


def build_clustering_preprocessor(
    config: dict,
    *,
    adjusted: bool = True
):
    """Construct original or adjusted clustering preprocessing."""

    base = build_preprocessor(
        "clustering",
        config,
        scale_numeric=True,
        dense_output=True
    )

    if not adjusted:
        return base

    settings = config["task_settings"]["clustering"]

    return AdjustedClusteringPreprocessor(
        base_preprocessor=base,
        numeric_features=tuple(
            settings["numeric_features"]
        )
    )
