"""Verification of the approved clustering preprocessor."""

import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.base import clone

from src.clustering.explore_preprocessing import (
    load_experiment_sample,
    alternative_representation,
)

from src.clustering.preprocessing import (
    build_clustering_preprocessor,
)

from src.utils.config import load_config_for_tasks


@pytest.fixture(scope="module")
def experiment():

    config = load_config_for_tasks(["clustering"])

    sample, _ = load_experiment_sample(config)

    return config, sample


def test_final_preprocessing_matches_experiment(experiment):

    config, sample = experiment

    original_sample = sample.copy(deep=True)

    settings = config["task_settings"]["clustering"]

    original = build_clustering_preprocessor(
        config,
        adjusted=False
    )

    original.fit(sample)

    _, expected = alternative_representation(
        sample,
        original,
        settings["numeric_features"]
    )

    adjusted = build_clustering_preprocessor(config)

    actual = adjusted.fit_transform(sample)

    assert actual.shape == expected.shape
    assert actual.shape == (5000, 44)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-12,
        atol=1e-12
    )

    np.testing.assert_array_equal(
        adjusted.get_feature_names_out(),
        original.get_feature_names_out()
    )

    pd.testing.assert_frame_equal(
        sample,
        original_sample
    )


def test_adjusted_preprocessor_reload(experiment, tmp_path):

    config, sample = experiment

    transformer = clone(
        build_clustering_preprocessor(config)
    )

    expected = transformer.fit_transform(sample)

    path = tmp_path / "preprocessor.joblib"

    joblib.dump(transformer, path)

    loaded = joblib.load(path)

    actual = loaded.transform(sample)

    np.testing.assert_array_equal(
        expected,
        actual
    )

    np.testing.assert_array_equal(
        transformer.get_feature_names_out(),
        loaded.get_feature_names_out()
    )


def test_adjusted_preprocessor_rejects_negative_counts(
    experiment
):

    config, sample = experiment

    transformer = build_clustering_preprocessor(config)

    transformer.fit(sample)

    invalid = sample.iloc[:10].copy()

    invalid.loc[invalid.index[0], "Babies"] = -1

    with pytest.raises(
        ValueError,
        match="Invalid imputed counts"
    ):

        transformer.transform(invalid)
