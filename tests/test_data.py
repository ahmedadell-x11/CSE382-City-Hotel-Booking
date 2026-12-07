
"""Tests for shared configuration and data preparation."""

import pytest
import yaml

from src.utils.config import (
    _read_yaml,
    load_config,
    load_config_for_tasks,
)

from src.preprocessing.feature_schema import FEATURE_SCHEMA


@pytest.fixture
def independent_config(tmp_path):
    """Create temporary configuration with only regression settings."""

    config = _read_yaml("config.yaml")

    for task, settings in config["tasks"].items():

        settings["config"] = str(
            tmp_path / f"{task}.yaml"
        )

    regression = {
        key: list(value)
        for key, value in FEATURE_SCHEMA["regression"].items()
    }

    regression.update({
        "baseline_model": "ridge",

        "models": {
            "ridge": {"alpha": 1.0},
            "decision_tree": {"random_state": 42},
            "random_forest": {"random_state": 42},
        },

        "search_spaces": {
            "ridge": {"alpha": [0.1, 1.0]},
            "decision_tree": {"max_depth": [3, 5]},
            "random_forest": {"n_estimators": [50, 100]},
        },
    })

    regression_path = tmp_path / "regression.yaml"

    regression_path.write_text(
        yaml.safe_dump(regression),
        encoding="utf-8",
    )

    config_path = tmp_path / "config.yaml"

    config_path.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    return str(config_path)


def test_base_configuration_only(independent_config):

    config = load_config_for_tasks(
        [],
        independent_config,
    )

    assert config["project"]["random_state"] == 42

    assert config["task_settings"] == {}


def test_independent_task_loading(independent_config):

    config = load_config_for_tasks(
        ["regression"],
        independent_config,
    )

    assert set(config["task_settings"]) == {
        "regression"
    }

    assert config["task_settings"]["regression"][
        "baseline_model"
    ] == "ridge"


def test_full_configuration_remains_strict(independent_config):

    with pytest.raises(FileNotFoundError):

        load_config(independent_config)


def test_missing_requested_task(independent_config):

    with pytest.raises(FileNotFoundError):

        load_config_for_tasks(
            ["classification"],
            independent_config,
        )


def test_unknown_requested_task(independent_config):

    with pytest.raises(
        ValueError,
        match="Unknown requested tasks",
    ):

        load_config_for_tasks(
            ["invalid_task"],
            independent_config,
        )


def test_duplicate_requested_tasks(independent_config):

    with pytest.raises(
        ValueError,
        match="Duplicate requested tasks",
    ):

        load_config_for_tasks(
            ["regression", "regression"],
            independent_config,
        )
