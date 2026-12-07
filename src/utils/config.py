
"""Shared configuration loading and validation."""

from pathlib import Path
import math

import yaml


# Repository root, independent of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Required configuration keys and their expected Python types.
CONFIG_SCHEMA = {
    "project": {
        "name": str,
        "random_state": int,
        "schema_version": int,
    },
    "data": {
        "path": str,
        "expected_rows": int,
        "expected_columns": int,
        "dataset": str,
    },
    "split": {
        "strategy": str,
        "train": float,
        "validation": float,
        "test": float,
        "directory": str,
        "stratify": str,
        "duplicate_policy": str,
    },
    "preprocessing": {
        "numeric_imputation": str,
        "categorical_imputation": str,
        "missing_token": str,
        "categorical_encoding": str,
        "unknown_categories": str,
        "numeric_scaling": str,
        "rare_category_min_frequency": int,
    },
    "tasks": {
        "regression": {
            "target": str,
            "config": str,
        },
        "classification": {
            "target": str,
            "config": str,
        },
        "clustering": {
            "target": type(None),
            "config": str,
        },
        "dimensionality_reduction": {
            "config": str,
        },
    },
    "evaluation": {
        "cv_folds": int,
        "regression_selection_metric": str,
        "classification_selection_metric": str,
        "clustering_selection_metric": str,
        "final_test_locked": bool,
        "n_jobs": int,
        "search_iterations": int,
    },
    "paths": {
        "artifacts": str,
        "outputs": str,
        "reports": str,
    },
}


ALLOWED_MODELS = {
    "regression": {
        "ridge",
        "decision_tree",
        "random_forest",
    },
    "classification": {
        "logistic_regression",
        "decision_tree",
        "random_forest",
    },
    "clustering": {
        "kmeans",
        "gmm",
        "agglomerative",
    },
}


COMMON_TASK_SCHEMA = {
    "numeric_features": list,
    "categorical_features": list,
    "baseline_model": str,
    "models": dict,
    "search_spaces": dict,
}


TASK_SCHEMAS = {
    "regression": COMMON_TASK_SCHEMA,
    "classification": {
        **COMMON_TASK_SCHEMA,
        "decision_threshold": float,
    },
    "clustering": {
        **COMMON_TASK_SCHEMA,
        "comparison_sample_size": int,
        "silhouette_sample_size": int,
        "dendrogram_sample_size": int,
        "min_cluster_fraction": float,
    },
    "dimensionality_reduction": {
        "pca_variance_target": float,
        "lda_components": int,
        "regression_model": str,
        "classification_model": str,
        "representations": list,
    },
}


def _read_yaml(path: str) -> dict:
    """Read a YAML file relative to the repository root."""

    file_path = PROJECT_ROOT / path

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"Configuration must contain a mapping: {file_path}"
        )

    return config


def _validate_mapping(
    data: dict,
    schema: dict,
    location: str,
) -> None:
    """Reject missing keys, unknown keys and incorrect types."""

    if not isinstance(data, dict):
        raise ValueError(f"{location} must be a mapping.")

    missing = set(schema) - set(data)
    unknown = set(data) - set(schema)

    if missing:
        raise ValueError(
            f"Missing keys in {location}: {sorted(missing)}"
        )

    if unknown:
        raise ValueError(
            f"Unknown keys in {location}: {sorted(unknown)}"
        )

    for key, expected in schema.items():
        value = data[key]
        key_path = f"{location}.{key}"

        if isinstance(expected, dict):
            _validate_mapping(value, expected, key_path)

        elif type(value) is not expected:
            raise ValueError(
                f"{key_path} must be {expected.__name__}."
            )


def _validate_base_config(config: dict) -> None:
    """Validate the main project configuration."""

    _validate_mapping(config, CONFIG_SCHEMA, "config")

    ratios = [
        config["split"]["train"],
        config["split"]["validation"],
        config["split"]["test"],
    ]

    if any(ratio <= 0 or ratio >= 1 for ratio in ratios):
        raise ValueError("Split ratios must be between 0 and 1.")

    if not math.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must add up to 1.0.")

    if config["project"]["random_state"] != 42:
        raise ValueError("The project random seed must be 42.")

    if config["evaluation"]["cv_folds"] != 5:
        raise ValueError("The project requires five CV folds.")

    if config["evaluation"]["final_test_locked"] is not True:
        raise ValueError(
            "The final test set must be locked in config.yaml."
        )

    if config["data"]["dataset"] != "H2":
        raise ValueError("Only the H2 dataset is permitted.")

    expected_targets = {
        "regression": "ADR",
        "classification": "IsCanceled",
        "clustering": None,
    }

    for task, target in expected_targets.items():
        if config["tasks"][task]["target"] != target:
            raise ValueError(f"Incorrect target for {task}.")


def _validate_task_config(
    task: str,
    settings: dict,
) -> None:
    """Validate task-specific configuration settings."""

    _validate_mapping(
        settings,
        TASK_SCHEMAS[task],
        task,
    )

    if task == "dimensionality_reduction":
        if settings["regression_model"] not in ALLOWED_MODELS["regression"]:
            raise ValueError("Invalid PCA regression model.")

        if settings["classification_model"] not in ALLOWED_MODELS["classification"]:
            raise ValueError("Invalid PCA/LDA classification model.")

        if settings["representations"] != ["original", "pca", "lda"]:
            raise ValueError("Invalid feature representations.")

        if not 0 < settings["pca_variance_target"] <= 1:
            raise ValueError("Invalid PCA variance target.")

        if settings["lda_components"] != 1:
            raise ValueError("Binary classification requires one LDA component.")

        return

    allowed = ALLOWED_MODELS[task]

    if settings["baseline_model"] not in allowed:
        raise ValueError(f"Invalid baseline model for {task}.")

    for section in ("models", "search_spaces"):
        if set(settings[section]) != allowed:
            raise ValueError(
                f"Incorrect model IDs in {task}.{section}."
            )

        for model_name, parameters in settings[section].items():
            if not isinstance(parameters, dict):
                raise ValueError(
                    f"Invalid parameters for {model_name}."
                )

            for parameter, value in parameters.items():
                if not isinstance(parameter, str):
                    raise ValueError("Parameter names must be strings.")

                scalar_types = (str, int, float, bool, type(None))

                if section == "models":
                    if not isinstance(value, scalar_types):
                        raise ValueError(
                            f"Invalid value for {model_name}.{parameter}."
                        )

                else:
                    if not isinstance(value, list) or not value:
                        raise ValueError(
                            f"Search space {model_name}.{parameter} "
                            "must be a nonempty list."
                        )

                    if not all(
                        isinstance(item, scalar_types)
                        for item in value
                    ):
                        raise ValueError("Invalid search-space value.")

    for key in ("numeric_features", "categorical_features"):
        if not all(
            isinstance(column, str)
            for column in settings[key]
        ):
            raise ValueError(f"{task}.{key} must contain strings.")

    features = (
        settings["numeric_features"]
        + settings["categorical_features"]
    )

    if len(features) != len(set(features)):
        raise ValueError(f"Duplicate feature names in {task}.")

    forbidden = {
        "ADR",
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
        "row_id",
    }

    if forbidden.intersection(features):
        raise ValueError(f"Forbidden input features in {task}.")

    if task == "classification":
        if not 0 < settings["decision_threshold"] < 1:
            raise ValueError("Invalid classification threshold.")

    if task == "clustering":
        for key in (
            "comparison_sample_size",
            "silhouette_sample_size",
            "dendrogram_sample_size",
        ):
            if settings[key] <= 0:
                raise ValueError(f"{key} must be positive.")

        if not 0 < settings["min_cluster_fraction"] < 1:
            raise ValueError("Invalid minimum cluster fraction.")



def _load_selected_tasks(
    config: dict,
    tasks: list[str],
) -> dict:
    """Load and validate only the requested task configurations."""

    if not isinstance(tasks, list):
        raise ValueError("Tasks must be supplied as a list.")

    if not all(isinstance(task, str) for task in tasks):
        raise ValueError("Task names must be strings.")

    if len(tasks) != len(set(tasks)):
        raise ValueError("Duplicate requested tasks.")

    unknown = set(tasks) - set(config["tasks"])

    if unknown:
        raise ValueError(
            f"Unknown requested tasks: {sorted(unknown)}"
        )

    config["task_settings"] = {}

    for task in tasks:

        task_info = config["tasks"][task]

        settings = _read_yaml(task_info["config"])

        _validate_task_config(task, settings)

        config["task_settings"][task] = settings

    return config


def load_config_for_tasks(
    tasks: list[str],
    path: str = "config.yaml",
) -> dict:
    """Load shared settings and explicitly requested task settings."""

    config = _read_yaml(path)

    _validate_base_config(config)

    return _load_selected_tasks(config, tasks)


def load_config(path: str = "config.yaml") -> dict:
    """Load and strictly validate the complete project configuration."""

    config = _read_yaml(path)

    _validate_base_config(config)

    return _load_selected_tasks(
        config,
        list(config["tasks"]),
    )

