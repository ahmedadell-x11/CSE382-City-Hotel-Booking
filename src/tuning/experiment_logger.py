
"""Deterministic storage of evaluation and hyperparameter search results."""

import csv
import json
import math
import re

import numpy as np

from src.utils.config import PROJECT_ROOT


RESULT_COLUMNS = [
    "experiment_id",
    "task",
    "model",
    "configuration",
    "representation",
    "preprocessing",
    "parameters",
    "evaluation_split",
    "metrics",
    "training_time",
    "split_hash",
    "seed",
    "sample_id",
]


SEARCH_FIELDS = {
    "task",
    "model",
    "representation",
    "method",
    "search_space",
    "optimization_metric",
    "best_params",
    "best_cv_score",
    "fit_seconds",
    "split_hash",
    "candidates",
}


CANDIDATE_FIELDS = {
    "params",
    "mean_score",
    "std_score",
    "fold_scores",
    "fit_seconds",
    "status",
    "reason",
}


MODEL_IDS = {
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


METRIC_KEYS = {
    "regression": {
        "mae",
        "mse",
        "rmse",
        "r2",
    },
    "classification": {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
    },
    "clustering": {
        "silhouette",
        "davies_bouldin",
        "n_clusters",
        "cluster_sizes",
    },
}


ALLOWED_TASKS = {
    "regression",
    "classification",
    "clustering",
    "dimensionality_reduction",
}


def _output_directory(task: str, config: dict):
    """Locate the configured output directory for a task."""

    if task not in ALLOWED_TASKS:
        raise ValueError(f"Unknown task: {task}.")

    return PROJECT_ROOT / config["paths"]["outputs"] / task


def _normalize_json(value):
    """Convert NumPy values and reject nonfinite JSON numbers."""

    if isinstance(value, np.generic):
        return _normalize_json(value.item())

    if isinstance(value, np.ndarray):
        return _normalize_json(value.tolist())

    if isinstance(value, dict):

        if not all(isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings.")

        return {
            key: _normalize_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _normalize_json(item)
            for item in value
        ]

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                "NaN and Infinity cannot be stored."
            )

    if value is None or isinstance(
        value, (str, int, float, bool)
    ):
        return value

    raise ValueError(
        f"Unsupported JSON value type: {type(value).__name__}."
    )


def _json_text(value) -> str:
    """Return deterministic JSON for a value."""

    return json.dumps(
        _normalize_json(value),
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )


def _validate_keys(
    record: dict,
    expected: set,
    name: str,
) -> None:
    """Check that a record has the exact required fields."""

    if not isinstance(record, dict):
        raise ValueError(f"{name} must be a dictionary.")

    missing = expected - set(record)
    unexpected = set(record) - expected

    if missing or unexpected:
        raise ValueError(
            f"Invalid {name} fields. "
            f"Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(unexpected)}."
        )


def _validate_parameters(params: dict) -> None:
    """Require unprefixed estimator parameter names."""

    if not isinstance(params, dict):
        raise ValueError("Parameters must be a dictionary.")

    for key in params:

        if not isinstance(key, str):
            raise ValueError(
                "Parameter names must be strings."
            )

        if key.startswith("model__"):
            raise ValueError(
                "Stored parameters must be unprefixed."
            )


def _validate_model(
    task: str,
    model: str,
    representation: str,
) -> None:
    """Validate model and representation identifiers."""

    if task == "dimensionality_reduction":

        allowed = MODEL_IDS["regression"] | MODEL_IDS[
            "classification"
        ]

    else:
        allowed = MODEL_IDS[task]

    if model not in allowed:
        raise ValueError(f"Unknown model: {model}.")

    if representation not in {"original", "pca", "lda"}:
        raise ValueError("Invalid feature representation.")

    if task == "clustering" and representation != "original":
        raise ValueError(
            "Clustering comparison uses original features."
        )


def _validate_metrics(
    task: str,
    metrics: dict,
) -> None:
    """Validate the exact metric dictionary keys."""

    if not isinstance(metrics, dict):
        raise ValueError("Metrics must be a dictionary.")

    if task == "dimensionality_reduction":

        allowed_schemas = [
            METRIC_KEYS["regression"],
            METRIC_KEYS["classification"],
        ]

        if set(metrics) not in allowed_schemas:
            raise ValueError(
                "Invalid dimensionality-reduction metrics."
            )

    elif set(metrics) != METRIC_KEYS[task]:
        raise ValueError(
            f"Invalid metric keys for {task}."
        )


def _validate_split_hash(value: str) -> None:
    """Require the canonical lowercase SHA-256 representation."""
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Invalid split checksum format: expected lowercase SHA-256.")


def _canonical_split_hash(config: dict) -> str:
    """Read the expected identity from the configured split manifest."""
    path = PROJECT_ROOT / config["split"]["directory"] / "split_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    value = manifest.get("split_hash")
    _validate_split_hash(value)
    return value


def _check_split_identity(record: dict, expected: str | None) -> None:
    _validate_split_hash(record["split_hash"])
    if expected is not None and record["split_hash"] != expected:
        raise ValueError("Split checksum does not match canonical manifest.")


def _validate_candidate_score(task: str, candidate: dict) -> None:
    """Check successful scores against the underlying evaluation evidence."""
    def finite(value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Successful candidate scores must be finite numbers.")
        return value

    def consistent(actual, expected):
        return math.isclose(finite(actual), expected, rel_tol=1e-9, abs_tol=1e-12)

    if task == "clustering":
        if not consistent(candidate["mean_score"], finite(candidate["metrics"]["silhouette"])):
            raise ValueError("Candidate mean score does not match silhouette.")
    else:
        folds = [finite(value) for value in candidate["fold_scores"]]
        if not consistent(candidate["mean_score"], float(np.mean(folds))):
            raise ValueError("Candidate mean score does not match fold scores.")
        if not consistent(candidate["std_score"], float(np.std(folds))):
            raise ValueError("Candidate standard deviation does not match fold scores.")


def _validate_best_candidate(record: dict) -> None:
    """Validate an optimal winner or a clustering search with no winner."""
    successful = [c for c in record["candidates"] if c["status"] == "ok"]
    if not successful:
        if record["task"] != "clustering":
            raise ValueError("Search requires at least one successful candidate.")
        if record["best_params"] != {} or record["best_cv_score"] is not None:
            raise ValueError(
                "Clustering search with no successful candidate requires "
                "empty best_params and null best_cv_score."
            )
        return

    def score(value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Successful candidate and best scores must be finite numbers.")
        return value

    scores = [score(c["mean_score"]) for c in successful]
    best_score = score(record["best_cv_score"])
    optimal = min(scores) if record["optimization_metric"] == "mae" else max(scores)

    def close(a, b):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)

    if not close(best_score, optimal) or not any(
        _json_text(c["params"]) == _json_text(record["best_params"])
        and close(c["mean_score"], best_score)
        and close(c["mean_score"], optimal)
        for c in successful
    ):
        raise ValueError("Best parameters and score must match an optimal successful candidate.")


def _validate_result_record(
    task: str,
    record: dict,
) -> None:
    """Validate one evaluation result record."""

    _validate_keys(
        record,
        set(RESULT_COLUMNS),
        "result record",
    )

    if record["task"] != task:
        raise ValueError("Result task does not match directory.")

    _validate_model(
        task,
        record["model"],
        record["representation"],
    )

    if record["configuration"] not in {"baseline", "tuned"}:
        raise ValueError("Invalid configuration.")

    allowed_preprocessing = {
        f"schema_v1:{scale}:{output}"
        for scale in ("scaled", "unscaled")
        for output in ("dense", "sparse")
    }

    if task == "clustering":
        allowed_preprocessing.add("schema_v1:adjusted:dense")

    if record["preprocessing"] not in allowed_preprocessing:
        raise ValueError("Invalid preprocessing identifier.")

    if task == "clustering":

        allowed_scopes = {
            "cluster_sample": "common_sample",
            "cluster_full": "full_data",
        }

    else:

        allowed_scopes = {
            "cv": "supervised",
            "validation": "supervised",
            "test": "supervised",
        }

    split = record["evaluation_split"]

    if split not in allowed_scopes:
        raise ValueError("Invalid evaluation split.")

    if record["sample_id"] != allowed_scopes[split]:
        raise ValueError("Invalid sample identifier.")

    if type(record["seed"]) is not int or record["seed"] != 42:
        raise ValueError("Expected random seed 42.")

    duration = record["training_time"]

    if (
        type(duration) not in (int, float)
        or duration < 0
    ):
        raise ValueError("Invalid training runtime.")

    _validate_split_hash(record["split_hash"])

    _validate_parameters(record["parameters"])

    _validate_metrics(task, record["metrics"])

    expected_id = ":".join([
        task,
        record["model"],
        record["configuration"],
        record["representation"],
        record["evaluation_split"],
        record["sample_id"],
    ])

    if record["experiment_id"] != expected_id:
        raise ValueError("Invalid experiment_id.")


def _validate_search_record(
    task: str,
    record: dict,
    config: dict,
) -> None:
    """Validate one complete hyperparameter search record."""

    _validate_keys(
        record,
        SEARCH_FIELDS,
        "search record",
    )

    if record["task"] != task:
        raise ValueError("Search task does not match directory.")

    _validate_model(
        task,
        record["model"],
        record["representation"],
    )

    if task == "clustering":

        if record["method"] != "systematic":
            raise ValueError(
                "Clustering search must be systematic."
            )

        allowed_metrics = {"silhouette"}

    else:

        if record["method"] not in {"grid", "random"}:
            raise ValueError("Invalid supervised search method.")

        if task == "regression":
            allowed_metrics = {"mae"}

        elif task == "classification":
            allowed_metrics = {"f1"}

        else:
            allowed_metrics = {"mae", "f1"}

    if record["optimization_metric"] not in allowed_metrics:
        raise ValueError("Invalid optimization metric.")

    _validate_parameters(record["search_space"])
    _validate_parameters(record["best_params"])

    _validate_split_hash(record["split_hash"])

    candidates = record["candidates"]

    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Search candidates cannot be empty.")

    for candidate in candidates:

        expected = set(CANDIDATE_FIELDS)

        if task == "clustering":
            expected.update({"metrics", "sample_id"})

        _validate_keys(
            candidate,
            expected,
            "search candidate",
        )

        _validate_parameters(candidate["params"])

        status = candidate["status"]

        if status not in {"ok", "failed"}:
            raise ValueError("Invalid candidate status.")

        if status == "failed":

            if (
                not isinstance(candidate["reason"], str)
                or not candidate["reason"].strip()
            ):
                raise ValueError(
                    "Failed candidates require a reason."
                )

            if (
                candidate["mean_score"] is not None
                or candidate["std_score"] is not None
            ):
                raise ValueError(
                    "Failed candidate scores must be null."
                )

        fold_scores = candidate["fold_scores"]

        if not isinstance(fold_scores, list):
            raise ValueError("Fold scores must be a list.")

        if task == "clustering":

            if fold_scores:
                raise ValueError(
                    "Clustering must not use supervised CV."
                )

            if candidate["sample_id"] != "common_sample":
                raise ValueError(
                    "Clustering search requires common_sample."
                )

            _validate_metrics(
                "clustering",
                candidate["metrics"],
            )

        else:

            expected_folds = config["evaluation"]["cv_folds"]

            if status == "ok" and len(fold_scores) != expected_folds:
                raise ValueError(
                    "Expected five supervised fold scores."
                )

            if status == "failed" and len(fold_scores) not in (
                0, expected_folds
            ):
                raise ValueError(
                    "Invalid failed candidate fold scores."
                )

        if status == "ok":
            _validate_candidate_score(task, candidate)

    _validate_best_candidate(record)


def write_results(
    task: str,
    records: list[dict],
    config: dict,
) -> None:
    """Overwrite the complete task evaluation CSV deterministically."""

    directory = _output_directory(task, config)

    if not isinstance(records, list):
        raise ValueError("Records must be a list.")

    normalized = _normalize_json(records)

    expected_hash = _canonical_split_hash(config) if normalized and task != "clustering" else None
    seen_ids = set()

    for record in normalized:

        _validate_result_record(task, record)
        _check_split_identity(record, expected_hash)

        experiment_id = record["experiment_id"]

        if experiment_id in seen_ids:
            raise ValueError("Duplicate experiment_id.")

        seen_ids.add(experiment_id)

    normalized.sort(
        key=lambda record: record["experiment_id"]
    )

    directory.mkdir(parents=True, exist_ok=True)

    path = directory / "results.csv"

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=RESULT_COLUMNS,
            lineterminator="\n",
        )

        writer.writeheader()

        for record in normalized:

            row = dict(record)

            row["parameters"] = _json_text(
                record["parameters"]
            )

            row["metrics"] = _json_text(
                record["metrics"]
            )

            writer.writerow(row)


def write_search_results(
    task: str,
    records: list[dict],
    config: dict,
) -> None:
    """Overwrite the complete task search JSON deterministically."""

    directory = _output_directory(task, config)

    if not isinstance(records, list):
        raise ValueError("Records must be a list.")

    normalized = _normalize_json(records)

    expected_hash = _canonical_split_hash(config) if normalized and task != "clustering" else None
    seen = set()

    for record in normalized:

        _validate_search_record(
            task,
            record,
            config,
        )

        _check_split_identity(record, expected_hash)

        identity = (
            record["model"],
            record["representation"],
        )

        if identity in seen:
            raise ValueError("Duplicate search record.")

        seen.add(identity)

    normalized.sort(
        key=lambda record: (
            record["model"],
            record["representation"],
        )
    )

    content = json.dumps(
        normalized,
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"

    directory.mkdir(parents=True, exist_ok=True)

    path = directory / "search_results.json"

    with path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        file.write(content)
