"""Development-result comparison and deterministic model selection."""

import csv
import hashlib
import json
import math

import pandas as pd

from sklearn.model_selection import ParameterGrid, ParameterSampler

from src.tuning.experiment_logger import (
    METRIC_KEYS,
    MODEL_IDS,
    RESULT_COLUMNS,
    _canonical_split_hash,
    _check_split_identity,
    _normalize_json,
    _validate_result_record,
    _validate_search_record,
)

from src.utils.config import PROJECT_ROOT


# ============================================================
# CONFIGURATION
# ============================================================

TASKS = (
    "regression",
    "classification",
    "clustering",
    "dimensionality_reduction",
)

REDUCTION_MODELS = {
    "ridge": "regression",
    "logistic_regression": "classification",
}

REDUCTION_REPRESENTATIONS = {
    "regression": ("original", "pca"),
    "classification": ("original", "pca", "lda"),
}


def _directory(task, config):
    """Return the configured output directory."""

    return PROJECT_ROOT / config["paths"]["outputs"] / task


# ============================================================
# METRIC VALIDATION
# ============================================================


def _number(
    value,
    name,
    minimum=None,
    maximum=None,
    nullable=False,
):
    """Validate a numerical metric."""

    if value is None and nullable:
        return

    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"Invalid numeric metric: {name}."
        )

    if minimum is not None and value < minimum:
        raise ValueError(
            f"Metric below minimum: {name}."
        )

    if maximum is not None and value > maximum:
        raise ValueError(
            f"Metric above maximum: {name}."
        )


def _validate_metric_values(record):
    """Validate metrics according to the underlying task."""

    task = record["task"]
    representation = record["representation"]

    if task == "dimensionality_reduction":

        task = REDUCTION_MODELS.get(record["model"])

        if (
            task is None
            or representation not in REDUCTION_REPRESENTATIONS[task]
        ):
            raise ValueError(
                "Invalid reduction model/representation combination."
            )

        if record["preprocessing"] != "schema_v1:scaled:dense":
            raise ValueError(
                "Reduction comparisons require scaled dense preprocessing."
            )

    elif representation != "original":

        raise ValueError(
            "Reduced records belong in dimensionality_reduction."
        )

    metrics = record["metrics"]

    if set(metrics) != METRIC_KEYS[task]:
        raise ValueError(
            "Metric schema does not match the underlying task."
        )

    # Regression metrics.
    if task == "regression":

        for name in ("mae", "mse", "rmse"):
            _number(
                metrics[name],
                name,
                minimum=0,
            )

        _number(
            metrics["r2"],
            "r2",
            maximum=1,
            nullable=True,
        )

    # Classification metrics.
    elif task == "classification":

        for name in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
        ):

            _number(
                metrics[name],
                name,
                minimum=0,
                maximum=1,
                nullable=name in {"roc_auc", "pr_auc"},
            )

        matrix = metrics["confusion_matrix"]

        if (
            not isinstance(matrix, list)
            or len(matrix) != 2
            or any(
                not isinstance(row, list)
                or len(row) != 2
                for row in matrix
            )
            or any(
                type(n) is not int or n < 0
                for row in matrix
                for n in row
            )
            or sum(map(sum, matrix)) == 0
        ):

            raise ValueError(
                "Invalid confusion matrix."
            )

    # Clustering metrics.
    else:

        _number(
            metrics["silhouette"],
            "silhouette",
            minimum=-1,
            maximum=1,
            nullable=True,
        )

        _number(
            metrics["davies_bouldin"],
            "davies_bouldin",
            minimum=0,
            nullable=True,
        )

        count = metrics["n_clusters"]
        sizes = metrics["cluster_sizes"]

        if (
            type(count) is not int
            or count < 1
            or not isinstance(sizes, dict)
            or len(sizes) != count
            or any(
                type(n) is not int or n <= 0
                for n in sizes.values()
            )
        ):

            raise ValueError(
                "Invalid cluster counts or sizes."
            )


# ============================================================
# RECORD PARSING
# ============================================================


def _parse_record(row):
    """Convert CSV strings into their original data types."""

    record = dict(row)

    record["parameters"] = json.loads(
        record["parameters"]
    )

    record["metrics"] = json.loads(
        record["metrics"]
    )

    record["training_time"] = float(
        record["training_time"]
    )

    record["seed"] = int(
        record["seed"]
    )

    return _normalize_json(record)


def _validate_development_pairs(records):
    """Require consistent CV and validation records."""

    pairs = {}

    for row in records:

        if row["task"] == "clustering":
            continue

        key = (
            row["task"],
            row["model"],
            row["configuration"],
            row["representation"],
        )

        pairs.setdefault(key, {})[
            row["evaluation_split"]
        ] = row

    for key, pair in pairs.items():

        if set(pair) != {"cv", "validation"}:

            raise ValueError(
                f"Missing CV/validation pair: {key}."
            )

        for field in (
            "parameters",
            "preprocessing",
            "split_hash",
            "seed",
            "sample_id",
        ):

            if pair["cv"][field] != pair["validation"][field]:

                raise ValueError(
                    f"Inconsistent CV/validation {field}: {key}."
                )

    # R2: Every reduced representation requires
    # its original dense baseline control.

    for key, pair in pairs.items():

        task, model, configuration, representation = key

        if (
            task != "dimensionality_reduction"
            or representation == "original"
        ):
            continue

        control_key = (
            task,
            model,
            "baseline",
            "original",
        )

        control = pairs.get(control_key)

        if control is None:

            raise ValueError(
                f"Missing original control for "
                f"{model}/{representation}."
            )

        # Baseline comparisons must vary only the representation.

        if configuration == "baseline":

            for field in (
                "parameters",
                "preprocessing",
                "split_hash",
                "seed",
            ):

                if (
                    pair["validation"][field]
                    != control["validation"][field]
                ):

                    raise ValueError(
                        f"Reduction baseline differs "
                        f"from its control: {field}."
                    )

    return pairs


# ============================================================
# RESULT COLLECTION
# ============================================================


def _read_task_results(task, config):
    """Read and validate one task's result records."""

    directory = _directory(task, config)
    path = directory / "results.csv"

    # Missing task files are permitted during development.

    if not path.exists():
        return []

    records = []
    seen_ids = set()

    expected_hash = None

    sample_hashes = {}
    sample_preprocessing = set()

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != RESULT_COLUMNS:

            raise ValueError(
                f"Unexpected results schema: {path}."
            )

        for line, row in enumerate(reader, 2):

            if (
                None in row
                or any(
                    value is None
                    for value in row.values()
                )
            ):

                raise ValueError(
                    f"Malformed CSV row: {path}:{line}."
                )

            # Final-test metrics must never influence development.

            if (
                task != "clustering"
                and row["evaluation_split"] == "test"
            ):
                continue

            try:

                record = _parse_record(row)

                _validate_result_record(
                    task,
                    record,
                )

                _validate_metric_values(record)

                if task != "clustering":

                    if expected_hash is None:

                        expected_hash = _canonical_split_hash(
                            config
                        )

                    _check_split_identity(
                        record,
                        expected_hash,
                    )

                else:

                    sample_id = record["sample_id"]

                    previous = sample_hashes.setdefault(
                        sample_id,
                        record["split_hash"],
                    )

                    if previous != record["split_hash"]:

                        raise ValueError(
                            "Inconsistent clustering sample hash."
                        )

                    if sample_id == "common_sample":

                        sample_preprocessing.add(
                            record["preprocessing"]
                        )

                experiment_id = record["experiment_id"]

                if experiment_id in seen_ids:

                    raise ValueError(
                        "Duplicate experiment_id."
                    )

                seen_ids.add(experiment_id)

                records.append(record)

            except (
                ValueError,
                TypeError,
                KeyError,
            ) as exc:

                raise ValueError(
                    f"{path}:{line}: {exc}"
                ) from exc

    # Verify the clustering sample against its saved checksum.

    if "common_sample" in sample_hashes:

        sample_path = directory / "sample_indices.csv"

        if not sample_path.is_file():

            raise ValueError(
                "Missing canonical clustering sample_indices.csv."
            )

        actual = hashlib.sha256(
            sample_path.read_bytes()
        ).hexdigest()

        if sample_hashes["common_sample"] != actual:

            raise ValueError(
                "Clustering sample checksum mismatch."
            )

        if len(sample_preprocessing) != 1:

            raise ValueError(
                "Inconsistent common-sample preprocessing."
            )

    _validate_development_pairs(records)

    return records


def compare_results(config: dict) -> pd.DataFrame:
    """Combine available validated development results."""

    records = [
        row
        for task in TASKS
        for row in _read_task_results(
            task,
            config,
        )
    ]

    return pd.DataFrame(
        sorted(
            records,
            key=lambda row: row["experiment_id"],
        ),
        columns=RESULT_COLUMNS,
    )


# ============================================================
# R1: TUNING EVIDENCE VERIFICATION
# ============================================================


def _verify_search_evidence(
    task,
    owner,
    model,
    representation,
    pair,
    config,
    *,
    require_grid=True,
):
    """Verify tuning evidence for a supervised candidate."""

    path = (
        _directory(owner, config)
        / "search_results.json"
    )

    if not path.is_file():

        raise ValueError(
            f"Missing tuning evidence for "
            f"{model}/{representation}: {path}."
        )

    records = _normalize_json(
        json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    )

    if (
        not isinstance(records, list)
        or any(
            not isinstance(record, dict)
            for record in records
        )
    ):

        raise ValueError(
            "Search evidence must be a list of records."
        )

    matching = [
        record
        for record in records
        if record.get("model") == model
        and record.get("representation") == representation
    ]

    if not matching:

        raise ValueError(
            f"Missing tuning evidence for "
            f"{model}/{representation}: {path}."
        )

    if len(matching) != 1:

        raise ValueError(
            f"Expected exactly one search record for "
            f"{model}/{representation}."
        )

    evidence = matching[0]

    # Reuse the shared search-record validation.
    # This verifies candidate statistics and the optimal winner.

    _validate_search_record(
        owner,
        evidence,
        config,
    )

    expected_hash = _canonical_split_hash(config)

    _check_split_identity(
        evidence,
        expected_hash,
    )

    criterion = (
        "mae"
        if task == "regression"
        else "f1"
    )

    if evidence["optimization_metric"] != criterion:

        raise ValueError(
            "Incorrect tuning optimization metric."
        )

    # Reference-model comparisons require the complete grid.

    if require_grid and evidence["method"] != "grid":

        raise ValueError(
            "Reference models require Grid Search."
        )

    if evidence["method"] not in {"grid", "random"}:

        raise ValueError(
            "Unsupported supervised search method."
        )

    approved_space = (
        config.get("task_settings", {})
        .get(task, {})
        .get("search_spaces", {})
        .get(model)
    )

    if not approved_space:

        raise ValueError(
            f"Missing approved search space for {model}."
        )

    if evidence["search_space"] != approved_space:

        raise ValueError(
            "Tuning search space differs from approved configuration."
        )

    # Every recorded candidate must be configured and unique.

    remaining_candidates = list(
        ParameterGrid(approved_space)
    )

    for candidate in evidence["candidates"]:

        parameters = candidate["params"]

        if parameters not in remaining_candidates:

            raise ValueError(
                "Unexpected or duplicate tuning candidate."
            )

        remaining_candidates.remove(
            parameters
        )

        # Failed candidates may be retained with a valid reason.
        # Successful candidates must contain valid metric values.

        if candidate["status"] == "ok":

            for score in candidate["fold_scores"]:

                _number(
                    score,
                    criterion,
                    minimum=0,
                    maximum=(
                        1
                        if task == "classification"
                        else None
                    ),
                )

    if evidence["method"] == "grid" and remaining_candidates:

        raise ValueError(
            "Incomplete tuning candidate grid."
        )

    if evidence["method"] == "random":

        if config["project"]["random_state"] != 42:
            raise ValueError("Random search requires seed 42.")

        expected = min(
            config["evaluation"]["search_iterations"],
            len(list(ParameterGrid(approved_space))),
        )

        if len(evidence["candidates"]) != expected:

            raise ValueError(
                "Random search candidate count differs from policy."
            )

        sampled = list(
            ParameterSampler(
                approved_space,
                n_iter=expected,
                random_state=config["project"]["random_state"],
            )
        )

        if [
            candidate["params"] for candidate in evidence["candidates"]
        ] != sampled:
            raise ValueError(
                "Random search candidates differ from the saved seed."
            )

    # Verify that evaluation uses the search winner.

    evaluated_params = pair["validation"]["parameters"]

    for name, value in evidence["best_params"].items():

        if (
            name not in evaluated_params
            or evaluated_params[name] != value
        ):

            raise ValueError(
                f"Tuned evaluation parameter mismatch: {name}."
            )

    # The recorded CV metric must match the search winner.

    evaluated_score = pair["cv"]["metrics"][criterion]

    if not math.isclose(
        evaluated_score,
        evidence["best_cv_score"],
        rel_tol=1e-8,
        abs_tol=1e-10,
    ):

        raise ValueError(
            "Tuned CV score does not match search evidence."
        )

    return evidence


def _verify_ordinary_tuning_evidence(
    task,
    pairs,
    config,
):
    """Verify every tuned original-feature candidate before selection."""

    reference = (
        "ridge"
        if task == "regression"
        else "logistic_regression"
    )

    for model in MODEL_IDS[task]:

        baseline_key = (
            task,
            model,
            "baseline",
            "original",
        )

        tuned_key = (
            task,
            model,
            "tuned",
            "original",
        )

        evidence = _verify_search_evidence(
            task,
            task,
            model,
            "original",
            pairs[tuned_key],
            config,
            require_grid=model == reference,
        )

        _verify_fixed_parameters(
            pairs[baseline_key],
            pairs[tuned_key],
            evidence["search_space"],
        )


def _verify_fixed_parameters(
    baseline_pair,
    tuned_pair,
    search_space,
):
    """Ensure parameters outside the search space remain unchanged."""

    baseline_params = baseline_pair[
        "validation"
    ]["parameters"]

    tuned_params = tuned_pair[
        "validation"
    ]["parameters"]

    searched_parameters = set(
        search_space
    )

    baseline_fixed = {
        name: value
        for name, value in baseline_params.items()
        if name not in searched_parameters
    }

    tuned_fixed = {
        name: value
        for name, value in tuned_params.items()
        if name not in searched_parameters
    }

    if baseline_fixed != tuned_fixed:

        raise ValueError(
            "Non-search parameters changed during tuning."
        )


def _verify_reduced_eligibility(
    task,
    reference,
    pairs,
    config,
):
    """Verify comparable original/reduced tuning evidence."""

    verified_representations = set()

    for representation in REDUCTION_REPRESENTATIONS[task]:

        if representation == "original":
            continue

        tuned_key = (
            "dimensionality_reduction",
            reference,
            "tuned",
            representation,
        )

        # Untuned reduced representations remain experimental.

        if tuned_key not in pairs:
            continue

        original_key = (
            task,
            reference,
            "tuned",
            "original",
        )

        original_baseline_key = (
            task,
            reference,
            "baseline",
            "original",
        )

        reduced_baseline_key = (
            "dimensionality_reduction",
            reference,
            "baseline",
            representation,
        )

        # Verify the original reference-model search.

        original_search = _verify_search_evidence(
            task,
            task,
            reference,
            "original",
            pairs[original_key],
            config,
        )

        # Verify the reduced reference-model search.

        reduced_search = _verify_search_evidence(
            task,
            "dimensionality_reduction",
            reference,
            representation,
            pairs[tuned_key],
            config,
        )

        # The searches must follow the same policy.

        for field in (
            "method",
            "search_space",
            "optimization_metric",
            "split_hash",
        ):

            if original_search[field] != reduced_search[field]:

                raise ValueError(
                    f"Non-comparable tuning evidence: {field}."
                )

        # Non-search parameters must remain unchanged
        # in both original and reduced configurations.

        _verify_fixed_parameters(
            pairs[original_baseline_key],
            pairs[original_key],
            original_search["search_space"],
        )

        _verify_fixed_parameters(
            pairs[reduced_baseline_key],
            pairs[tuned_key],
            reduced_search["search_space"],
        )

        verified_representations.add(
            representation
        )

    return verified_representations


# ============================================================
# MODEL SELECTION
# ============================================================


def freeze_selection(task: str, config: dict) -> dict:
    """Freeze a supervised model choice using validation only."""

    if task not in (
        "regression",
        "classification",
    ):

        raise ValueError(
            "Selection freezing supports supervised tasks only."
        )

    if not config["evaluation"]["final_test_locked"]:

        raise PermissionError(
            "Selection requires the final test lock."
        )

    destination = (
        _directory(task, config)
        / "selection.json"
    )

    if destination.exists():

        raise PermissionError(
            "Model selection is already frozen."
        )

    reference = (
        "ridge"
        if task == "regression"
        else "logistic_regression"
    )

    ordinary = _read_task_results(
        task,
        config,
    )

    reduction = [
        row
        for row in _read_task_results(
            "dimensionality_reduction",
            config,
        )
        if row["model"] == reference
    ]

    pairs = _validate_development_pairs(
        ordinary + reduction
    )

    # All ordinary models require baseline and tuned records.

    required = {
        (
            task,
            model,
            configuration,
            "original",
        )
        for model in MODEL_IDS[task]
        for configuration in (
            "baseline",
            "tuned",
        )
    }

    # Require all controlled reduction comparisons.

    required.update(
        (
            "dimensionality_reduction",
            reference,
            "baseline",
            representation,
        )
        for representation in REDUCTION_REPRESENTATIONS[task]
    )

    missing = required - set(pairs)

    if missing:

        raise ValueError(
            f"Missing required development configurations: "
            f"{sorted(missing)}."
        )

    # Tuned ordinary candidates also require verified search evidence.

    _verify_ordinary_tuning_evidence(
        task,
        pairs,
        config,
    )

    # R1: A tuned CSV record alone is not enough.
    # Validate actual comparable tuning evidence first.

    verified_representations = _verify_reduced_eligibility(
        task,
        reference,
        pairs,
        config,
    )

    eligible = []

    for key, pair in pairs.items():

        owner, model, configuration, representation = key

        if owner == "dimensionality_reduction":

            # Dense original results are experimental controls.

            if representation == "original":
                continue


            if (
                    configuration != "tuned"
                    or representation not in verified_representations
                ):
                    continue

        eligible.append(pair)

    criterion = (
        "mae"
        if task == "regression"
        else "f1"
    )

    direction = (
        1
        if task == "regression"
        else -1
    )

    def rank(pair):
        """Rank using validation, CV and deterministic tie-breaks."""

        row = pair["validation"]

        return (
            direction * row["metrics"][criterion],
            direction * pair["cv"]["metrics"][criterion],
            row["configuration"] != "baseline",
            row["model"],
            row["representation"],
            row["configuration"],
        )

    winner = min(
        eligible,
        key=rank,
    )["validation"]

    selection = {
        "task": task,
        "criterion": criterion,
        "selected": {
            "model": winner["model"],
            "configuration": winner["configuration"],
            "representation": winner["representation"],
            "params": winner["parameters"],
        },
        "test_evaluated": False,
    }

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclusive creation prevents overwriting a frozen selection.

    try:

        with destination.open(
            "x",
            encoding="utf-8",
        ) as file:

            json.dump(
                selection,
                file,
                indent=2,
                allow_nan=False,
            )

            file.write("\n")

    except FileExistsError as exc:

        raise PermissionError(
            "Model selection is already frozen."
        ) from exc

    return selection
