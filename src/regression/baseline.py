"""Execute and persist regression baseline experiments."""

import argparse
import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.utils.config import load_config_for_tasks
from src.data.splits import load_splits
from src.preprocessing.pipelines import build_model_pipeline
from src.tuning.experiment_logger import (
    RESULT_COLUMNS,
    write_results,
)

from src.regression.models import get_model
from src.regression.train import train_model
from src.regression.evaluate import evaluate_cv, evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASELINE_MODELS = (
    "ridge",
    "decision_tree",
    "random_forest",
)

BASELINE_SCOPES = (
    "cv",
    "validation",
)


# ============================================================
# Experimental protection
# ============================================================


def _check_selection_freeze(output_directory: Path) -> None:
    """Prevent baseline execution after regression selection is frozen."""

    selection_path = output_directory / "selection.json"

    if selection_path.exists():
        raise PermissionError(
            "Regression selection is frozen. Baseline execution "
            "would modify protected experimental evidence."
        )


def _check_existing_results(
    output_directory: Path,
    expected_ids: set[str],
) -> None:
    """Prevent a historical baseline rerun from deleting experiments."""

    path = output_directory / "results.csv"

    if not path.exists():
        return

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if (
            reader.fieldnames is None
            or "experiment_id" not in reader.fieldnames
        ):
            raise ValueError(
                "Existing regression results have an invalid schema."
            )

        existing_ids = {
            row["experiment_id"]
            for row in reader
        }

    unexpected_ids = existing_ids - expected_ids

    if unexpected_ids:
        raise ValueError(
            "Baseline execution would overwrite other experiments: "
            f"{sorted(unexpected_ids)}."
        )


def _require_final_test_lock(config: dict) -> None:
    """Require development experiments to keep the final test locked."""

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError(
            "Baseline execution requires the final test set "
            "to remain locked."
        )


def _output_directory(config: dict) -> Path:
    """Return the configured regression output directory."""

    return (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "regression"
    )


# ============================================================
# Record identification and loading
# ============================================================


def _baseline_experiment_id(
    model_name: str,
    split: str,
) -> str:
    """Construct the canonical original-feature baseline identifier."""

    return (
        f"regression:{model_name}:baseline:"
        f"original:{split}:supervised"
    )


def _expected_experiment_ids(
    model_name: str,
) -> set[str]:
    """Return the official baseline evaluation IDs for one model."""

    return {
        _baseline_experiment_id(model_name, split)
        for split in BASELINE_SCOPES
    }


def _training_diagnostics_path(
    output_directory: Path,
    model_name: str,
) -> Path:
    """Locate the model-specific training diagnostics file."""

    if model_name not in BASELINE_MODELS:
        raise ValueError(
            f"Unsupported baseline model: {model_name}."
        )

    if model_name == "ridge":
        filename = "training_diagnostics.json"
    else:
        filename = f"training_diagnostics_{model_name}.json"

    return output_directory / filename


def _load_existing_records(
    output_directory: Path,
) -> list[dict]:
    """Load existing official records with their original data types."""

    path = output_directory / "results.csv"

    if not path.exists():
        return []

    records = []
    seen_ids = set()

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file, strict=True)

        if reader.fieldnames != RESULT_COLUMNS:
            raise ValueError(
                "Existing regression results have "
                "an invalid schema."
            )

        for row_number, row in enumerate(
            reader,
            start=2,
        ):

            if (
                None in row
                or any(value is None for value in row.values())
            ):
                raise ValueError(
                    f"Invalid CSV structure at row {row_number}."
                )

            try:
                record = dict(row)

                record["parameters"] = json.loads(
                    row["parameters"]
                )

                record["metrics"] = json.loads(
                    row["metrics"]
                )

                record["training_time"] = float(
                    row["training_time"]
                )

                record["seed"] = int(row["seed"])

            except (ValueError, TypeError) as error:

                raise ValueError(
                    f"Invalid regression record "
                    f"at CSV row {row_number}."
                ) from error

            experiment_id = record["experiment_id"]

            if experiment_id in seen_ids:
                raise ValueError(
                    f"Duplicate experiment_id: {experiment_id}."
                )

            seen_ids.add(experiment_id)
            records.append(record)

    return records


# ============================================================
# Record compatibility validation
# ============================================================


def _validate_regression_metrics(
    metrics: dict,
) -> None:
    """Require finite and logically valid regression metrics."""

    expected_keys = {
        "mae",
        "mse",
        "rmse",
        "r2",
    }

    if (
        not isinstance(metrics, dict)
        or set(metrics) != expected_keys
    ):
        raise ValueError(
            "Invalid regression metric fields."
        )

    for name, value in metrics.items():

        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"Invalid regression metric: {name}."
            )

    for name in ("mae", "mse", "rmse"):

        if metrics[name] < 0:
            raise ValueError(
                f"Regression metric {name} cannot be negative."
            )

    if metrics["r2"] > 1:
        raise ValueError(
            "Regression R2 cannot exceed 1."
        )


def _validate_baseline_record(
    record: dict,
    model_name: str,
    split: str,
    config: dict,
    split_hash: str,
) -> None:
    """Verify baseline identity, parameters and numerical evidence."""

    if (
        not isinstance(record, dict)
        or set(record) != set(RESULT_COLUMNS)
    ):
        raise ValueError(
            "Invalid baseline record fields."
        )

    if model_name not in BASELINE_MODELS:
        raise ValueError(
            f"Unsupported baseline model: {model_name}."
        )

    if split not in ("train", *BASELINE_SCOPES):
        raise ValueError(
            f"Invalid baseline evaluation scope: {split}."
        )

    scale = (
        "scaled"
        if model_name == "ridge"
        else "unscaled"
    )

    schema_version = config["project"]["schema_version"]

    expected_fields = {
        "experiment_id": _baseline_experiment_id(
            model_name,
            split,
        ),
        "task": "regression",
        "model": model_name,
        "configuration": "baseline",
        "representation": "original",
        "preprocessing": (
            f"schema_v{schema_version}:{scale}:sparse"
        ),
        "evaluation_split": split,
        "sample_id": "supervised",
        "split_hash": split_hash,
        "seed": config["project"]["random_state"],
    }

    for field, expected in expected_fields.items():

        if record[field] != expected:
            raise ValueError(
                f"Incompatible {model_name} baseline "
                f"{split} field: {field}."
            )

    if type(record["seed"]) is not int:
        raise ValueError(
            "Baseline seed must be an integer."
        )

    expected_parameters = get_model(
        model_name,
        config,
    ).get_params(deep=False)

    if record["parameters"] != expected_parameters:
        raise ValueError(
            f"Incompatible baseline parameters "
            f"for {model_name}."
        )

    duration = record["training_time"]

    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise ValueError(
            "Invalid baseline training runtime."
        )

    _validate_regression_metrics(
        record["metrics"]
    )

    # RMSE and MSE must agree on individual partitions.
    # CV averages each metric separately across folds.
    if split != "cv":

        if not math.isclose(
            record["metrics"]["rmse"],
            math.sqrt(record["metrics"]["mse"]),
            rel_tol=1e-9,
            abs_tol=1e-8,
        ):
            raise ValueError(
                "Inconsistent baseline RMSE and MSE."
            )


def _validate_existing_records(
    records: list[dict],
    config: dict,
    split_hash: str,
) -> None:
    """Validate existing records without rewriting official outputs."""

    _require_final_test_lock(config)

    for record in records:

        if record["evaluation_split"] == "test":
            raise PermissionError(
                "Existing final-test evidence is protected."
            )

        if record["split_hash"] != split_hash:
            raise ValueError(
                "Existing record checksum does not match "
                "the canonical split manifest."
            )

        if (
            record["configuration"] == "baseline"
            and record["representation"] == "original"
        ):
            _validate_baseline_record(
                record,
                record["model"],
                record["evaluation_split"],
                config,
                split_hash,
            )

    if not records:
        return

    # Reuse shared logger validation in a temporary destination.
    with TemporaryDirectory(
        prefix="regression_validation_",
    ) as temporary_directory:

        temporary_config = deepcopy(config)

        temporary_config["paths"]["outputs"] = str(
            Path(temporary_directory).resolve()
        )

        write_results(
            "regression",
            records,
            temporary_config,
        )

        validated_records = _load_existing_records(
            Path(temporary_directory) / "regression"
        )

        expected_records = sorted(
            records,
            key=lambda record: record["experiment_id"],
        )

        if validated_records != expected_records:
            raise ValueError(
                "Existing records failed serialization validation."
            )


# ============================================================
# Training diagnostics
# ============================================================


def _build_training_diagnostics(
    train_record: dict,
    saved_splits: dict,
    config: dict,
) -> dict:
    """Construct standardized model-specific training diagnostics."""

    return {
        "purpose": "training_diagnostics_only",
        "target": config["tasks"]["regression"]["target"],
        "training_samples": len(saved_splits["train"]),
        "validation_samples": len(saved_splits["validation"]),
        "cv_folds": config["evaluation"]["cv_folds"],
        "cv_aggregation": "arithmetic_mean_of_fold_metrics",
        "cv_runtime_definition": "sum_of_fold_fit_seconds",
        "training_runtime_definition": "full_pipeline_fit_seconds",
        "final_test_locked": True,
        "training_result": deepcopy(train_record),
    }


def _validate_training_diagnostics(
    diagnostics: dict,
    model_name: str,
    validation_record: dict,
    saved_splits: dict,
    config: dict,
) -> None:
    """Verify training diagnostics and their relationship to validation."""

    if (
        not isinstance(diagnostics, dict)
        or "training_result" not in diagnostics
    ):
        raise ValueError(
            "Invalid training diagnostics structure."
        )

    train_record = diagnostics["training_result"]

    split_hash = saved_splits["manifest"]["split_hash"]

    _validate_baseline_record(
        train_record,
        model_name,
        "train",
        config,
        split_hash,
    )

    _validate_baseline_record(
        validation_record,
        model_name,
        "validation",
        config,
        split_hash,
    )

    expected_diagnostics = _build_training_diagnostics(
        train_record,
        saved_splits,
        config,
    )

    if set(diagnostics) != set(expected_diagnostics):
        raise ValueError(
            "Invalid training diagnostics fields."
        )

    for field, expected in expected_diagnostics.items():

        actual = diagnostics[field]

        if (
            type(actual) is not type(expected)
            or actual != expected
        ):
            raise ValueError(
                f"Incompatible training diagnostics field: {field}."
            )

    # Training and validation evaluate the same fitted pipeline.
    if (
        train_record["training_time"]
        != validation_record["training_time"]
    ):
        raise ValueError(
            "Training and validation fitting runtimes do not match."
        )


# ============================================================
# Completed experiment detection
# ============================================================


def _get_completed_baselines(
    records: list[dict],
    output_directory: Path,
    saved_splits: dict,
    config: dict,
) -> dict:
    """Return complete and compatible original-feature baselines."""

    split_hash = saved_splits["manifest"]["split_hash"]

    _validate_existing_records(
        records,
        config,
        split_hash,
    )

    records_by_id = {
        record["experiment_id"]: record
        for record in records
    }

    completed = {}

    for model_name in BASELINE_MODELS:

        expected_ids = _expected_experiment_ids(
            model_name
        )

        present_ids = expected_ids.intersection(
            records_by_id
        )

        diagnostics_path = _training_diagnostics_path(
            output_directory,
            model_name,
        )

        diagnostics_exists = diagnostics_path.exists()

        if not present_ids and not diagnostics_exists:
            continue

        if (
            present_ids != expected_ids
            or not diagnostics_exists
        ):
            raise ValueError(
                f"Incomplete baseline evidence for {model_name}. "
                "Inspect existing results and training diagnostics "
                "before continuing."
            )

        try:
            diagnostics = json.loads(
                diagnostics_path.read_text(
                    encoding="utf-8"
                )
            )

        except (ValueError, OSError) as error:

            raise ValueError(
                f"Cannot load training diagnostics "
                f"for {model_name}."
            ) from error

        cv_record = records_by_id[
            _baseline_experiment_id(
                model_name,
                "cv",
            )
        ]

        validation_record = records_by_id[
            _baseline_experiment_id(
                model_name,
                "validation",
            )
        ]

        _validate_baseline_record(
            cv_record,
            model_name,
            "cv",
            config,
            split_hash,
        )

        _validate_baseline_record(
            validation_record,
            model_name,
            "validation",
            config,
            split_hash,
        )

        _validate_training_diagnostics(
            diagnostics,
            model_name,
            validation_record,
            saved_splits,
            config,
        )

        completed[model_name] = {
            "records": [
                deepcopy(cv_record),
                deepcopy(validation_record),
            ],
            "training_diagnostics": diagnostics,
        }

    return completed


# ============================================================
# Safe result persistence
# ============================================================


def _persist_baseline_results(
    model_name: str,
    new_records: list[dict],
    diagnostics: dict,
    existing_records: list[dict],
    output_directory: Path,
    saved_splits: dict,
    config: dict,
) -> list[dict]:
    """Stage and publish a new baseline while preserving existing records."""

    _require_final_test_lock(config)
    _check_selection_freeze(output_directory)

    configured_directory = _output_directory(config)

    if output_directory.resolve() != configured_directory.resolve():
        raise ValueError(
            "Output directory does not match regression configuration."
        )

    if model_name not in BASELINE_MODELS:
        raise ValueError(
            f"Unsupported baseline model: {model_name}."
        )

    split_hash = saved_splits["manifest"]["split_hash"]

    results_path = output_directory / "results.csv"

    diagnostics_path = _training_diagnostics_path(
        output_directory,
        model_name,
    )

    original_results_content = (
        results_path.read_bytes()
        if results_path.exists()
        else None
    )

    if _load_existing_records(output_directory) != existing_records:
        raise RuntimeError(
            "Existing regression results changed during execution."
        )

    _get_completed_baselines(
        existing_records,
        output_directory,
        saved_splits,
        config,
    )

    expected_ids = _expected_experiment_ids(
        model_name
    )

    if len(new_records) != len(BASELINE_SCOPES):
        raise ValueError(
            "Expected exactly two new baseline records."
        )

    new_ids = {
        record["experiment_id"]
        for record in new_records
    }

    if new_ids != expected_ids:
        raise ValueError(
            "Unexpected new baseline experiment IDs."
        )

    existing_ids = {
        record["experiment_id"]
        for record in existing_records
    }

    if existing_ids.intersection(new_ids):
        raise ValueError(
            "New baseline records would overwrite existing experiments."
        )

    if diagnostics_path.exists():
        raise ValueError(
            "Training diagnostics already exist "
            f"for {model_name}."
        )

    records_by_split = {
        record["evaluation_split"]: record
        for record in new_records
    }

    if set(records_by_split) != set(BASELINE_SCOPES):
        raise ValueError(
            "Invalid new baseline evaluation scopes."
        )

    for split in BASELINE_SCOPES:

        _validate_baseline_record(
            records_by_split[split],
            model_name,
            split,
            config,
            split_hash,
        )

    _validate_training_diagnostics(
        diagnostics,
        model_name,
        records_by_split["validation"],
        saved_splits,
        config,
    )

    combined_records = sorted(
        deepcopy(existing_records) + deepcopy(new_records),
        key=lambda record: record["experiment_id"],
    )

    diagnostics_content = json.dumps(
        diagnostics,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Stage on the same filesystem as the official outputs.
    with TemporaryDirectory(
        prefix=".baseline_stage_",
        dir=output_directory,
    ) as staging_directory:

        staging_root = Path(
            staging_directory
        ).resolve()

        staged_config = deepcopy(config)

        staged_config["paths"]["outputs"] = str(
            staging_root
        )

        write_results(
            "regression",
            combined_records,
            staged_config,
        )

        staged_output = staging_root / "regression"

        staged_results_path = (
            staged_output / "results.csv"
        )

        staged_diagnostics_path = (
            staged_output / diagnostics_path.name
        )

        staged_diagnostics_path.write_text(
            diagnostics_content,
            encoding="utf-8",
            newline="\n",
        )

        staged_records = _load_existing_records(
            staged_output
        )

        if staged_records != combined_records:
            raise ValueError(
                "Staged results do not match combined records."
            )

        staged_diagnostics = json.loads(
            staged_diagnostics_path.read_text(
                encoding="utf-8"
            )
        )

        if staged_diagnostics != diagnostics:
            raise ValueError(
                "Staged training diagnostics do not match."
            )

        # Recheck protection immediately before publication.
        _check_selection_freeze(output_directory)

        current_results_content = (
            results_path.read_bytes()
            if results_path.exists()
            else None
        )

        if current_results_content != original_results_content:
            raise RuntimeError(
                "Regression results changed before publication."
            )

        if diagnostics_path.exists():
            raise RuntimeError(
                "Training diagnostics appeared before publication."
            )

        # Publish diagnostics first.
        staged_diagnostics_path.replace(
            diagnostics_path
        )

        try:
            staged_results_path.replace(
                results_path
            )

        except BaseException:

            diagnostics_path.unlink(
                missing_ok=True
            )

            raise

    return combined_records


# ============================================================
# Phase D: Single-model baseline execution
# ============================================================


def _run_model_baseline(
    model_name: str,
    config: dict,
    saved_splits: dict,
) -> dict:
    """Execute one complete original-feature baseline experiment."""

    _require_final_test_lock(config)

    _check_selection_freeze(
        _output_directory(config)
    )

    if model_name not in BASELINE_MODELS:
        raise ValueError(
            f"Unsupported baseline model: {model_name}."
        )

    split_hash = saved_splits["manifest"]["split_hash"]

    scale_numeric = model_name == "ridge"

    start_time = perf_counter()

    print(
        f"\n[{model_name}] Preparing baseline pipeline...",
        flush=True,
    )

    cv_pipeline = build_model_pipeline(
        task="regression",
        estimator=get_model(model_name, config),
        config=config,
        scale_numeric=scale_numeric,
        dense_output=False,
    )

    print(
        f"[{model_name}] [1/4] Running canonical "
        f"{config['evaluation']['cv_folds']}-fold CV...",
        flush=True,
    )

    cv_start = perf_counter()

    cv_record = evaluate_cv(
        cv_pipeline,
        model_name,
        config,
        configuration="baseline",
        representation="original",
    )

    print(
        f"[{model_name}] CV completed. "
        f"Elapsed: {perf_counter() - cv_start:.2f}s. "
        f"MAE: {cv_record['metrics']['mae']:.4f}",
        flush=True,
    )

    print(
        f"[{model_name}] [2/4] Fitting the complete "
        "training partition...",
        flush=True,
    )

    fitted_pipeline = train_model(
        model_name,
        config,
        split="train",
    )

    print(
        f"[{model_name}] Full training fit completed. "
        f"Fit time: {fitted_pipeline.fit_seconds_:.2f}s.",
        flush=True,
    )

    print(
        f"[{model_name}] [3/4] Evaluating training performance...",
        flush=True,
    )

    train_record = evaluate_model(
        fitted_pipeline,
        model_name,
        config,
        configuration="baseline",
        split="train",
        representation="original",
    )

    print(
        f"[{model_name}] [4/4] Evaluating validation performance...",
        flush=True,
    )

    validation_record = evaluate_model(
        fitted_pipeline,
        model_name,
        config,
        configuration="baseline",
        split="validation",
        representation="original",
    )

    records = [
        cv_record,
        validation_record,
    ]

    for record, split in (
        (cv_record, "cv"),
        (train_record, "train"),
        (validation_record, "validation"),
    ):

        _validate_baseline_record(
            record,
            model_name,
            split,
            config,
            split_hash,
        )

    diagnostics = _build_training_diagnostics(
        train_record,
        saved_splits,
        config,
    )

    _validate_training_diagnostics(
        diagnostics,
        model_name,
        validation_record,
        saved_splits,
        config,
    )

    elapsed_seconds = perf_counter() - start_time

    print(
        f"[{model_name}] Experiment calculations completed. "
        f"Elapsed: {elapsed_seconds:.2f}s.",
        flush=True,
    )

    return {
        "records": records,
        "training_diagnostics": diagnostics,
        "elapsed_seconds": elapsed_seconds,
    }


# ============================================================
# Phase D: Experimental summary
# ============================================================


def _print_baseline_summary(
    model_name: str,
    result: dict,
) -> None:
    """Display one model's training, CV and validation results."""

    train_record = result[
        "training_diagnostics"
    ]["training_result"]

    records_by_split = {
        record["evaluation_split"]: record
        for record in result["records"]
    }

    ordered_records = [
        train_record,
        records_by_split["cv"],
        records_by_split["validation"],
    ]

    print(f"\n=== {model_name.upper()} BASELINE ===")

    print(
        f"{'Split':<14}"
        f"{'MAE':>12}"
        f"{'MSE':>14}"
        f"{'RMSE':>12}"
        f"{'R2':>12}"
    )

    print("-" * 64)

    for record in ordered_records:

        metrics = record["metrics"]

        print(
            f"{record['evaluation_split']:<14}"
            f"{metrics['mae']:>12.4f}"
            f"{metrics['mse']:>14.4f}"
            f"{metrics['rmse']:>12.4f}"
            f"{metrics['r2']:>12.4f}"
        )

    print(
        "\nCV summed fold fit time:",
        round(
            records_by_split["cv"]["training_time"],
            4,
        ),
        "seconds",
    )

    print(
        "Full training fit time:",
        round(train_record["training_time"], 4),
        "seconds",
    )

    if result.get("elapsed_seconds") is not None:

        print(
            "Experiment elapsed time:",
            round(result["elapsed_seconds"], 4),
            "seconds",
        )

    print(
        "Canonical split hash:",
        train_record["split_hash"],
    )


# ============================================================
# Phase D: Multi-model orchestration
# ============================================================


def run_all_baselines(
    config: dict,
    *,
    model_names: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Execute missing baselines and preserve completed experiments."""

    _require_final_test_lock(config)

    output_directory = _output_directory(config)

    # Reject frozen experiments before data access or fitting.
    _check_selection_freeze(output_directory)

    if model_names is None:

        requested_models = BASELINE_MODELS

    else:

        if not isinstance(model_names, (list, tuple)):
            raise ValueError(
                "Requested baseline models must be a list or tuple."
            )

        if not model_names:
            raise ValueError(
                "At least one baseline model must be requested."
            )

        if not all(
            isinstance(name, str)
            for name in model_names
        ):
            raise ValueError(
                "Baseline model identifiers must be strings."
            )

        if len(model_names) != len(set(model_names)):
            raise ValueError(
                "Duplicate requested baseline models."
            )

        unknown_models = set(model_names) - set(BASELINE_MODELS)

        if unknown_models:
            raise ValueError(
                f"Unsupported baseline models: "
                f"{sorted(unknown_models)}."
            )

        # Always use the canonical execution order.
        requested_models = tuple(
            model_name
            for model_name in BASELINE_MODELS
            if model_name in model_names
        )

    overall_start = perf_counter()

    saved_splits = load_splits(config)

    split_hash = saved_splits["manifest"]["split_hash"]

    existing_records = _load_existing_records(
        output_directory
    )

    completed = _get_completed_baselines(
        existing_records,
        output_directory,
        saved_splits,
        config,
    )

    executed_models = []
    skipped_models = []
    model_results = {}

    print(
        "\n=== REGRESSION BASELINE EXPERIMENTS ===",
        flush=True,
    )

    print(
        "Requested models:",
        ", ".join(requested_models),
        flush=True,
    )

    print(
        "Canonical split hash:",
        split_hash,
        flush=True,
    )

    print(
        "Final test locked:",
        config["evaluation"]["final_test_locked"],
        flush=True,
    )

    total_models = len(requested_models)

    for position, model_name in enumerate(
        requested_models,
        start=1,
    ):

        _check_selection_freeze(output_directory)

        print(
            f"\n--- MODEL {position}/{total_models}: "
            f"{model_name} ---",
            flush=True,
        )

        if model_name in completed:

            print(
                f"[{model_name}] SKIPPED: "
                "Complete compatible baseline already exists.",
                flush=True,
            )

            skipped_models.append(model_name)

            result = deepcopy(
                completed[model_name]
            )

            result["status"] = "skipped"
            result["elapsed_seconds"] = None

            model_results[model_name] = result

            _print_baseline_summary(
                model_name,
                result,
            )

            continue

        print(
            f"[{model_name}] No completed baseline found.",
            flush=True,
        )

        result = _run_model_baseline(
            model_name,
            config,
            saved_splits,
        )

        print(
            f"[{model_name}] Validating and persisting results...",
            flush=True,
        )

        existing_records = _persist_baseline_results(
            model_name=model_name,
            new_records=result["records"],
            diagnostics=result["training_diagnostics"],
            existing_records=existing_records,
            output_directory=output_directory,
            saved_splits=saved_splits,
            config=config,
        )

        executed_models.append(model_name)

        result["status"] = "executed"

        model_results[model_name] = result

        completed[model_name] = {
            "records": deepcopy(result["records"]),
            "training_diagnostics": deepcopy(
                result["training_diagnostics"]
            ),
        }

        print(
            f"[{model_name}] SAVED: "
            "Official baseline evidence persisted successfully.",
            flush=True,
        )

        _print_baseline_summary(
            model_name,
            result,
        )

    # Verify the final persisted state.
    final_records = _load_existing_records(
        output_directory
    )

    if final_records != existing_records:
        raise RuntimeError(
            "Final persisted results do not match expected records."
        )

    final_completed = _get_completed_baselines(
        final_records,
        output_directory,
        saved_splits,
        config,
    )

    if not set(requested_models).issubset(
        final_completed
    ):
        raise RuntimeError(
            "One or more requested baselines are incomplete."
        )

    _check_selection_freeze(output_directory)

    elapsed_seconds = perf_counter() - overall_start

    print("\n=== BASELINE EXECUTION SUMMARY ===")

    print(
        "Executed models:",
        ", ".join(executed_models) or "None",
    )

    print(
        "Skipped models:",
        ", ".join(skipped_models) or "None",
    )

    print(
        "Completed baseline models:",
        f"{len(final_completed)}/{len(BASELINE_MODELS)}",
    )

    print(
        "Total official regression records:",
        len(final_records),
    )

    print(
        "Total elapsed execution time:",
        f"{elapsed_seconds:.2f}s",
    )

    print(
        "Results CSV:",
        output_directory / "results.csv",
    )

    print(
        "Final test locked:",
        config["evaluation"]["final_test_locked"],
    )

    return {
        "records": final_records,
        "model_results": model_results,
        "executed_models": executed_models,
        "skipped_models": skipped_models,
        "completed_models": [
            model_name
            for model_name in BASELINE_MODELS
            if model_name in final_completed
        ],
        "output_directory": output_directory,
        "elapsed_seconds": elapsed_seconds,
    }


# ============================================================
# Historical Milestone 1 public interface
# ============================================================


def run_baseline(config: dict) -> dict:
    """Execute the historical Ridge baseline and save its results."""

    _require_final_test_lock(config)

    settings = config["task_settings"]["regression"]
    model_name = settings["baseline_model"]

    if model_name != "ridge":
        raise ValueError(
            "The Milestone 1 reference model must be Ridge."
        )

    output_directory = _output_directory(config)

    _check_selection_freeze(output_directory)

    _check_existing_results(
        output_directory,
        _expected_experiment_ids(model_name),
    )

    saved_splits = load_splits(config)

    result = _run_model_baseline(
        model_name,
        config,
        saved_splits,
    )

    records = result["records"]

    diagnostics = result["training_diagnostics"]

    diagnostics_content = json.dumps(
        diagnostics,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"

    # Preserve historical Ridge rerun semantics.
    _check_selection_freeze(output_directory)

    _check_existing_results(
        output_directory,
        _expected_experiment_ids(model_name),
    )

    write_results(
        "regression",
        records,
        config,
    )

    diagnostics_path = _training_diagnostics_path(
        output_directory,
        model_name,
    )

    diagnostics_path.write_text(
        diagnostics_content,
        encoding="utf-8",
        newline="\n",
    )

    return {
        "records": records,
        "training_diagnostics": diagnostics,
        "output_directory": output_directory,
    }


# ============================================================
# Command-line interface
# ============================================================


def main() -> None:
    """Execute requested original-feature regression baselines."""

    parser = argparse.ArgumentParser(
        description=(
            "Execute regression baseline experiments "
            "with safe model-level resumption."
        )
    )

    parser.add_argument(
        "--model",
        choices=("all", *BASELINE_MODELS),
        default="all",
        help=(
            "Baseline model to execute. "
            "Completed compatible experiments are skipped."
        ),
    )

    args = parser.parse_args()

    config = load_config_for_tasks(
        ["regression"]
    )

    requested_models = (
        None
        if args.model == "all"
        else [args.model]
    )

    run_all_baselines(
        config,
        model_names=requested_models,
    )


if __name__ == "__main__":
    main()