
"""Persistence and resumption of original-feature regression tuning."""

import argparse
import json

from copy import deepcopy
from math import isfinite, isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from sklearn.model_selection import ParameterGrid, ParameterSampler

from src.utils.config import load_config_for_tasks
from src.data.splits import load_splits
from src.regression.models import get_model

from src.regression.baseline import (
    _output_directory,
    _load_existing_records,
    _get_completed_baselines,
    _validate_regression_metrics,
    _build_training_diagnostics,
)

from src.regression.tune import (
    SEARCH_METHODS,
    _validate_tuning_request,
    _get_search_space,
    _candidate_count,
    _validate_search_winner,
    tune_model,
    evaluate_tuned_model,
)

from src.tuning.experiment_logger import (
    RESULT_COLUMNS,
    write_results,
    write_search_results,
)


TASK = "regression"
REPRESENTATION = "original"


# ============================================================
# Search record loading and identification
# ============================================================


def _read_bytes(path: Path) -> bytes | None:
    """Read existing evidence without modifying the file."""
    return path.read_bytes() if path.exists() else None


def _load_search_records(output_directory: Path) -> list[dict]:
    """Load previously persisted hyperparameter search evidence."""

    path = output_directory / "search_results.json"

    if not path.exists():
        return []

    records = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(records, list):
        raise ValueError("Search results must contain a list.")

    seen = set()

    for record in records:

        if not isinstance(record, dict):
            raise ValueError("Invalid search record structure.")

        identity = (
            record["model"],
            record["representation"],
        )

        if identity in seen:
            raise ValueError("Duplicate search record.")

        seen.add(identity)

    return records


def _sort_search_records(records: list[dict]) -> list[dict]:
    """Use the shared logger's deterministic search ordering."""

    return sorted(
        records,
        key=lambda record: (
            record["model"],
            record["representation"],
        ),
    )


def _build_search_record(
    model_name: str,
    search_result: dict,
    split_hash: str,
) -> dict:
    """Convert the shared search output into a logging record."""

    return {
        "task": TASK,
        "model": model_name,
        "representation": REPRESENTATION,
        "method": SEARCH_METHODS[model_name],
        "search_space": deepcopy(search_result["search_space"]),
        "optimization_metric": search_result["optimization_metric"],
        "best_params": deepcopy(search_result["best_params"]),
        "best_cv_score": search_result["best_cv_score"],
        "fit_seconds": search_result["fit_seconds"],
        "split_hash": split_hash,
        "candidates": deepcopy(search_result["cv_results"]),
    }


def _restore_search_result(record: dict) -> dict:
    """Recover the original tune_model return contract."""

    return {
        "best_params": deepcopy(record["best_params"]),
        "best_cv_score": record["best_cv_score"],
        "search_space": deepcopy(record["search_space"]),
        "optimization_metric": record["optimization_metric"],
        "cv_results": deepcopy(record["candidates"]),
        "fit_seconds": record["fit_seconds"],
    }


# ============================================================
# Search reproducibility and compatibility validation
# ============================================================


def _expected_candidates(
    model_name: str,
    config: dict,
) -> list[dict]:
    """Reconstruct the configured deterministic candidate sequence."""

    space = {
        name.removeprefix("model__"): values
        for name, values in _get_search_space(
            model_name, config
        ).items()
    }

    method = SEARCH_METHODS[model_name]

    if method == "grid":
        return list(ParameterGrid(space))

    count = _candidate_count(space, method, config)

    return list(
        ParameterSampler(
            space,
            n_iter=count,
            random_state=config["project"]["random_state"],
        )
    )


def _validate_original_search(
    record: dict,
    config: dict,
    split_hash: str,
) -> None:
    """Validate original-feature search identity and compatibility."""

    model_name = record["model"]

    _validate_tuning_request(model_name, config)

    expected = {
        "task": TASK,
        "representation": REPRESENTATION,
        "method": SEARCH_METHODS[model_name],
        "optimization_metric": "mae",
        "split_hash": split_hash,
    }

    for field, value in expected.items():

        if record.get(field) != value:
            raise ValueError(
                f"Incompatible search field: {field}."
            )

    result = _restore_search_result(record)

    _validate_search_winner(
        model_name,
        result,
        config,
    )

    actual_candidates = [
        candidate["params"]
        for candidate in record["candidates"]
    ]

    # JSON comparison preserves parameter types.
    actual = json.dumps(
        actual_candidates,
        sort_keys=True,
        allow_nan=False,
    )

    expected = json.dumps(
        _expected_candidates(model_name, config),
        sort_keys=True,
        allow_nan=False,
    )

    if actual != expected:
        raise ValueError(
            f"Candidate sequence does not match the configured "
            f"search for {model_name}."
        )

    for candidate in record["candidates"]:

        if candidate["status"] not in {"ok", "failed"}:
            raise ValueError("Invalid candidate status.")

        duration = candidate["fit_seconds"]

        if duration is not None:

            if (
                type(duration) not in (int, float)
                or not isfinite(duration)
                or duration < 0
            ):
                raise ValueError("Invalid candidate fit time.")

        for score in candidate["fold_scores"]:

            if score is None and candidate["status"] == "failed":
                continue

            if (
                type(score) not in (int, float)
                or not isfinite(score)
                or score < 0
            ):
                raise ValueError("Invalid candidate fold MAE.")

        if candidate["status"] == "ok":

            if candidate["reason"] is not None:
                raise ValueError(
                    "Successful candidate cannot have a failure reason."
                )

            if duration is None:
                raise ValueError(
                    "Successful candidate requires a measured runtime."
                )


def _validate_search_records(
    records: list[dict],
    config: dict,
    split_hash: str,
) -> None:
    """Validate complete search evidence without rewriting official files."""

    if not records:
        return

    # Reuse shared logger validation in an isolated destination.
    with TemporaryDirectory(
        prefix="regression_search_validation_"
    ) as directory:

        temporary_config = deepcopy(config)

        temporary_config["paths"]["outputs"] = directory

        write_search_results(
            TASK,
            records,
            temporary_config,
        )

        restored = _load_search_records(
            Path(directory) / TASK
        )

        if restored != _sort_search_records(records):
            raise ValueError(
                "Search serialization verification failed."
            )

    for record in records:

        if record["split_hash"] != split_hash:
            raise ValueError("Search split checksum mismatch.")

        if record["representation"] == REPRESENTATION:

            _validate_original_search(
                record,
                config,
                split_hash,
            )


# ============================================================
# Search checkpoint persistence
# ============================================================


def _persist_search_checkpoint(
    model_name: str,
    search_result: dict,
    existing_records: list[dict],
    output_directory: Path,
    split_hash: str,
    config: dict,
) -> dict:
    """Stage and publish a completed search without losing prior searches."""

    _validate_tuning_request(model_name, config)

    if output_directory.resolve() != _output_directory(config).resolve():
        raise ValueError("Unexpected regression output directory.")

    path = output_directory / "search_results.json"

    original_content = _read_bytes(path)

    if _load_search_records(output_directory) != existing_records:
        raise RuntimeError("Search records changed during execution.")

    identity = (model_name, REPRESENTATION)

    if any(
        (record["model"], record["representation"]) == identity
        for record in existing_records
    ):
        raise ValueError(
            "Search checkpoint already exists for this model."
        )

    new_record = _build_search_record(
        model_name,
        search_result,
        split_hash,
    )

    combined = _sort_search_records(
        deepcopy(existing_records) + [new_record]
    )

    _validate_search_records(
        combined,
        config,
        split_hash,
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Stage on the same filesystem for single-file replacement.
    with TemporaryDirectory(
        prefix=".search_stage_",
        dir=output_directory,
    ) as staging_directory:

        stage_config = deepcopy(config)

        stage_config["paths"]["outputs"] = staging_directory

        write_search_results(
            TASK,
            combined,
            stage_config,
        )

        staged_output = Path(staging_directory) / TASK

        staged_path = staged_output / path.name

        if _load_search_records(staged_output) != combined:
            raise ValueError("Staged search records do not match.")

        _validate_tuning_request(model_name, config)

        if _read_bytes(path) != original_content:
            raise RuntimeError(
                "Search results changed before publication."
            )

        staged_path.replace(path)

    return new_record


def get_or_run_search(
    model_name: str,
    config: dict,
) -> dict:
    """Reuse a compatible search or execute and checkpoint a new one."""

    _validate_tuning_request(model_name, config)

    output_directory = _output_directory(config)

    saved = load_splits(config)

    split_hash = saved["manifest"]["split_hash"]

    # Protect completed baseline evidence before expensive searches.
    evaluation_records = _load_existing_records(
        output_directory
    )

    completed_baselines = _get_completed_baselines(
        evaluation_records,
        output_directory,
        saved,
        config,
    )

    if model_name not in completed_baselines:
        raise ValueError(
            f"Complete baseline evidence is required for {model_name}."
        )

    existing_searches = _load_search_records(
        output_directory
    )

    _validate_search_records(
        existing_searches,
        config,
        split_hash,
    )

    existing = next(
        (
            record
            for record in existing_searches
            if record["model"] == model_name
            and record["representation"] == REPRESENTATION
        ),
        None,
    )

    if existing is not None:

        print(
            f"[{model_name}] REUSED: compatible search checkpoint.",
            flush=True,
        )

        return {
            "status": "reused",
            "search_result": _restore_search_result(existing),
            "search_record": deepcopy(existing),
        }

    # Tuned evaluation evidence must not exist without its search.
    if any(
        record["model"] == model_name
        and record["configuration"] == "tuned"
        and record["representation"] == REPRESENTATION
        for record in evaluation_records
    ):
        raise ValueError(
            "Tuned evaluation exists without a search checkpoint."
        )

    diagnostics_path = (
        output_directory
        / f"training_diagnostics_tuned_{model_name}.json"
    )

    if diagnostics_path.exists():
        raise ValueError(
            "Tuned diagnostics exist without a search checkpoint."
        )

    results_path = output_directory / "results.csv"

    previous_results = _read_bytes(results_path)

    search_result = tune_model(model_name, config)

    if _read_bytes(results_path) != previous_results:
        raise RuntimeError(
            "Evaluation records changed during hyperparameter search."
        )

    # Confirm canonical split identity again before publication.
    current = load_splits(config)

    if current["manifest"]["split_hash"] != split_hash:
        raise RuntimeError("Canonical splits changed during search.")

    search_record = _persist_search_checkpoint(
        model_name=model_name,
        search_result=search_result,
        existing_records=existing_searches,
        output_directory=output_directory,
        split_hash=split_hash,
        config=config,
    )

    print(
        f"[{model_name}] SAVED: search checkpoint published.",
        flush=True,
    )

    return {
        "status": "executed",
        "search_result": search_result,
        "search_record": search_record,
    }


# ============================================================
# Tuned evaluation identification and validation
# ============================================================


def _tuned_experiment_id(
    model_name: str,
    split: str,
) -> str:
    """Construct a canonical original-feature tuned experiment ID."""

    return (
        f"regression:{model_name}:tuned:"
        f"original:{split}:supervised"
    )


def _tuned_diagnostics_path(
    output_directory: Path,
    model_name: str,
) -> Path:
    """Locate model-specific tuned training diagnostics."""

    return (
        output_directory
        / f"training_diagnostics_tuned_{model_name}.json"
    )


def _validate_tuned_record(
    record: dict,
    model_name: str,
    split: str,
    search_record: dict,
    split_hash: str,
    config: dict,
) -> None:
    """Validate a tuned evaluation record against its search winner."""

    if not isinstance(record, dict):
        raise ValueError("Tuned record must be a dictionary.")

    if set(record) != set(RESULT_COLUMNS):
        raise ValueError("Invalid tuned record fields.")

    if split not in {"train", "cv", "validation"}:
        raise ValueError(
            "Invalid tuned development evaluation split."
        )

    scale = (
        "scaled"
        if model_name == "ridge"
        else "unscaled"
    )

    schema_version = config["project"]["schema_version"]

    expected = {
        "experiment_id": _tuned_experiment_id(
            model_name,
            split,
        ),
        "task": TASK,
        "model": model_name,
        "configuration": "tuned",
        "representation": REPRESENTATION,
        "preprocessing": f"schema_v{schema_version}:{scale}:sparse",
        "evaluation_split": split,
        "split_hash": split_hash,
        "seed": config["project"]["random_state"],
        "sample_id": "supervised",
    }

    for field, value in expected.items():

        if (
            type(record[field]) is not type(value)
            or record[field] != value
        ):
            raise ValueError(
                f"Incompatible tuned record field: {field}."
            )

    estimator = get_model(model_name, config)

    estimator.set_params(**search_record["best_params"])

    expected_parameters = estimator.get_params(
        deep=False
    )

    if json.dumps(
        record["parameters"],
        sort_keys=True,
        allow_nan=False,
    ) != json.dumps(
        expected_parameters,
        sort_keys=True,
        allow_nan=False,
    ):
        raise ValueError(
            "Tuned parameters do not match the search winner."
        )

    duration = record["training_time"]

    if (
        type(duration) not in (int, float)
        or not isfinite(duration)
        or duration < 0
    ):
        raise ValueError("Invalid tuned training runtime.")

    metrics = record["metrics"]

    _validate_regression_metrics(metrics)

    if split == "cv":

        if not isclose(
            metrics["mae"],
            search_record["best_cv_score"],
            rel_tol=1e-9,
            abs_tol=1e-8,
        ):
            raise ValueError(
                "Tuned CV MAE does not match the search winner."
            )

    else:

        if not isclose(
            metrics["rmse"],
            metrics["mse"] ** 0.5,
            rel_tol=1e-9,
            abs_tol=1e-8,
        ):
            raise ValueError("Inconsistent tuned RMSE and MSE.")


def _validate_tuned_evidence(
    model_name: str,
    records: list[dict],
    diagnostics: dict,
    search_record: dict,
    saved_splits: dict,
    config: dict,
) -> None:
    """Validate a complete tuned experiment and its diagnostics."""

    split_hash = saved_splits["manifest"]["split_hash"]

    _validate_original_search(
        search_record,
        config,
        split_hash,
    )

    if search_record["model"] != model_name:
        raise ValueError("Search and evaluation model mismatch.")

    if not isinstance(records, list) or len(records) != 2:
        raise ValueError("Expected two tuned evaluation records.")

    by_split = {
        record["evaluation_split"]: record
        for record in records
    }

    if set(by_split) != {"cv", "validation"}:
        raise ValueError(
            "Expected tuned CV and validation records."
        )

    for split, record in by_split.items():

        _validate_tuned_record(
            record,
            model_name,
            split,
            search_record,
            split_hash,
            config,
        )

    if (
        not isinstance(diagnostics, dict)
        or "training_result" not in diagnostics
    ):
        raise ValueError("Invalid tuned training diagnostics.")

    train_record = diagnostics["training_result"]

    _validate_tuned_record(
        train_record,
        model_name,
        "train",
        search_record,
        split_hash,
        config,
    )

    expected_diagnostics = _build_training_diagnostics(
        train_record,
        saved_splits,
        config,
    )

    if set(diagnostics) != set(expected_diagnostics):
        raise ValueError("Invalid tuned diagnostics fields.")

    for field, expected in expected_diagnostics.items():

        actual = diagnostics[field]

        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(
                f"Incompatible tuned diagnostics field: {field}."
            )

    if (
        train_record["training_time"]
        != by_split["validation"]["training_time"]
    ):
        raise ValueError(
            "Training and validation runtimes do not match."
        )


# ============================================================
# Completed tuned experiment detection
# ============================================================


def _get_completed_tuned(
    records: list[dict],
    searches: list[dict],
    output_directory: Path,
    saved_splits: dict,
    config: dict,
) -> dict:
    """Detect complete compatible original-feature tuned experiments."""

    split_hash = saved_splits["manifest"]["split_hash"]

    _validate_search_records(
        searches,
        config,
        split_hash,
    )

    records_by_id = {
        record["experiment_id"]: record
        for record in records
    }

    searches_by_model = {
        record["model"]: record
        for record in searches
        if record["representation"] == REPRESENTATION
    }

    completed = {}

    for model_name in SEARCH_METHODS:

        expected_ids = {
            _tuned_experiment_id(model_name, "cv"),
            _tuned_experiment_id(model_name, "validation"),
        }

        present_ids = expected_ids.intersection(
            records_by_id
        )

        diagnostics_path = _tuned_diagnostics_path(
            output_directory,
            model_name,
        )

        has_diagnostics = diagnostics_path.exists()

        # A search-only checkpoint is a valid resumable state.
        if not present_ids and not has_diagnostics:
            continue

        if (
            present_ids != expected_ids
            or not has_diagnostics
            or model_name not in searches_by_model
        ):
            raise ValueError(
                f"Incomplete tuned evidence for {model_name}. "
                "Inspect the saved files before continuing."
            )

        diagnostics = json.loads(
            diagnostics_path.read_text(encoding="utf-8")
        )

        model_records = [
            records_by_id[
                _tuned_experiment_id(model_name, "cv")
            ],
            records_by_id[
                _tuned_experiment_id(model_name, "validation")
            ],
        ]

        search_record = searches_by_model[model_name]

        _validate_tuned_evidence(
            model_name,
            model_records,
            diagnostics,
            search_record,
            saved_splits,
            config,
        )

        completed[model_name] = {
            "records": deepcopy(model_records),
            "training_diagnostics": deepcopy(diagnostics),
            "search_record": deepcopy(search_record),
        }

    return completed


# ============================================================
# Safe tuned evaluation persistence
# ============================================================


def _persist_tuned_evaluation(
    model_name: str,
    evaluation: dict,
    search_record: dict,
    existing_records: list[dict],
    existing_searches: list[dict],
    output_directory: Path,
    saved_splits: dict,
    config: dict,
) -> list[dict]:
    """Publish tuned evidence while preserving existing experiments."""

    _validate_tuning_request(model_name, config)

    if output_directory.resolve() != _output_directory(config).resolve():
        raise ValueError("Unexpected regression output directory.")

    results_path = output_directory / "results.csv"

    searches_path = output_directory / "search_results.json"

    diagnostics_path = _tuned_diagnostics_path(
        output_directory,
        model_name,
    )

    original_results = _read_bytes(results_path)

    original_searches = _read_bytes(searches_path)

    if _load_existing_records(output_directory) != existing_records:
        raise RuntimeError("Existing evaluation records changed.")

    if _load_search_records(output_directory) != existing_searches:
        raise RuntimeError("Existing search records changed.")

    completed_baselines = _get_completed_baselines(
        existing_records,
        output_directory,
        saved_splits,
        config,
    )

    if model_name not in completed_baselines:
        raise ValueError("Required baseline evidence is missing.")

    completed = _get_completed_tuned(
        existing_records,
        existing_searches,
        output_directory,
        saved_splits,
        config,
    )

    if model_name in completed:
        raise ValueError("Tuned experiment already exists.")

    if search_record not in existing_searches:
        raise ValueError("Search checkpoint was not published.")

    new_records = evaluation["records"]

    diagnostics = evaluation["training_diagnostics"]

    _validate_tuned_evidence(
        model_name,
        new_records,
        diagnostics,
        search_record,
        saved_splits,
        config,
    )

    existing_ids = {
        record["experiment_id"]
        for record in existing_records
    }

    new_ids = {
        record["experiment_id"]
        for record in new_records
    }

    if existing_ids.intersection(new_ids):
        raise ValueError(
            "Tuned records would overwrite experiments."
        )

    if diagnostics_path.exists():
        raise ValueError("Tuned diagnostics already exist.")

    combined = sorted(
        deepcopy(existing_records) + deepcopy(new_records),
        key=lambda record: record["experiment_id"],
    )

    # Validate every stored regression metric dictionary.
    for record in combined:

        _validate_regression_metrics(
            record["metrics"]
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

    with TemporaryDirectory(
        prefix=".tuned_stage_",
        dir=output_directory,
    ) as staging_directory:

        stage_config = deepcopy(config)

        stage_config["paths"]["outputs"] = staging_directory

        write_results(
            TASK,
            combined,
            stage_config,
        )

        staged_output = Path(staging_directory) / TASK

        staged_results = staged_output / results_path.name

        staged_diagnostics = (
            staged_output / diagnostics_path.name
        )

        staged_diagnostics.write_text(
            diagnostics_content,
            encoding="utf-8",
            newline="\n",
        )

        if _load_existing_records(staged_output) != combined:
            raise ValueError(
                "Staged evaluation records do not match."
            )

        restored_diagnostics = json.loads(
            staged_diagnostics.read_text(encoding="utf-8")
        )

        if restored_diagnostics != diagnostics:
            raise ValueError(
                "Staged tuned diagnostics do not match."
            )

        # Recheck protection before replacing official evidence.
        _validate_tuning_request(model_name, config)

        if _read_bytes(results_path) != original_results:
            raise RuntimeError(
                "Evaluation results changed before publication."
            )

        if _read_bytes(searches_path) != original_searches:
            raise RuntimeError(
                "Search results changed before publication."
            )

        if diagnostics_path.exists():
            raise RuntimeError(
                "Tuned diagnostics appeared before publication."
            )

        # Publish diagnostics, followed by the combined CSV.
        staged_diagnostics.replace(diagnostics_path)

        try:

            staged_results.replace(results_path)

        except Exception:

            # Roll back diagnostics if CSV replacement fails.
            diagnostics_path.unlink(missing_ok=True)

            raise

    return combined


# ============================================================
# Model request validation
# ============================================================


def _resolve_requested_models(
    model_names: list[str] | tuple[str, ...] | None,
) -> tuple[str, ...]:
    """Validate requested models and preserve canonical ordering."""

    available = tuple(SEARCH_METHODS)

    if model_names is None:
        return available

    if not isinstance(model_names, (list, tuple)):
        raise ValueError(
            "Model names must be a list or tuple."
        )

    if not model_names:
        raise ValueError(
            "At least one model must be requested."
        )

    if not all(
        isinstance(name, str)
        for name in model_names
    ):
        raise ValueError("Model names must be strings.")

    if len(model_names) != len(set(model_names)):
        raise ValueError("Duplicate requested models.")

    unknown = set(model_names) - set(available)

    if unknown:
        raise ValueError(
            f"Unsupported regression models: {sorted(unknown)}."
        )

    return tuple(
        name
        for name in available
        if name in model_names
    )


# ============================================================
# Experiment reporting
# ============================================================


def _print_tuned_summary(
    model_name: str,
    result: dict,
) -> None:
    """Display the search winner, metrics and measured runtimes."""

    search = result["search_record"]

    train = result[
        "training_diagnostics"
    ]["training_result"]

    by_split = {
        record["evaluation_split"]: record
        for record in result["records"]
    }

    print(f"\n=== {model_name.upper()} TUNED RESULTS ===")

    print(
        "Best parameters:",
        search["best_params"],
    )

    print(
        "Search candidates:",
        len(search["candidates"]),
    )

    print(
        f"Best search CV MAE: "
        f"{search['best_cv_score']:.4f}"
    )

    print(
        f"{'Split':<14}"
        f"{'MAE':>12}"
        f"{'MSE':>14}"
        f"{'RMSE':>12}"
        f"{'R2':>12}"
    )

    print("-" * 64)

    for record in (
        train,
        by_split["cv"],
        by_split["validation"],
    ):

        metrics = record["metrics"]

        print(
            f"{record['evaluation_split']:<14}"
            f"{metrics['mae']:>12.4f}"
            f"{metrics['mse']:>14.4f}"
            f"{metrics['rmse']:>12.4f}"
            f"{metrics['r2']:>12.4f}"
        )

    print(
        f"\nSearch elapsed time: "
        f"{search['fit_seconds']:.4f}s"
    )

    print(
        f"CV summed fold fitting time: "
        f"{by_split['cv']['training_time']:.4f}s"
    )

    print(
        f"Full training fitting time: "
        f"{train['training_time']:.4f}s"
    )

    print(
        "Canonical split hash:",
        train["split_hash"],
    )


# ============================================================
# Complete tuned experiment orchestration
# ============================================================


def run_tuned_experiments(
    config: dict,
    *,
    model_names: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Execute or resume original-feature tuned regression experiments."""

    requested = _resolve_requested_models(
        model_names
    )

    for model_name in requested:

        _validate_tuning_request(
            model_name,
            config,
        )

    start = perf_counter()

    output_directory = _output_directory(config)

    saved_splits = load_splits(config)

    split_hash = saved_splits["manifest"]["split_hash"]

    records = _load_existing_records(output_directory)

    searches = _load_search_records(output_directory)

    baselines = _get_completed_baselines(
        records,
        output_directory,
        saved_splits,
        config,
    )

    if not set(requested).issubset(baselines):

        missing = set(requested) - set(baselines)

        raise ValueError(
            f"Missing required baselines: {sorted(missing)}."
        )

    completed = _get_completed_tuned(
        records,
        searches,
        output_directory,
        saved_splits,
        config,
    )

    executed_models = []
    skipped_models = []
    reused_searches = []
    executed_searches = []
    model_results = {}

    print("\n=== REGRESSION TUNED EXPERIMENTS ===")

    print(
        "Requested models:",
        ", ".join(requested),
    )

    print(
        "Canonical split hash:",
        split_hash,
    )

    print(
        "Final test locked: True",
        flush=True,
    )

    for position, model_name in enumerate(
        requested,
        start=1,
    ):

        _validate_tuning_request(
            model_name,
            config,
        )

        print(
            f"\n--- MODEL {position}/{len(requested)}: "
            f"{model_name} ---",
            flush=True,
        )

        if model_name in completed:

            result = deepcopy(
                completed[model_name]
            )

            result["status"] = "skipped"

            result["search_status"] = "reused"

            result["elapsed_seconds"] = None

            skipped_models.append(model_name)

            model_results[model_name] = result

            print(
                f"[{model_name}] SKIPPED: complete compatible "
                "tuned experiment already exists.",
                flush=True,
            )

            _print_tuned_summary(
                model_name,
                result,
            )

            continue

        model_start = perf_counter()

        search = get_or_run_search(
            model_name,
            config,
        )

        if search["status"] == "reused":

            reused_searches.append(model_name)

        else:

            executed_searches.append(model_name)

        searches = _load_search_records(
            output_directory
        )

        results_path = output_directory / "results.csv"

        searches_path = output_directory / "search_results.json"

        previous_results = _read_bytes(results_path)

        previous_searches = _read_bytes(searches_path)

        evaluation = evaluate_tuned_model(
            model_name,
            search["search_result"],
            config,
        )

        if _read_bytes(results_path) != previous_results:
            raise RuntimeError(
                "Evaluation records changed during tuned evaluation."
            )

        if _read_bytes(searches_path) != previous_searches:
            raise RuntimeError(
                "Search checkpoints changed during tuned evaluation."
            )

        current_splits = load_splits(config)

        if current_splits["manifest"]["split_hash"] != split_hash:
            raise RuntimeError(
                "Canonical splits changed during tuned evaluation."
            )

        records = _persist_tuned_evaluation(
            model_name=model_name,
            evaluation=evaluation,
            search_record=search["search_record"],
            existing_records=records,
            existing_searches=searches,
            output_directory=output_directory,
            saved_splits=current_splits,
            config=config,
        )

        result = {
            "records": deepcopy(evaluation["records"]),
            "training_diagnostics": deepcopy(
                evaluation["training_diagnostics"]
            ),
            "search_record": deepcopy(
                search["search_record"]
            ),
            "status": "executed",
            "search_status": search["status"],
            "elapsed_seconds": perf_counter() - model_start,
        }

        model_results[model_name] = result

        executed_models.append(model_name)

        completed[model_name] = result

        print(
            f"[{model_name}] SAVED: complete tuned evidence.",
            flush=True,
        )

        _print_tuned_summary(
            model_name,
            result,
        )

    # Validate final persisted evidence.
    final_records = _load_existing_records(
        output_directory
    )

    final_searches = _load_search_records(
        output_directory
    )

    if final_records != records or final_searches != searches:
        raise RuntimeError(
            "Final persisted evidence does not match expected records."
        )

    _get_completed_baselines(
        final_records,
        output_directory,
        saved_splits,
        config,
    )

    final_completed = _get_completed_tuned(
        final_records,
        final_searches,
        output_directory,
        saved_splits,
        config,
    )

    if not set(requested).issubset(final_completed):
        raise RuntimeError(
            "One or more requested tuned experiments are incomplete."
        )

    for model_name in requested:

        _validate_tuning_request(
            model_name,
            config,
        )

    elapsed = perf_counter() - start

    print("\n=== TUNED EXPERIMENT EXECUTION SUMMARY ===")

    print(
        "Executed models:",
        ", ".join(executed_models) or "None",
    )

    print(
        "Skipped models:",
        ", ".join(skipped_models) or "None",
    )

    print(
        "Executed searches:",
        ", ".join(executed_searches) or "None",
    )

    print(
        "Reused searches for pending evaluations:",
        ", ".join(reused_searches) or "None",
    )

    print(
        "Completed tuned models:",
        f"{len(final_completed)}/{len(SEARCH_METHODS)}",
    )

    print(
        "Total evaluation records:",
        len(final_records),
    )

    print(
        "Total search records:",
        len(final_searches),
    )

    print(
        f"Elapsed execution time: {elapsed:.2f}s"
    )

    print("Final test locked: True")

    return {
        "records": final_records,
        "search_records": final_searches,
        "model_results": model_results,
        "executed_models": executed_models,
        "skipped_models": skipped_models,
        "executed_searches": executed_searches,
        "reused_searches": reused_searches,
        "completed_models": [
            name
            for name in SEARCH_METHODS
            if name in final_completed
        ],
        "output_directory": output_directory,
        "elapsed_seconds": elapsed,
    }


# ============================================================
# Command-line interface
# ============================================================


def main() -> None:
    """Execute explicitly requested tuned regression experiments."""

    parser = argparse.ArgumentParser(
        description=(
            "Execute original-feature regression tuning with "
            "search checkpointing and safe model-level resumption."
        )
    )

    parser.add_argument(
        "--model",
        choices=("all", *SEARCH_METHODS),
        required=True,
        help="Select a regression model or explicitly request all.",
    )

    args = parser.parse_args()

    config = load_config_for_tasks(
        ["regression"]
    )

    requested = (
        None
        if args.model == "all"
        else [args.model]
    )

    run_tuned_experiments(
        config,
        model_names=requested,
    )


if __name__ == "__main__":
    main()
