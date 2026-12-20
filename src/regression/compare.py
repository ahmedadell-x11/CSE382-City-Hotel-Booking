
"""Compare verified baseline and tuned regression experiments."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math

from copy import deepcopy
from pathlib import Path
from typing import Any

from src.utils.config import load_config_for_tasks
from src.regression import tuning_summary as evidence_utils


# ============================================================
# 1. Constants and output schemas
# ============================================================

MODEL_ORDER = ("ridge", "decision_tree", "random_forest")

CONFIGURATION_ORDER = ("baseline", "tuned")

SPLIT_ORDER = ("train", "cv", "validation")

ERROR_METRICS = ("mae", "mse", "rmse")

METRICS = (*ERROR_METRICS, "r2")

PERFORMANCE_FILENAME = "model_performance_summary.csv"

COMPARISON_FILENAME = "baseline_tuned_comparison.csv"

GENERALIZATION_FILENAME = "generalization_summary.csv"

RANKING_FILENAME = "validation_ranking.csv"


PERFORMANCE_COLUMNS = (
    "task",
    "model",
    "configuration",
    "representation",
    "evaluation_split",
    "mae",
    "mse",
    "rmse",
    "r2",
    "training_time_seconds",
    "runtime_definition",
    "preprocessing",
    "parameters",
    "seed",
    "split_hash",
)


COMPARISON_COLUMNS = (
    "task",
    "model",
    "representation",
    "evaluation_split",
    "baseline_mae",
    "tuned_mae",
    "mae_absolute_improvement",
    "mae_percent_improvement",
    "baseline_mse",
    "tuned_mse",
    "mse_absolute_improvement",
    "mse_percent_improvement",
    "baseline_rmse",
    "tuned_rmse",
    "rmse_absolute_improvement",
    "rmse_percent_improvement",
    "baseline_r2",
    "tuned_r2",
    "r2_gain",
    "baseline_training_time_seconds",
    "tuned_training_time_seconds",
    "training_time_ratio",
    "runtime_definition",
    "seed",
    "split_hash",
)


GENERALIZATION_COLUMNS = (
    "task",
    "model",
    "configuration",
    "representation",
    "train_mae",
    "cv_mae",
    "validation_mae",
    "cv_train_mae_gap",
    "validation_train_mae_gap",
    "train_mse",
    "cv_mse",
    "validation_mse",
    "cv_train_mse_gap",
    "validation_train_mse_gap",
    "train_rmse",
    "cv_rmse",
    "validation_rmse",
    "cv_train_rmse_gap",
    "validation_train_rmse_gap",
    "train_r2",
    "cv_r2",
    "validation_r2",
    "train_cv_r2_gap",
    "train_validation_r2_gap",
    "seed",
    "split_hash",
)


RANKING_COLUMNS = (
    "task",
    "rank",
    "model",
    "configuration",
    "representation",
    "validation_mae",
    "validation_mse",
    "validation_rmse",
    "validation_r2",
    "cv_mae",
    "full_fit_seconds",
    "ranking_metric",
    "ranking_scope",
    "selection_frozen",
    "seed",
    "split_hash",
)


COMPARISON_SCHEMAS = {
    PERFORMANCE_FILENAME: PERFORMANCE_COLUMNS,
    COMPARISON_FILENAME: COMPARISON_COLUMNS,
    GENERALIZATION_FILENAME: GENERALIZATION_COLUMNS,
    RANKING_FILENAME: RANKING_COLUMNS,
}


EXPECTED_ROWS = {
    PERFORMANCE_FILENAME: 18,
    COMPARISON_FILENAME: 9,
    GENERALIZATION_FILENAME: 6,
    RANKING_FILENAME: 6,
}


# ============================================================
# 2. Numeric validation and calculations
# ============================================================

def _finite_number(
    value: Any,
    field: str,
    *,
    nonnegative: bool = False,
) -> float:
    """Validate and return a finite numeric value."""

    if isinstance(value, bool):
        raise ValueError(f"{field} must not be boolean.")

    if not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric.")

    result = float(value)

    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite.")

    if nonnegative and result < 0:
        raise ValueError(f"{field} must be nonnegative.")

    return result


def error_improvement(
    baseline: float,
    tuned: float,
) -> tuple[float, float | None]:
    """Return absolute and percentage error reduction."""

    baseline = _finite_number(
        baseline, "baseline error", nonnegative=True
    )

    tuned = _finite_number(
        tuned, "tuned error", nonnegative=True
    )

    absolute = baseline - tuned

    percentage = (
        None
        if baseline == 0
        else absolute / baseline * 100
    )

    return absolute, percentage


def r2_gain(baseline: float, tuned: float) -> float:
    """Return the absolute increase in R-squared."""

    baseline = _finite_number(baseline, "baseline R2")
    tuned = _finite_number(tuned, "tuned R2")

    return tuned - baseline


def runtime_ratio(
    baseline: float,
    tuned: float,
) -> float | None:
    """Return tuned runtime divided by baseline runtime."""

    baseline = _finite_number(
        baseline, "baseline runtime", nonnegative=True
    )

    tuned = _finite_number(
        tuned, "tuned runtime", nonnegative=True
    )

    return None if baseline == 0 else tuned / baseline


def _runtime_definition(split: str) -> str:
    """Describe the recorded runtime without double counting."""

    if split == "cv":
        return "sum_of_cross_validation_fold_fit_times"

    if split in ("train", "validation"):
        return "same_full_training_fit_time"

    raise ValueError(f"Unsupported evaluation split: {split}")


# ============================================================
# 3. Normalize verified experimental records
# ============================================================

def _normalize_record(
    record: dict,
    *,
    model: str,
    configuration: str,
    split: str,
    seed: int,
    split_hash: str,
) -> dict:
    """Convert one verified source record into a table row."""

    required_identity = {
        "task": "regression",
        "model": model,
        "configuration": configuration,
        "representation": "original",
        "evaluation_split": split,
        "seed": seed,
        "split_hash": split_hash,
    }

    for key, expected in required_identity.items():

        if record.get(key) != expected:
            raise ValueError(
                f"Invalid {key} for "
                f"{model}/{configuration}/{split}: "
                f"expected {expected!r}, "
                f"received {record.get(key)!r}"
            )

    metrics = record.get("metrics")

    if not isinstance(metrics, dict):
        raise ValueError("Missing or invalid metrics.")

    row = {
        **required_identity,
        "training_time_seconds": _finite_number(
            record.get("training_time"),
            "training_time",
            nonnegative=True,
        ),
        "runtime_definition": _runtime_definition(split),
        "preprocessing": deepcopy(record["preprocessing"]),
        "parameters": deepcopy(record["parameters"]),
    }

    for metric in METRICS:
        row[metric] = _finite_number(
            metrics.get(metric),
            metric,
            nonnegative=metric in ERROR_METRICS,
        )

    return row


def build_performance_rows(evidence: dict) -> list[dict]:
    """Build the 18 verified performance records."""

    rows = []

    collections = {
        "baseline": evidence["baselines"],
        "tuned": evidence["completed"],
    }

    seed = evidence["seed"]
    split_hash = evidence["split_hash"]

    for configuration, collection in collections.items():

        if set(collection) != set(MODEL_ORDER):
            raise ValueError(
                f"Incomplete {configuration} configurations."
            )

    for model in MODEL_ORDER:

        for configuration in CONFIGURATION_ORDER:

            result = collections[configuration][model]

            records = evidence_utils._records_by_split(result)

            if set(records) != set(SPLIT_ORDER):
                raise ValueError(
                    f"Unexpected splits for "
                    f"{model}/{configuration}."
                )

            normalized = {}

            for split in SPLIT_ORDER:

                row = _normalize_record(
                    records[split],
                    model=model,
                    configuration=configuration,
                    split=split,
                    seed=seed,
                    split_hash=split_hash,
                )

                normalized[split] = row
                rows.append(row)

            reference = normalized["train"]

            for split in ("cv", "validation"):

                for key in ("parameters", "preprocessing"):

                    if normalized[split][key] != reference[key]:
                        raise ValueError(
                            f"Inconsistent {key} for "
                            f"{model}/{configuration}."
                        )

            if (
                normalized["train"]["training_time_seconds"]
                != normalized["validation"]["training_time_seconds"]
            ):
                raise ValueError(
                    "Training and validation must reference "
                    "the same full-training fit."
                )

    return rows


# ============================================================
# 4. Index and validate performance rows
# ============================================================

def _performance_index(rows: list[dict]) -> dict:
    """Index records by model, configuration and split."""

    index = {}

    for row in rows:

        key = (
            row["model"],
            row["configuration"],
            row["evaluation_split"],
        )

        if key in index:
            raise ValueError(f"Duplicate performance record: {key}")

        index[key] = row

    expected = {
        (model, configuration, split)
        for model in MODEL_ORDER
        for configuration in CONFIGURATION_ORDER
        for split in SPLIT_ORDER
    }

    if set(index) != expected:
        raise ValueError(
            "Performance records are incomplete or unexpected."
        )

    identities = {
        (
            row["task"],
            row["representation"],
            row["seed"],
            row["split_hash"],
        )
        for row in rows
    }

    if len(identities) != 1:
        raise ValueError("Inconsistent experiment identities.")

    return index


def _common_fields(row: dict) -> dict:
    """Return shared experimental identity fields."""

    return {
        "task": row["task"],
        "model": row["model"],
        "representation": row["representation"],
        "seed": row["seed"],
        "split_hash": row["split_hash"],
    }


# ============================================================
# 5. Baseline versus tuned comparisons
# ============================================================

def build_comparison_rows(rows: list[dict]) -> list[dict]:
    """Build nine paired baseline-versus-tuned comparisons."""

    index = _performance_index(rows)

    comparisons = []

    for model in MODEL_ORDER:

        for split in SPLIT_ORDER:

            baseline = index[(model, "baseline", split)]
            tuned = index[(model, "tuned", split)]

            if baseline["preprocessing"] != tuned["preprocessing"]:
                raise ValueError(
                    f"Preprocessing differs for {model}/{split}."
                )

            row = {
                **_common_fields(baseline),
                "evaluation_split": split,
                "runtime_definition": _runtime_definition(split),
            }

            for metric in ERROR_METRICS:

                baseline_value = baseline[metric]
                tuned_value = tuned[metric]

                absolute, percentage = error_improvement(
                    baseline_value,
                    tuned_value,
                )

                row[f"baseline_{metric}"] = baseline_value
                row[f"tuned_{metric}"] = tuned_value

                row[
                    f"{metric}_absolute_improvement"
                ] = absolute

                row[
                    f"{metric}_percent_improvement"
                ] = percentage

            row["baseline_r2"] = baseline["r2"]
            row["tuned_r2"] = tuned["r2"]

            row["r2_gain"] = r2_gain(
                baseline["r2"],
                tuned["r2"],
            )

            baseline_time = baseline["training_time_seconds"]

            tuned_time = tuned["training_time_seconds"]

            row[
                "baseline_training_time_seconds"
            ] = baseline_time

            row[
                "tuned_training_time_seconds"
            ] = tuned_time

            row["training_time_ratio"] = runtime_ratio(
                baseline_time,
                tuned_time,
            )

            comparisons.append(row)

    return comparisons


# ============================================================
# 6. Generalization analysis
# ============================================================

def build_generalization_rows(rows: list[dict]) -> list[dict]:
    """Build six train/CV/validation generalization summaries."""

    index = _performance_index(rows)

    summaries = []

    for model in MODEL_ORDER:

        for configuration in CONFIGURATION_ORDER:

            train = index[(model, configuration, "train")]
            cv = index[(model, configuration, "cv")]

            validation = index[
                (model, configuration, "validation")
            ]

            row = {
                **_common_fields(train),
                "configuration": configuration,
            }

            for metric in METRICS:

                row[f"train_{metric}"] = train[metric]
                row[f"cv_{metric}"] = cv[metric]
                row[f"validation_{metric}"] = validation[metric]

            for metric in ERROR_METRICS:

                row[f"cv_train_{metric}_gap"] = (
                    cv[metric] - train[metric]
                )

                row[f"validation_train_{metric}_gap"] = (
                    validation[metric] - train[metric]
                )

            row["train_cv_r2_gap"] = (
                train["r2"] - cv["r2"]
            )

            row["train_validation_r2_gap"] = (
                train["r2"] - validation["r2"]
            )

            summaries.append(row)

    return summaries


# ============================================================
# 7. Preliminary validation ranking
# ============================================================

def build_ranking_rows(rows: list[dict]) -> list[dict]:
    """Rank original configurations using validation MAE only."""

    index = _performance_index(rows)

    validation_rows = [
        index[(model, configuration, "validation")]
        for model in MODEL_ORDER
        for configuration in CONFIGURATION_ORDER
    ]

    ordered = sorted(
        validation_rows,
        key=lambda row: (
            row["mae"],
            MODEL_ORDER.index(row["model"]),
            CONFIGURATION_ORDER.index(row["configuration"]),
        ),
    )

    rankings = []

    previous_mae = None
    current_rank = 0

    for position, validation in enumerate(ordered, start=1):

        mae = validation["mae"]

        if previous_mae is None or mae != previous_mae:
            current_rank = position

        model = validation["model"]
        configuration = validation["configuration"]

        cv = index[(model, configuration, "cv")]

        row = {
            **_common_fields(validation),
            "rank": current_rank,
            "configuration": configuration,
            "validation_mae": mae,
            "validation_mse": validation["mse"],
            "validation_rmse": validation["rmse"],
            "validation_r2": validation["r2"],
            "cv_mae": cv["mae"],
            "full_fit_seconds": (
                validation["training_time_seconds"]
            ),
            "ranking_metric": "validation_mae",
            "ranking_scope": (
                "original_representation_development_only"
            ),
            "selection_frozen": False,
        }

        rankings.append(row)

        previous_mae = mae

    return rankings


# ============================================================
# 8. Build all comparison tables
# ============================================================

def build_comparison_tables(evidence: dict) -> dict:
    """Build all four tables without modifying source evidence."""

    performance = build_performance_rows(evidence)

    tables = {
        PERFORMANCE_FILENAME: performance,
        COMPARISON_FILENAME: build_comparison_rows(performance),
        GENERALIZATION_FILENAME: build_generalization_rows(
            performance
        ),
        RANKING_FILENAME: build_ranking_rows(performance),
    }

    for filename, rows in tables.items():

        if len(rows) != EXPECTED_ROWS[filename]:
            raise ValueError(
                f"Unexpected row count for {filename}."
            )

    return tables


# ============================================================
# 9. Deterministic CSV serialization
# ============================================================

def _csv_cell(value: Any) -> Any:
    """Convert values into deterministic CSV-compatible cells."""

    if value is None:
        return ""

    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, float):

        if not math.isfinite(value):
            raise ValueError("Non-finite CSV value.")

        return repr(value)

    if isinstance(value, (dict, list, tuple)):

        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    if isinstance(value, (int, str)):
        return value

    raise TypeError(
        f"Unsupported CSV value type: {type(value).__name__}"
    )


def render_csv(
    rows: list[dict],
    columns: tuple,
) -> bytes:
    """Render deterministic UTF-8 CSV content using LF endings."""

    stream = io.StringIO(newline="")

    writer = csv.DictWriter(
        stream,
        fieldnames=columns,
        lineterminator="\n",
        extrasaction="raise",
    )

    writer.writeheader()

    for row in rows:

        if set(row) != set(columns):
            raise ValueError("CSV row does not match its schema.")

        writer.writerow({
            column: _csv_cell(row[column])
            for column in columns
        })

    return stream.getvalue().encode("utf-8")


# ============================================================
# 10. Safe and repeatable publication
# ============================================================

def write_comparison_tables(
    tables: dict,
    output_directory: Path,
) -> dict:
    """Publish missing tables and reuse identical existing tables."""

    output_directory = Path(output_directory)

    if not output_directory.is_dir():
        raise ValueError("Regression output directory is missing.")

    if set(tables) != set(COMPARISON_SCHEMAS):
        raise ValueError("Invalid comparison table collection.")

    rendered = {}

    # Render and validate every table before writing anything.

    for filename, columns in COMPARISON_SCHEMAS.items():

        if len(tables[filename]) != EXPECTED_ROWS[filename]:
            raise ValueError(
                f"Invalid row count for {filename}."
            )

        rendered[filename] = render_csv(
            tables[filename],
            columns,
        )

    created = []
    reused = []
    missing = []

    # Reject conflicting files before publication begins.

    for filename, content in rendered.items():

        path = output_directory / filename

        if path.is_symlink():
            raise RuntimeError(
                f"Unexpected symbolic link: {path}"
            )

        if path.exists():

            if not path.is_file():
                raise RuntimeError(
                    f"Invalid output destination: {path}"
                )

            if path.read_bytes() != content:
                raise RuntimeError(
                    f"Conflicting existing comparison file: {path}"
                )

            reused.append(filename)

        else:
            missing.append(filename)

    # Exclusive creation prevents accidental overwriting.

    try:

        for filename in missing:

            path = output_directory / filename

            with path.open("xb") as stream:

                created.append(filename)

                stream.write(rendered[filename])

            if path.read_bytes() != rendered[filename]:
                raise RuntimeError(
                    f"Publication verification failed: {path}"
                )

    except BaseException:

        for filename in reversed(created):

            (output_directory / filename).unlink(
                missing_ok=True
            )

        raise

    return {
        "created_files": created,
        "reused_files": reused,
    }


# ============================================================
# 11. Main comparison workflow
# ============================================================

def run_comparison(config: dict) -> dict:
    """Run verified comparison without training or final testing."""

    original_config = deepcopy(config)

    evidence = evidence_utils.load_verified_evidence(config)

    output_directory = Path(evidence["output_directory"])

    before = evidence_utils._snapshot_files(output_directory)

    tables = build_comparison_tables(evidence)

    if config != original_config:
        raise RuntimeError("Configuration was modified.")

    if evidence_utils._snapshot_files(output_directory) != before:
        raise RuntimeError(
            "Source outputs changed during comparison."
        )

    publication = None

    try:

        publication = write_comparison_tables(
            tables,
            output_directory,
        )

        after = evidence_utils._snapshot_files(
            output_directory
        )

        for filename, checksum in before.items():

            if after.get(filename) != checksum:
                raise RuntimeError(
                    f"Historical output changed: {filename}"
                )

        expected_files = set(before) | set(
            COMPARISON_SCHEMAS
        )

        if set(after) != expected_files:
            raise RuntimeError(
                "Unexpected changes to regression output files."
            )

        if config != original_config:
            raise RuntimeError("Configuration was modified.")

        if config["evaluation"]["final_test_locked"] is not True:
            raise RuntimeError("Final-test lock is not active.")

        if (output_directory / "selection.json").exists():
            raise RuntimeError("Unexpected selection freeze.")

    except BaseException:

        if publication is not None:

            for filename in publication["created_files"]:

                (output_directory / filename).unlink(
                    missing_ok=True
                )

        raise

    return {
        "tables": tables,
        "output_directory": output_directory,
        "split_hash": evidence["split_hash"],
        "created_files": publication["created_files"],
        "reused_files": publication["reused_files"],
        "total_rows": sum(
            len(rows) for rows in tables.values()
        ),
    }


# ============================================================
# 12. Command-line interface
# ============================================================

def main() -> None:
    """Run the original-representation comparison workflow."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare verified baseline and tuned "
            "regression experiments."
        )
    )

    parser.parse_args()

    config = load_config_for_tasks(["regression"])

    result = run_comparison(config)

    print("=== REGRESSION COMPARISON ===")

    print(f"Output directory: {result['output_directory']}")

    print(f"Split hash: {result['split_hash']}")

    for filename, rows in result["tables"].items():

        print(f"{filename}: {len(rows)} rows")

    print(f"Created files: {len(result['created_files'])}")

    print(f"Reused files: {len(result['reused_files'])}")

    print(f"Total comparison rows: {result['total_rows']}")

    print("\n=== PRELIMINARY VALIDATION RANKING ===")

    for row in result["tables"][RANKING_FILENAME]:

        print(
            f"{row['rank']}. "
            f"{row['model']} / "
            f"{row['configuration']} — "
            f"MAE={row['validation_mae']:.6f}"
        )

    print("\nFinal model selection: NOT FROZEN")

    print("Final test: LOCKED")


if __name__ == "__main__":
    main()
