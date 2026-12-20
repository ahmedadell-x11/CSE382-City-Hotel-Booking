
"""Consolidate verified original-feature regression tuning evidence.

This module creates deterministic reporting summaries from completed
baseline and tuned experiments. It does not fit models, repeat searches,
access final-test features or modify official experimental results.

Run with:
    python -m src.regression.tuning_summary
"""

from __future__ import annotations

import csv
import io
import json
import math

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from src.data.splits import load_splits
from src.utils.config import load_config_for_tasks
from src.regression import tune
from src.regression import tune_experiments as experiments


MODEL_ORDER = (
    "ridge",
    "decision_tree",
    "random_forest",
)


SEARCH_FILENAME = "tuning_search_summary.csv"

CANDIDATE_FILENAME = "tuning_candidate_summary.csv"

RUNTIME_FILENAME = "tuning_runtime_summary.csv"


SEARCH_COLUMNS = (
    "task",
    "model",
    "representation",
    "method",
    "optimization_metric",
    "search_space",
    "possible_combinations",
    "evaluated_candidates",
    "successful_candidates",
    "failed_candidates",
    "coverage_fraction",
    "cv_folds",
    "search_cv_fits",
    "winning_candidate",
    "best_params",
    "best_cv_mae",
    "best_cv_mae_std",
    "baseline_cv_mae",
    "cv_mae_reduction_percent",
    "seed",
    "split_hash",
)


CANDIDATE_COLUMNS = (
    "task",
    "model",
    "representation",
    "method",
    "optimization_metric",
    "candidate_number",
    "parameters",
    "status",
    "failure_reason",
    "mean_cv_mae",
    "std_cv_mae",
    "fold_scores",
    "mean_fold_fit_seconds",
    "rank",
    "is_winner",
    "seed",
    "split_hash",
)


RUNTIME_COLUMNS = (
    "task",
    "model",
    "representation",
    "method",
    "search_candidates",
    "cv_folds",
    "search_cv_fits",
    "winner_cv_fits",
    "winner_full_training_fits",
    "total_tuning_fits",
    "search_wall_seconds",
    "winning_candidate_mean_fold_fit_seconds",
    "baseline_cv_sum_seconds",
    "tuned_cv_sum_seconds",
    "baseline_full_fit_seconds",
    "tuned_full_fit_seconds",
    "full_fit_time_ratio",
    "cv_runtime_definition",
    "training_runtime_definition",
    "seed",
    "split_hash",
)


SUMMARY_SCHEMAS = {
    SEARCH_FILENAME: SEARCH_COLUMNS,
    CANDIDATE_FILENAME: CANDIDATE_COLUMNS,
    RUNTIME_FILENAME: RUNTIME_COLUMNS,
}


def _json_cell(value):

    """Encode structured CSV values as deterministic JSON."""

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _snapshot_files(directory):

    """Record the byte identity of all existing files."""

    directory = Path(directory)

    return {
        path.relative_to(directory).as_posix():
            sha256(path.read_bytes()).hexdigest()

        for path in directory.rglob("*")
        if path.is_file()
    }


def _require_protected_state(config, output_directory):

    """Reject consolidation outside the current experiment stage."""

    if config["evaluation"]["final_test_locked"] is not True:

        raise ValueError(
            "The final test must remain locked."
        )

    if (output_directory / "selection.json").exists():

        raise ValueError(
            "Tuning consolidation must precede selection freeze."
        )

    for pattern in (
        ".search_stage_*",
        ".tuned_stage_*",
        ".baseline_stage_*",
    ):

        if list(output_directory.glob(pattern)):

            raise ValueError(
                "Unresolved experimental staging files exist."
            )


def _records_by_split(result):

    """Extract the three recorded evaluation splits."""

    records = {
        record["evaluation_split"]: record
        for record in result["records"]
    }

    records["train"] = result[
        "training_diagnostics"
    ]["training_result"]

    if set(records) != {
        "train",
        "cv",
        "validation",
    }:

        raise ValueError(
            "Expected train, CV and validation evidence."
        )

    return records


def _finite_nonnegative(value, name):

    """Validate a finite, non-negative numerical measurement."""

    if isinstance(value, bool) or not isinstance(
        value,
        (int, float),
    ):

        raise ValueError(
            f"{name} must be numerical."
        )

    if not math.isfinite(value) or value < 0:

        raise ValueError(
            f"{name} must be finite and non-negative."
        )

    return value


def _percentage_reduction(baseline, tuned):

    """Return a relative reduction, or None for zero baseline."""

    baseline = _finite_nonnegative(
        baseline,
        "baseline metric",
    )

    tuned = _finite_nonnegative(
        tuned,
        "tuned metric",
    )

    if baseline == 0:

        return None

    return (baseline - tuned) / baseline * 100


def _runtime_ratio(baseline, tuned):

    """Return tuned/baseline fitting time."""

    baseline = _finite_nonnegative(
        baseline,
        "baseline fitting time",
    )

    tuned = _finite_nonnegative(
        tuned,
        "tuned fitting time",
    )

    if baseline == 0:

        return None

    return tuned / baseline


def load_verified_evidence(config):

    """Load completed experiments using existing project validators."""

    output = experiments._output_directory(config)

    _require_protected_state(config, output)

    for model in MODEL_ORDER:

        tune._validate_tuning_request(
            model,
            config,
        )

    saved_splits = load_splits(config)

    split_hash = saved_splits["manifest"]["split_hash"]

    records = experiments._load_existing_records(
        output
    )

    searches = experiments._load_search_records(
        output
    )

    if len(records) != len(MODEL_ORDER) * 4:

        raise ValueError(
            "Expected complete original-feature evaluation records."
        )

    if len(searches) != len(MODEL_ORDER):

        raise ValueError(
            "Expected one completed search per regression model."
        )

    if any(
        record["evaluation_split"] == "test"
        for record in records
    ):

        raise ValueError(
            "Final-test evidence is not permitted."
        )

    if any(
        record["representation"] != "original"
        for record in records
    ):

        raise ValueError(
            "Only original-feature evidence is supported."
        )

    if any(
        search["representation"] != "original"
        for search in searches
    ):

        raise ValueError(
            "Only original-feature searches are supported."
        )

    baselines = experiments._get_completed_baselines(
        records,
        output,
        saved_splits,
        config,
    )

    completed = experiments._get_completed_tuned(
        records,
        searches,
        output,
        saved_splits,
        config,
    )

    if set(baselines) != set(MODEL_ORDER):

        raise ValueError(
            "All original-feature baselines must be complete."
        )

    if set(completed) != set(MODEL_ORDER):

        raise ValueError(
            "All original-feature tuned models must be complete."
        )

    search_by_model = {
        search["model"]: search
        for search in searches
    }

    if set(search_by_model) != set(MODEL_ORDER):

        raise ValueError(
            "Unexpected regression search models."
        )

    return {
        "output_directory": output,
        "split_hash": split_hash,
        "seed": config["project"]["random_state"],
        "cv_folds": config["evaluation"]["cv_folds"],
        "records": records,
        "searches": search_by_model,
        "baselines": baselines,
        "completed": completed,
    }


def _rank_candidates(candidates):

    """Assign competition ranks and identify the first best candidate.

    Equal successful scores receive equal ranks. Failed candidates
    receive no rank. Original candidate order breaks winner ties.
    """

    successful = []

    for index, candidate in enumerate(candidates):

        if candidate["status"] == "ok":

            score = _finite_nonnegative(
                candidate["mean_score"],
                "candidate CV MAE",
            )

            successful.append((index, score))

        elif candidate["status"] != "failed":

            raise ValueError(
                "Unexpected candidate status."
            )

    if not successful:

        raise ValueError(
            "A search must have a successful candidate."
        )

    ordered = sorted(
        successful,
        key=lambda item: (item[1], item[0]),
    )

    ranks = {}

    previous_score = None
    previous_rank = None

    for position, (index, score) in enumerate(
        ordered,
        start=1,
    ):

        if score == previous_score:

            rank = previous_rank

        else:

            rank = position

        ranks[index] = rank

        previous_score = score
        previous_rank = rank

    winner_index = ordered[0][0]

    return ranks, winner_index


def build_summary_tables(evidence):

    """Build reporting rows without modifying source evidence."""

    search_rows = []
    candidate_rows = []
    runtime_rows = []

    folds = evidence["cv_folds"]
    seed = evidence["seed"]
    split_hash = evidence["split_hash"]

    for model in MODEL_ORDER:

        search = evidence["searches"][model]

        candidates = search["candidates"]

        baseline_result = evidence["baselines"][model]

        tuned_result = evidence["completed"][model]

        baseline = _records_by_split(
            baseline_result
        )

        tuned = _records_by_split(
            tuned_result
        )

        diagnostics = tuned_result[
            "training_diagnostics"
        ]

        baseline_diagnostics = baseline_result[
            "training_diagnostics"
        ]

        ranks, winner_index = _rank_candidates(
            candidates
        )

        winner = candidates[winner_index]

        if winner["params"] != search["best_params"]:

            raise ValueError(
                f"Search winner parameters disagree: {model}"
            )

        if not math.isclose(
            winner["mean_score"],
            search["best_cv_score"],
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):

            raise ValueError(
                f"Search winner score disagrees: {model}"
            )

        if not math.isclose(
            tuned["cv"]["metrics"]["mae"],
            search["best_cv_score"],
            rel_tol=1e-9,
            abs_tol=1e-8,
        ):

            raise ValueError(
                f"Tuned CV evidence disagrees: {model}"
            )

        possible = math.prod(
            len(values)
            for values in search["search_space"].values()
        )

        evaluated = len(candidates)

        successful = len(ranks)

        failed = evaluated - successful

        if not 0 < evaluated <= possible:

            raise ValueError(
                f"Invalid search coverage: {model}"
            )

        search_fits = evaluated * folds

        common = {
            "task": "regression",
            "model": model,
            "representation": "original",
            "method": search["method"],
            "seed": seed,
            "split_hash": split_hash,
        }

        baseline_mae = baseline["cv"]["metrics"]["mae"]

        tuned_mae = tuned["cv"]["metrics"]["mae"]

        search_rows.append({

            **common,

            "optimization_metric":
                search["optimization_metric"],

            "search_space":
                _json_cell(search["search_space"]),

            "possible_combinations": possible,

            "evaluated_candidates": evaluated,

            "successful_candidates": successful,

            "failed_candidates": failed,

            "coverage_fraction":
                evaluated / possible,

            "cv_folds": folds,

            "search_cv_fits": search_fits,

            "winning_candidate": winner_index + 1,

            "best_params":
                _json_cell(search["best_params"]),

            "best_cv_mae":
                search["best_cv_score"],

            "best_cv_mae_std":
                winner["std_score"],

            "baseline_cv_mae": baseline_mae,

            "cv_mae_reduction_percent":
                _percentage_reduction(
                    baseline_mae,
                    tuned_mae,
                ),
        })

        for index, candidate in enumerate(candidates):

            candidate_rows.append({

                **common,

                "optimization_metric":
                    search["optimization_metric"],

                "candidate_number": index + 1,

                "parameters":
                    _json_cell(candidate["params"]),

                "status": candidate["status"],

                "failure_reason": candidate["reason"],

                "mean_cv_mae": candidate["mean_score"],

                "std_cv_mae": candidate["std_score"],

                "fold_scores":
                    _json_cell(candidate["fold_scores"]),

                "mean_fold_fit_seconds":
                    candidate["fit_seconds"],

                "rank": ranks.get(index),

                "is_winner":
                    index == winner_index,
            })

        for diagnostic in (
            baseline_diagnostics,
            diagnostics,
        ):

            if diagnostic["cv_runtime_definition"] != (
                "sum_of_fold_fit_seconds"
            ):

                raise ValueError(
                    "Unexpected CV runtime definition."
                )

            if diagnostic["training_runtime_definition"] != (
                "full_pipeline_fit_seconds"
            ):

                raise ValueError(
                    "Unexpected full-fit runtime definition."
                )

        baseline_full = baseline["train"]["training_time"]

        tuned_full = tuned["train"]["training_time"]

        runtime_rows.append({

            **common,

            "search_candidates": evaluated,

            "cv_folds": folds,

            "search_cv_fits": search_fits,

            "winner_cv_fits": folds,

            "winner_full_training_fits": 1,

            "total_tuning_fits":
                search_fits + folds + 1,

            "search_wall_seconds":
                search["fit_seconds"],

            "winning_candidate_mean_fold_fit_seconds":
                winner["fit_seconds"],

            "baseline_cv_sum_seconds":
                baseline["cv"]["training_time"],

            "tuned_cv_sum_seconds":
                tuned["cv"]["training_time"],

            "baseline_full_fit_seconds":
                baseline_full,

            "tuned_full_fit_seconds":
                tuned_full,

            "full_fit_time_ratio":
                _runtime_ratio(
                    baseline_full,
                    tuned_full,
                ),

            "cv_runtime_definition":
                diagnostics["cv_runtime_definition"],

            "training_runtime_definition":
                diagnostics["training_runtime_definition"],
        })

    return {
        SEARCH_FILENAME: search_rows,
        CANDIDATE_FILENAME: candidate_rows,
        RUNTIME_FILENAME: runtime_rows,
    }


def render_csv(columns, rows):

    """Render deterministic UTF-8 CSV content."""

    buffer = io.StringIO(newline="")

    writer = csv.DictWriter(
        buffer,
        fieldnames=columns,
        lineterminator="\n",
        extrasaction="raise",
    )

    writer.writeheader()

    for row in rows:

        if set(row) != set(columns):

            raise ValueError(
                "Summary row does not match its schema."
            )

        for value in row.values():

            if isinstance(value, float):

                if not math.isfinite(value):

                    raise ValueError(
                        "Non-finite summary value."
                    )

        writer.writerow(row)

    return buffer.getvalue().encode("utf-8")


def write_summary_tables(output_directory, tables):

    """Publish deterministic summaries without overwriting evidence.

    Existing identical summaries are retained. Conflicting summaries
    are rejected rather than silently replaced.

    Intended for single-writer project execution.
    """

    output = Path(output_directory)

    if not output.is_dir():

        raise ValueError(
            "Regression output directory does not exist."
        )

    if set(tables) != set(SUMMARY_SCHEMAS):

        raise ValueError(
            "Unexpected summary table names."
        )

    rendered = {}

    for filename, columns in SUMMARY_SCHEMAS.items():

        rendered[filename] = render_csv(
            columns,
            tables[filename],
        )

    # Validate every destination before creating any file.

    for filename, content in rendered.items():

        destination = output / filename

        if destination.exists():

            if not destination.is_file():

                raise ValueError(
                    f"Invalid summary destination: {filename}"
                )

            if destination.read_bytes() != content:

                raise ValueError(
                    f"Conflicting existing summary: {filename}"
                )

    created = []
    reused = []

    try:

        for filename, content in rendered.items():

            destination = output / filename

            if destination.exists():

                reused.append(filename)

                continue

            with destination.open("xb") as file:

                created.append(filename)

                file.write(content)

            if destination.read_bytes() != content:

                raise IOError(
                    f"Summary read-back failed: {filename}"
                )

    except BaseException:

        for filename in reversed(created):

            (output / filename).unlink(
                missing_ok=True
            )

        raise

    return {
        "created_files": created,
        "reused_files": reused,
    }


def run_tuning_summary(config):

    """Validate, consolidate and publish official reporting summaries."""

    original_config = deepcopy(config)

    output = experiments._output_directory(config)

    before = _snapshot_files(output)

    evidence = load_verified_evidence(config)

    tables = build_summary_tables(evidence)

    if config != original_config:

        raise RuntimeError(
            "Configuration changed during consolidation."
        )

    if _snapshot_files(output) != before:

        raise RuntimeError(
            "Experimental evidence changed during consolidation."
        )

    _require_protected_state(config, output)

    publication = write_summary_tables(
        output,
        tables,
    )

    after = _snapshot_files(output)

    for filename, checksum in before.items():

        if after.get(filename) != checksum:

            raise RuntimeError(
                f"Existing evidence changed: {filename}"
            )

    if set(after) - set(before) != set(
        publication["created_files"]
    ):

        raise RuntimeError(
            "Unexpected output files created."
        )

    if config != original_config:

        raise RuntimeError(
            "Configuration changed."
        )

    _require_protected_state(config, output)

    return {
        "tables": tables,
        "output_directory": output,
        "split_hash": evidence["split_hash"],
        "created_files": publication["created_files"],
        "reused_files": publication["reused_files"],
        "total_candidates":
            len(tables[CANDIDATE_FILENAME]),
        "total_search_fits":
            sum(
                row["search_cv_fits"]
                for row in tables[RUNTIME_FILENAME]
            ),
        "total_tuning_fits":
            sum(
                row["total_tuning_fits"]
                for row in tables[RUNTIME_FILENAME]
            ),
        "total_search_wall_seconds":
            sum(
                row["search_wall_seconds"]
                for row in tables[RUNTIME_FILENAME]
            ),
    }


def main():

    """Run the original-feature tuning summary command."""

    config = load_config_for_tasks(
        ["regression"]
    )

    result = run_tuning_summary(config)

    print("=== REGRESSION TUNING CONSOLIDATION ===")

    print("Canonical split hash:", result["split_hash"])

    for filename, rows in result["tables"].items():

        print(f"\n{filename}: {len(rows)} rows")

    print("\nCreated summaries:")

    for filename in result["created_files"]:

        print(" ", filename)

    print("\nReused identical summaries:")

    for filename in result["reused_files"]:

        print(" ", filename)

    print("\n=== WORKLOAD SUMMARY ===")

    print(
        "Search candidates:",
        result["total_candidates"],
    )

    print(
        "Search CV fits:",
        result["total_search_fits"],
    )

    print(
        "Total tuning pipeline fits:",
        result["total_tuning_fits"],
    )

    print(
        "Total search wall-clock seconds:",
        f"{result['total_search_wall_seconds']:.10f}",
    )

    print(
        "Total search wall-clock minutes:",
        f"{result['total_search_wall_seconds']/60:.10f}",
    )

    print("\nExisting experimental evidence preserved.")
    print("Final test locked: True")
    print("No model training performed.")
    print("REGRESSION TUNING CONSOLIDATION: PASS")


if __name__ == "__main__":

    main()
