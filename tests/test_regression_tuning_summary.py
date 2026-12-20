
"""Tests for original-feature regression tuning consolidation."""

import csv
import io
import json
import math

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from src.regression import tuning_summary as summary


# ============================================================
# Fixtures
# ============================================================


def make_candidate(
    score,
    parameter,
    *,
    status="ok",
    fit_seconds=0.5,
):

    return {
        "params": {"parameter": parameter},
        "mean_score": score,
        "std_score": 0.0 if status == "ok" else None,
        "fold_scores": [score] * 5 if status == "ok" else [],
        "fit_seconds": fit_seconds,
        "status": status,
        "reason": None if status == "ok" else "Synthetic failure",
    }


def make_evaluation(
    cv_mae,
    *,
    cv_seconds=5.0,
    full_seconds=2.0,
):

    return {
        "records": [
            {
                "evaluation_split": "cv",
                "metrics": {"mae": cv_mae},
                "training_time": cv_seconds,
            },
            {
                "evaluation_split": "validation",
                "metrics": {"mae": cv_mae},
                "training_time": full_seconds,
            },
        ],
        "training_diagnostics": {
            "cv_runtime_definition":
                "sum_of_fold_fit_seconds",
            "training_runtime_definition":
                "full_pipeline_fit_seconds",
            "training_result": {
                "evaluation_split": "train",
                "metrics": {"mae": cv_mae},
                "training_time": full_seconds,
            },
        },
    }


@pytest.fixture
def evidence(tmp_path):

    """Synthetic evidence for testing without model fitting."""

    result = {
        "output_directory": tmp_path,
        "split_hash": "a" * 64,
        "seed": 42,
        "cv_folds": 5,
        "records": [],
        "searches": {},
        "baselines": {},
        "completed": {},
    }

    for model in summary.MODEL_ORDER:

        candidates = [
            make_candidate(12.0, 1),
            make_candidate(10.0, 2),
            make_candidate(10.0, 3),
            make_candidate(
                None,
                4,
                status="failed",
            ),
        ]

        result["searches"][model] = {
            "model": model,
            "representation": "original",
            "method": "grid",
            "optimization_metric": "mae",
            "search_space": {
                "parameter": [1, 2, 3, 4, 5, 6],
            },
            "best_params": {"parameter": 2},
            "best_cv_score": 10.0,
            "fit_seconds": 8.0,
            "candidates": candidates,
        }

        result["baselines"][model] = make_evaluation(
            12.0,
            cv_seconds=6.0,
            full_seconds=2.0,
        )

        result["completed"][model] = make_evaluation(
            10.0,
            cv_seconds=7.0,
            full_seconds=3.0,
        )

    return result


@pytest.fixture
def tables(evidence):

    return summary.build_summary_tables(evidence)


@pytest.fixture
def config():

    return {
        "evaluation": {
            "final_test_locked": True,
            "cv_folds": 5,
        },
        "project": {
            "random_state": 42,
        },
    }


# ============================================================
# Candidate ranking
# ============================================================


def test_candidate_ranking():

    candidates = [
        make_candidate(12.0, 1),
        make_candidate(10.0, 2),
        make_candidate(11.0, 3),
    ]

    ranks, winner = summary._rank_candidates(candidates)

    assert ranks == {0: 3, 1: 1, 2: 2}
    assert winner == 1


def test_candidate_ties_use_competition_ranking():

    candidates = [
        make_candidate(10.0, 1),
        make_candidate(10.0, 2),
        make_candidate(12.0, 3),
    ]

    ranks, winner = summary._rank_candidates(candidates)

    assert ranks == {0: 1, 1: 1, 2: 3}
    assert winner == 0


def test_failed_candidates_have_no_rank():

    candidates = [
        make_candidate(None, 1, status="failed"),
        make_candidate(10.0, 2),
    ]

    ranks, winner = summary._rank_candidates(candidates)

    assert ranks == {1: 1}
    assert winner == 1


def test_all_failed_candidates_rejected():

    candidates = [
        make_candidate(None, 1, status="failed"),
    ]

    with pytest.raises(ValueError, match="successful candidate"):

        summary._rank_candidates(candidates)


def test_empty_candidate_list_rejected():

    with pytest.raises(ValueError, match="successful candidate"):

        summary._rank_candidates([])


def test_unknown_candidate_status_rejected():

    candidates = [
        make_candidate(10.0, 1, status="unknown"),
    ]

    with pytest.raises(ValueError, match="Unexpected candidate status"):

        summary._rank_candidates(candidates)


@pytest.mark.parametrize(
    "score",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "10",
        None,
    ],
)
def test_invalid_successful_candidate_score_rejected(score):

    candidates = [
        make_candidate(score, 1),
    ]

    with pytest.raises(ValueError):

        summary._rank_candidates(candidates)


# ============================================================
# Numerical calculations
# ============================================================


def test_percentage_reduction():

    assert summary._percentage_reduction(
        20.0,
        15.0,
    ) == pytest.approx(25.0)


def test_negative_percentage_reduction():

    assert summary._percentage_reduction(
        10.0,
        12.0,
    ) == pytest.approx(-20.0)


def test_identical_metric_reduction():

    assert summary._percentage_reduction(
        10.0,
        10.0,
    ) == 0.0


def test_zero_baseline_reduction():

    assert summary._percentage_reduction(
        0.0,
        0.0,
    ) is None


def test_runtime_ratio():

    assert summary._runtime_ratio(
        2.0,
        3.0,
    ) == pytest.approx(1.5)


def test_zero_baseline_runtime():

    assert summary._runtime_ratio(
        0.0,
        1.0,
    ) is None


@pytest.mark.parametrize(
    "value",
    [
        -1.0,
        float("nan"),
        float("inf"),
        True,
        "2",
        None,
    ],
)
def test_invalid_runtime_rejected(value):

    with pytest.raises(ValueError):

        summary._runtime_ratio(value, 1.0)


# ============================================================
# Summary construction
# ============================================================


def test_table_names_and_row_counts(tables):

    assert set(tables) == set(summary.SUMMARY_SCHEMAS)

    assert len(tables[summary.SEARCH_FILENAME]) == 3
    assert len(tables[summary.CANDIDATE_FILENAME]) == 12
    assert len(tables[summary.RUNTIME_FILENAME]) == 3


def test_summary_row_schemas(tables):

    for filename, rows in tables.items():

        expected = set(summary.SUMMARY_SCHEMAS[filename])

        for row in rows:

            assert set(row) == expected


def test_search_summary_values(tables):

    for row in tables[summary.SEARCH_FILENAME]:

        assert row["possible_combinations"] == 6
        assert row["evaluated_candidates"] == 4
        assert row["successful_candidates"] == 3
        assert row["failed_candidates"] == 1

        assert row["coverage_fraction"] == pytest.approx(
            4 / 6
        )

        assert row["winning_candidate"] == 2
        assert row["best_cv_mae"] == 10.0
        assert row["baseline_cv_mae"] == 12.0

        assert row["cv_mae_reduction_percent"] == pytest.approx(
            100 / 6
        )

        assert json.loads(row["best_params"]) == {
            "parameter": 2
        }


def test_candidate_summary_preserves_order(tables):

    rows = tables[summary.CANDIDATE_FILENAME]

    for model in summary.MODEL_ORDER:

        candidates = [
            row
            for row in rows
            if row["model"] == model
        ]

        assert [
            row["candidate_number"]
            for row in candidates
        ] == [1, 2, 3, 4]

        assert [
            row["rank"]
            for row in candidates
        ] == [3, 1, 1, None]

        assert [
            row["is_winner"]
            for row in candidates
        ] == [False, True, False, False]


def test_failed_candidate_summary_fields(tables):

    failed = [
        row
        for row in tables[summary.CANDIDATE_FILENAME]
        if row["status"] == "failed"
    ]

    assert len(failed) == 3

    for row in failed:

        assert row["rank"] is None
        assert row["mean_cv_mae"] is None
        assert row["std_cv_mae"] is None
        assert row["is_winner"] is False

        assert row["failure_reason"] == "Synthetic failure"

        assert json.loads(row["fold_scores"]) == []


def test_runtime_summary_values(tables):

    for row in tables[summary.RUNTIME_FILENAME]:

        assert row["search_candidates"] == 4
        assert row["search_cv_fits"] == 20
        assert row["winner_cv_fits"] == 5
        assert row["winner_full_training_fits"] == 1
        assert row["total_tuning_fits"] == 26

        assert row["search_wall_seconds"] == 8.0

        assert row[
            "winning_candidate_mean_fold_fit_seconds"
        ] == 0.5

        assert row["baseline_cv_sum_seconds"] == 6.0
        assert row["tuned_cv_sum_seconds"] == 7.0

        assert row["baseline_full_fit_seconds"] == 2.0
        assert row["tuned_full_fit_seconds"] == 3.0
        assert row["full_fit_time_ratio"] == 1.5


def test_model_order_is_deterministic(tables):

    for filename in (
        summary.SEARCH_FILENAME,
        summary.RUNTIME_FILENAME,
    ):

        assert [
            row["model"]
            for row in tables[filename]
        ] == list(summary.MODEL_ORDER)


def test_identity_fields_preserved(tables):

    for rows in tables.values():

        for row in rows:

            assert row["task"] == "regression"
            assert row["representation"] == "original"
            assert row["seed"] == 42
            assert row["split_hash"] == "a" * 64


def test_summary_does_not_mutate_evidence(evidence):

    before = deepcopy(evidence)

    summary.build_summary_tables(evidence)

    assert evidence == before


def test_incorrect_winner_parameters_rejected(evidence):

    evidence["searches"]["ridge"]["best_params"] = {
        "parameter": 3
    }

    with pytest.raises(ValueError, match="winner parameters"):

        summary.build_summary_tables(evidence)


def test_incorrect_winner_score_rejected(evidence):

    evidence["searches"]["ridge"]["best_cv_score"] = 11.0

    with pytest.raises(ValueError, match="winner score"):

        summary.build_summary_tables(evidence)


def test_incompatible_tuned_cv_rejected(evidence):

    evidence["completed"]["ridge"]["records"][0][
        "metrics"
    ]["mae"] = 11.0

    with pytest.raises(ValueError, match="Tuned CV evidence"):

        summary.build_summary_tables(evidence)


def test_invalid_search_coverage_rejected(evidence):

    evidence["searches"]["ridge"]["search_space"] = {
        "parameter": [1]
    }

    with pytest.raises(ValueError, match="search coverage"):

        summary.build_summary_tables(evidence)


def test_missing_evaluation_split_rejected(evidence):

    evidence["baselines"]["ridge"]["records"].pop()

    with pytest.raises(ValueError, match="Expected train, CV"):

        summary.build_summary_tables(evidence)


@pytest.mark.parametrize(
    "configuration",
    [
        "baselines",
        "completed",
    ],
)
@pytest.mark.parametrize(
    "field",
    [
        "cv_runtime_definition",
        "training_runtime_definition",
    ],
)
def test_incompatible_runtime_definition_rejected(
    evidence,
    configuration,
    field,
):

    evidence[configuration]["ridge"][
        "training_diagnostics"
    ][field] = "unknown"

    with pytest.raises(ValueError, match="runtime definition"):

        summary.build_summary_tables(evidence)


# ============================================================
# Serialization
# ============================================================


def test_deterministic_csv_serialization(tables):

    for filename, rows in tables.items():

        columns = summary.SUMMARY_SCHEMAS[filename]

        first = summary.render_csv(columns, rows)
        second = summary.render_csv(columns, rows)

        assert first == second
        assert b"\r\n" not in first
        assert first.endswith(b"\n")


def test_csv_round_trip(tables):

    for filename, rows in tables.items():

        columns = summary.SUMMARY_SCHEMAS[filename]

        content = summary.render_csv(columns, rows)

        reader = csv.DictReader(
            io.StringIO(content.decode("utf-8"))
        )

        restored = list(reader)

        assert reader.fieldnames == list(columns)
        assert len(restored) == len(rows)

        for actual, expected in zip(restored, rows):

            for column in columns:

                value = expected[column]

                assert actual[column] == (
                    "" if value is None else str(value)
                )


def test_json_cells_are_deterministic():

    first = summary._json_cell(
        {"b": 2, "a": 1}
    )

    second = summary._json_cell(
        {"a": 1, "b": 2}
    )

    assert first == second == '{"a":1,"b":2}'


def test_missing_csv_column_rejected():

    with pytest.raises(ValueError, match="schema"):

        summary.render_csv(
            ("a", "b"),
            [{"a": 1}],
        )


def test_extra_csv_column_rejected():

    with pytest.raises(ValueError, match="schema"):

        summary.render_csv(
            ("a",),
            [{"a": 1, "b": 2}],
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_nonfinite_csv_value_rejected(value):

    with pytest.raises(ValueError, match="Non-finite"):

        summary.render_csv(
            ("value",),
            [{"value": value}],
        )


# ============================================================
# Protected experimental state
# ============================================================


@pytest.mark.parametrize(
    "lock",
    [False, None, 1, "True"],
)
def test_unlocked_final_test_rejected(
    tmp_path,
    config,
    lock,
):

    config["evaluation"]["final_test_locked"] = lock

    with pytest.raises(ValueError, match="final test"):

        summary._require_protected_state(
            config,
            tmp_path,
        )


def test_selection_freeze_rejected(tmp_path, config):

    (tmp_path / "selection.json").write_text("{}")

    with pytest.raises(ValueError, match="selection freeze"):

        summary._require_protected_state(
            config,
            tmp_path,
        )


@pytest.mark.parametrize(
    "name",
    [
        ".search_stage_pending",
        ".tuned_stage_pending",
        ".baseline_stage_pending",
    ],
)
def test_unresolved_staging_rejected(
    tmp_path,
    config,
    name,
):

    (tmp_path / name).mkdir()

    with pytest.raises(ValueError, match="staging"):

        summary._require_protected_state(
            config,
            tmp_path,
        )


# ============================================================
# Publication and resumption
# ============================================================


def test_publish_all_summaries(tmp_path, tables):

    historical = tmp_path / "results.csv"

    historical.write_bytes(b"historical evidence\n")

    result = summary.write_summary_tables(
        tmp_path,
        tables,
    )

    assert result["created_files"] == list(
        summary.SUMMARY_SCHEMAS
    )

    assert result["reused_files"] == []

    for filename in summary.SUMMARY_SCHEMAS:

        expected = summary.render_csv(
            summary.SUMMARY_SCHEMAS[filename],
            tables[filename],
        )

        assert (tmp_path / filename).read_bytes() == expected

    assert historical.read_bytes() == b"historical evidence\n"


def test_identical_summaries_reused(tmp_path, tables):

    summary.write_summary_tables(
        tmp_path,
        tables,
    )

    before = summary._snapshot_files(tmp_path)

    modification_times = {
        name: (tmp_path / name).stat().st_mtime_ns
        for name in summary.SUMMARY_SCHEMAS
    }

    result = summary.write_summary_tables(
        tmp_path,
        tables,
    )

    assert result["created_files"] == []

    assert result["reused_files"] == list(
        summary.SUMMARY_SCHEMAS
    )

    assert summary._snapshot_files(tmp_path) == before

    for name, timestamp in modification_times.items():

        assert (
            tmp_path / name
        ).stat().st_mtime_ns == timestamp


def test_partial_summary_resumption(tmp_path, tables):

    filename = summary.SEARCH_FILENAME

    content = summary.render_csv(
        summary.SUMMARY_SCHEMAS[filename],
        tables[filename],
    )

    (tmp_path / filename).write_bytes(content)

    result = summary.write_summary_tables(
        tmp_path,
        tables,
    )

    assert result["reused_files"] == [filename]

    assert set(result["created_files"]) == {
        summary.CANDIDATE_FILENAME,
        summary.RUNTIME_FILENAME,
    }


def test_conflicting_summary_rejected_before_writing(
    tmp_path,
    tables,
):

    conflict = tmp_path / summary.RUNTIME_FILENAME

    conflict.write_bytes(b"conflicting content\n")

    before = summary._snapshot_files(tmp_path)

    with pytest.raises(ValueError, match="Conflicting existing summary"):

        summary.write_summary_tables(
            tmp_path,
            tables,
        )

    assert summary._snapshot_files(tmp_path) == before


def test_invalid_destination_rejected(tmp_path, tables):

    (tmp_path / summary.RUNTIME_FILENAME).mkdir()

    with pytest.raises(ValueError, match="Invalid summary destination"):

        summary.write_summary_tables(
            tmp_path,
            tables,
        )

    assert not (tmp_path / summary.SEARCH_FILENAME).exists()


def test_unexpected_table_name_rejected(tmp_path, tables):

    tables["unexpected.csv"] = []

    with pytest.raises(ValueError, match="Unexpected summary table names"):

        summary.write_summary_tables(
            tmp_path,
            tables,
        )

    assert list(tmp_path.iterdir()) == []


def test_missing_output_directory_rejected(tmp_path, tables):

    missing = tmp_path / "missing"

    with pytest.raises(ValueError, match="does not exist"):

        summary.write_summary_tables(
            missing,
            tables,
        )

    assert not missing.exists()


def test_invalid_schema_prevents_all_publication(
    tmp_path,
    tables,
):

    tables[summary.RUNTIME_FILENAME][0].pop("model")

    with pytest.raises(ValueError, match="schema"):

        summary.write_summary_tables(
            tmp_path,
            tables,
        )

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "exception_type",
    [
        OSError,
        KeyboardInterrupt,
    ],
)
def test_publication_failure_rolls_back_new_files(
    tmp_path,
    tables,
    monkeypatch,
    exception_type,
):

    historical = tmp_path / "results.csv"

    historical.write_bytes(b"protected evidence\n")

    before = summary._snapshot_files(tmp_path)

    original_open = Path.open

    def failing_open(path, mode="r", *args, **kwargs):

        if (
            path.name == summary.RUNTIME_FILENAME
            and mode == "xb"
        ):

            raise exception_type("Synthetic failure")

        return original_open(
            path,
            mode,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        Path,
        "open",
        failing_open,
    )

    with pytest.raises(exception_type):

        summary.write_summary_tables(
            tmp_path,
            tables,
        )

    assert summary._snapshot_files(tmp_path) == before


def test_rollback_preserves_existing_identical_summary(
    tmp_path,
    tables,
    monkeypatch,
):

    filename = summary.SEARCH_FILENAME

    content = summary.render_csv(
        summary.SUMMARY_SCHEMAS[filename],
        tables[filename],
    )

    (tmp_path / filename).write_bytes(content)

    before = summary._snapshot_files(tmp_path)

    original_open = Path.open

    def failing_open(path, mode="r", *args, **kwargs):

        if (
            path.name == summary.RUNTIME_FILENAME
            and mode == "xb"
        ):

            raise OSError("Synthetic failure")

        return original_open(
            path,
            mode,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(Path, "open", failing_open)

    with pytest.raises(OSError):

        summary.write_summary_tables(
            tmp_path,
            tables,
        )

    assert summary._snapshot_files(tmp_path) == before


# ============================================================
# Orchestration
# ============================================================


def test_run_summary_without_training(
    tmp_path,
    config,
    evidence,
    monkeypatch,
):

    monkeypatch.setattr(
        summary.experiments,
        "_output_directory",
        lambda config: tmp_path,
    )

    monkeypatch.setattr(
        summary,
        "load_verified_evidence",
        lambda config: evidence,
    )

    original_config = deepcopy(config)

    with (
        patch.object(
            summary.experiments,
            "tune_model",
            side_effect=AssertionError("Unexpected tuning"),
        ) as tune_mock,
        patch.object(
            summary.experiments,
            "evaluate_tuned_model",
            side_effect=AssertionError("Unexpected evaluation"),
        ) as evaluation_mock,
    ):

        result = summary.run_tuning_summary(config)

        tune_mock.assert_not_called()
        evaluation_mock.assert_not_called()

    assert result["total_candidates"] == 12
    assert result["total_search_fits"] == 60
    assert result["total_tuning_fits"] == 78

    assert result["total_search_wall_seconds"] == 24.0

    assert len(result["created_files"]) == 3
    assert config == original_config


def test_orchestration_rejects_configuration_mutation(
    tmp_path,
    config,
    evidence,
    monkeypatch,
):

    monkeypatch.setattr(
        summary.experiments,
        "_output_directory",
        lambda config: tmp_path,
    )

    def mutate_config(config):

        config["project"]["random_state"] = 99

        return evidence

    monkeypatch.setattr(
        summary,
        "load_verified_evidence",
        mutate_config,
    )

    with pytest.raises(RuntimeError, match="Configuration changed"):

        summary.run_tuning_summary(config)

    assert list(tmp_path.iterdir()) == []


def test_orchestration_detects_changed_evidence(
    tmp_path,
    config,
    evidence,
    monkeypatch,
):

    historical = tmp_path / "results.csv"

    historical.write_bytes(b"original")

    monkeypatch.setattr(
        summary.experiments,
        "_output_directory",
        lambda config: tmp_path,
    )

    def mutate_evidence(config):

        historical.write_bytes(b"modified")

        return evidence

    monkeypatch.setattr(
        summary,
        "load_verified_evidence",
        mutate_evidence,
    )

    with pytest.raises(
        RuntimeError,
        match="Experimental evidence changed",
    ):

        summary.run_tuning_summary(config)

    assert not (
        tmp_path / summary.SEARCH_FILENAME
    ).exists()
