
"""Tests for deterministic regression performance comparisons."""

from copy import deepcopy

import pytest

from src.regression import compare


# ============================================================
# Synthetic experimental evidence
# ============================================================

@pytest.fixture
def performance_rows():

    rows = []

    validation_values = {
        ("ridge", "baseline"): 17.0,
        ("ridge", "tuned"): 17.0,
        ("decision_tree", "baseline"): 14.0,
        ("decision_tree", "tuned"): 13.0,
        ("random_forest", "baseline"): 11.5,
        ("random_forest", "tuned"): 11.0,
    }

    for model in compare.MODEL_ORDER:

        for configuration in compare.CONFIGURATION_ORDER:

            validation_mae = validation_values[
                (model, configuration)
            ]

            for split in compare.SPLIT_ORDER:

                mae = validation_mae + {
                    "train": -3.0,
                    "cv": 0.5,
                    "validation": 0.0,
                }[split]

                rows.append({
                    "task": "regression",
                    "model": model,
                    "configuration": configuration,
                    "representation": "original",
                    "evaluation_split": split,
                    "mae": mae,
                    "mse": mae ** 2 + 10,
                    "rmse": (mae ** 2 + 10) ** 0.5,
                    "r2": 0.5,
                    "training_time_seconds": (
                        10.0 if split == "cv" else 2.0
                    ),
                    "runtime_definition": (
                        compare._runtime_definition(split)
                    ),
                    "preprocessing": {"schema": "v1"},
                    "parameters": {"random_state": 42},
                    "seed": 42,
                    "split_hash": "synthetic_split_hash",
                })

    return rows


@pytest.fixture
def tables(performance_rows):

    return {
        compare.PERFORMANCE_FILENAME: performance_rows,
        compare.COMPARISON_FILENAME: (
            compare.build_comparison_rows(performance_rows)
        ),
        compare.GENERALIZATION_FILENAME: (
            compare.build_generalization_rows(performance_rows)
        ),
        compare.RANKING_FILENAME: (
            compare.build_ranking_rows(performance_rows)
        ),
    }


# ============================================================
# Metric calculations
# ============================================================

@pytest.mark.parametrize(
    "baseline,tuned,absolute,percentage",
    [
        (10.0, 8.0, 2.0, 20.0),
        (10.0, 12.0, -2.0, -20.0),
        (10.0, 10.0, 0.0, 0.0),
        (0.0, 2.0, -2.0, None),
        (0.0, 0.0, 0.0, None),
    ],
)
def test_error_improvement(
    baseline,
    tuned,
    absolute,
    percentage,
):

    result = compare.error_improvement(baseline, tuned)

    assert result[0] == pytest.approx(absolute)

    if percentage is None:
        assert result[1] is None

    else:
        assert result[1] == pytest.approx(percentage)


@pytest.mark.parametrize(
    "invalid",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -1.0,
        True,
        "10",
        None,
    ],
)
def test_invalid_error_rejected(invalid):

    with pytest.raises(ValueError):

        compare.error_improvement(invalid, 2.0)


@pytest.mark.parametrize(
    "baseline,tuned,expected",
    [
        (-1.0, 0.5, 1.5),
        (0.8, 0.6, -0.2),
        (0.5, 0.5, 0.0),
    ],
)
def test_r2_gain(baseline, tuned, expected):

    assert compare.r2_gain(
        baseline, tuned
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "baseline,tuned,expected",
    [
        (10.0, 20.0, 2.0),
        (10.0, 5.0, 0.5),
        (10.0, 10.0, 1.0),
        (0.0, 1.0, None),
    ],
)
def test_runtime_ratio(baseline, tuned, expected):

    assert compare.runtime_ratio(
        baseline, tuned
    ) == expected


# ============================================================
# Performance and comparison validation
# ============================================================

def test_expected_table_counts(tables):

    for filename, expected in compare.EXPECTED_ROWS.items():

        assert len(tables[filename]) == expected


def test_expected_table_schemas(tables):

    for filename, rows in tables.items():

        expected = set(
            compare.COMPARISON_SCHEMAS[filename]
        )

        for row in rows:

            assert set(row) == expected


def test_duplicate_records_rejected(performance_rows):

    performance_rows.append(
        deepcopy(performance_rows[0])
    )

    with pytest.raises(ValueError, match="Duplicate"):

        compare.build_comparison_rows(performance_rows)


def test_missing_records_rejected(performance_rows):

    performance_rows.pop()

    with pytest.raises(ValueError, match="incomplete"):

        compare.build_comparison_rows(performance_rows)


def test_inconsistent_split_identity(performance_rows):

    performance_rows[0]["split_hash"] = "different"

    with pytest.raises(ValueError, match="identities"):

        compare.build_comparison_rows(performance_rows)


def test_different_preprocessing_rejected(performance_rows):

    performance_rows[0]["preprocessing"] = {
        "schema": "different"
    }

    with pytest.raises(ValueError, match="Preprocessing"):

        compare.build_comparison_rows(performance_rows)


def test_paired_mae_improvement(performance_rows):

    comparisons = compare.build_comparison_rows(
        performance_rows
    )

    row = next(
        row for row in comparisons
        if row["model"] == "decision_tree"
        and row["evaluation_split"] == "validation"
    )

    assert row["baseline_mae"] == 14.0
    assert row["tuned_mae"] == 13.0

    assert row["mae_absolute_improvement"] == 1.0

    assert row[
        "mae_percent_improvement"
    ] == pytest.approx(100 / 14)


def test_generalization_gaps(performance_rows):

    rows = compare.build_generalization_rows(
        performance_rows
    )

    assert len(rows) == 6

    for row in rows:

        assert row["cv_train_mae_gap"] == pytest.approx(3.5)

        assert row[
            "validation_train_mae_gap"
        ] == pytest.approx(3.0)

        assert row["train_validation_r2_gap"] == 0.0


def test_negative_generalization_gap_preserved(
    performance_rows,
):

    train = next(
        row for row in performance_rows
        if row["model"] == "ridge"
        and row["configuration"] == "baseline"
        and row["evaluation_split"] == "train"
    )

    train["mae"] = 20.0

    rows = compare.build_generalization_rows(
        performance_rows
    )

    assert rows[0]["validation_train_mae_gap"] == -3.0


def test_source_rows_not_modified(performance_rows):

    before = deepcopy(performance_rows)

    compare.build_comparison_rows(performance_rows)
    compare.build_generalization_rows(performance_rows)
    compare.build_ranking_rows(performance_rows)

    assert performance_rows == before


# ============================================================
# Ranking verification
# ============================================================

def test_validation_ranking(performance_rows):

    rows = compare.build_ranking_rows(performance_rows)

    assert [row["rank"] for row in rows] == [
        1, 2, 3, 4, 5, 5
    ]

    assert rows[0]["model"] == "random_forest"

    assert rows[0]["configuration"] == "tuned"

    assert rows[0]["validation_mae"] == 11.0


def test_ranking_tie_display_order(performance_rows):

    rows = compare.build_ranking_rows(performance_rows)

    assert rows[4]["model"] == "ridge"
    assert rows[5]["model"] == "ridge"

    assert rows[4]["configuration"] == "baseline"
    assert rows[5]["configuration"] == "tuned"

    assert rows[4]["rank"] == rows[5]["rank"]


def test_ranking_not_final_selection(performance_rows):

    rows = compare.build_ranking_rows(performance_rows)

    for row in rows:

        assert row["selection_frozen"] is False

        assert row["ranking_metric"] == "validation_mae"

        assert row["ranking_scope"] == (
            "original_representation_development_only"
        )


def test_ranking_input_order_independent(performance_rows):

    expected = compare.build_ranking_rows(performance_rows)

    reversed_rows = list(reversed(performance_rows))

    actual = compare.build_ranking_rows(reversed_rows)

    assert actual == expected


# ============================================================
# Serialization and publication
# ============================================================

def test_csv_is_deterministic(tables):

    for filename, rows in tables.items():

        columns = compare.COMPARISON_SCHEMAS[filename]

        first = compare.render_csv(rows, columns)

        second = compare.render_csv(
            deepcopy(rows),
            columns,
        )

        assert first == second

        assert b"\r\n" not in first

        assert first.endswith(b"\n")


def test_none_serialized_as_empty_field():

    result = compare.render_csv(
        [{"value": None}],
        ("value",),
    )

    assert result == b'value\n""\n'


def test_nonfinite_csv_value_rejected():

    with pytest.raises(ValueError):

        compare.render_csv(
            [{"value": float("nan")}],
            ("value",),
        )


def test_invalid_schema_rejected():

    with pytest.raises(ValueError):

        compare.render_csv(
            [{"unexpected": 1}],
            ("value",),
        )


def test_first_publication(tables, tmp_path):

    result = compare.write_comparison_tables(
        tables,
        tmp_path,
    )

    assert set(result["created_files"]) == set(tables)

    assert result["reused_files"] == []

    for filename in tables:

        assert (tmp_path / filename).is_file()


def test_identical_publication_reused(tables, tmp_path):

    compare.write_comparison_tables(tables, tmp_path)

    before = {
        path.name: (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in tmp_path.iterdir()
    }

    result = compare.write_comparison_tables(
        tables,
        tmp_path,
    )

    after = {
        path.name: (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in tmp_path.iterdir()
    }

    assert result["created_files"] == []

    assert set(result["reused_files"]) == set(tables)

    assert after == before


def test_partial_publication_resume(tables, tmp_path):

    compare.write_comparison_tables(tables, tmp_path)

    missing = compare.RANKING_FILENAME

    (tmp_path / missing).unlink()

    result = compare.write_comparison_tables(
        tables,
        tmp_path,
    )

    assert result["created_files"] == [missing]

    assert len(result["reused_files"]) == 3


def test_conflicting_file_rejected(tables, tmp_path):

    path = tmp_path / compare.RANKING_FILENAME

    path.write_bytes(b"conflicting evidence")

    with pytest.raises(RuntimeError, match="Conflicting"):

        compare.write_comparison_tables(tables, tmp_path)

    assert path.read_bytes() == b"conflicting evidence"

    assert list(tmp_path.iterdir()) == [path]


def test_existing_evidence_protected(tables, tmp_path):

    source = tmp_path / "results.csv"

    source.write_bytes(b"historical experiment results")

    compare.write_comparison_tables(tables, tmp_path)

    assert source.read_bytes() == (
        b"historical experiment results"
    )


def test_wrong_row_count_rejected(tables, tmp_path):

    tables[compare.RANKING_FILENAME].pop()

    with pytest.raises(ValueError, match="row count"):

        compare.write_comparison_tables(tables, tmp_path)

    assert not list(tmp_path.iterdir())


def test_missing_table_rejected(tables, tmp_path):

    del tables[compare.RANKING_FILENAME]

    with pytest.raises(ValueError, match="collection"):

        compare.write_comparison_tables(tables, tmp_path)

    assert not list(tmp_path.iterdir())


def test_publication_rollback(
    tables,
    tmp_path,
    monkeypatch,
):

    from pathlib import Path

    original_open = Path.open

    failing_filename = compare.COMPARISON_FILENAME

    def failing_open(self, mode="r", *args, **kwargs):

        if self.name == failing_filename and mode == "xb":

            raise OSError("Simulated publication failure")

        return original_open(
            self,
            mode,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(Path, "open", failing_open)

    with pytest.raises(OSError):

        compare.write_comparison_tables(tables, tmp_path)

    assert not list(tmp_path.iterdir())
