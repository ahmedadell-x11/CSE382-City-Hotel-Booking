
"""Tests for regression comparison visualization."""

import csv
import io
import math

from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from PIL import Image

from src.regression import comparison_visualize as viz


# ============================================================
# 1. Synthetic evidence fixture
# ============================================================

SPLIT_HASH = "a" * 64
SEED = 42


def make_tables():
    """Create internally consistent artificial development data."""

    tables = {
        filename: []
        for filename in viz.SOURCE_COUNTS
    }

    performance = tables[
        "model_performance_summary.csv"
    ]

    comparisons = tables[
        "baseline_tuned_comparison.csv"
    ]

    generalization = tables[
        "generalization_summary.csv"
    ]

    ranking = tables[
        "validation_ranking.csv"
    ]

    searches = tables[
        "tuning_search_summary.csv"
    ]

    candidates = tables[
        "tuning_candidate_summary.csv"
    ]

    runtimes = tables[
        "tuning_runtime_summary.csv"
    ]

    def common(model):
        return {
            "task": "regression",
            "model": model,
            "representation": "original",
            "seed": SEED,
            "split_hash": SPLIT_HASH,
        }

    synthetic_values = {
        "ridge": {
            "baseline": (10.0, 11.0, 9.0),
            "tuned": (10.0, 11.0, 9.0),
        },
        "decision_tree": {
            "baseline": (1.0, 9.0, 8.0),
            "tuned": (4.0, 7.0, 6.0),
        },
        "random_forest": {
            "baseline": (3.0, 6.0, 5.0),
            "tuned": (2.5, 5.5, 4.5),
        },
    }

    times = {
        "ridge": (0.4, 0.5),
        "decision_tree": (4.0, 2.0),
        "random_forest": (100.0, 200.0),
    }

    metrics_by_key = {}

    for model in viz.MODEL_ORDER:
        for index, configuration in enumerate(
            viz.CONFIGURATION_ORDER
        ):
            values = synthetic_values[model][configuration]
            full_fit = times[model][index]

            for split, mae in zip(
                viz.SPLIT_ORDER,
                values,
            ):
                metrics = {
                    "mae": mae,
                    "mse": mae ** 2 + 1,
                    "rmse": math.sqrt(mae ** 2 + 1),
                    "r2": 1.0 - mae / 10.0,
                }

                if (
                    model == "decision_tree"
                    and configuration == "baseline"
                    and split == "validation"
                ):
                    metrics["r2"] = -0.5

                row = {
                    **common(model),
                    "configuration": configuration,
                    "evaluation_split": split,
                    **metrics,
                    "training_time_seconds": (
                        full_fit * 4
                        if split == "cv"
                        else full_fit
                    ),
                    "runtime_definition": (
                        "sum_of_cross_validation_fold_fit_times"
                        if split == "cv"
                        else "same_full_training_fit_time"
                    ),
                }

                performance.append(row)

                metrics_by_key[
                    model, configuration, split
                ] = row

            train_mae, cv_mae, val_mae = values

            generalization.append({
                **common(model),
                "configuration": configuration,
                "cv_train_mae_gap": cv_mae - train_mae,
                "validation_train_mae_gap": (
                    val_mae - train_mae
                ),
            })

            validation = metrics_by_key[
                model, configuration, "validation"
            ]

            ranking.append({
                **common(model),
                "configuration": configuration,
                "rank": 0,
                "validation_mae": validation["mae"],
                "validation_mse": validation["mse"],
                "validation_rmse": validation["rmse"],
                "validation_r2": validation["r2"],
                "cv_mae": cv_mae,
                "full_fit_seconds": full_fit,
                "ranking_metric": "validation_mae",
                "ranking_scope": (
                    "original_representation_development_only"
                ),
                "selection_frozen": "false",
            })

        for split in viz.SPLIT_ORDER:
            baseline = metrics_by_key[
                model, "baseline", split
            ]

            tuned = metrics_by_key[
                model, "tuned", split
            ]

            row = {
                **common(model),
                "evaluation_split": split,
            }

            for metric in ("mae", "mse", "rmse"):
                row[f"{metric}_percent_improvement"] = (
                    100
                    * (baseline[metric] - tuned[metric])
                    / baseline[metric]
                )

            comparisons.append(row)

        baseline_cv = synthetic_values[model]["baseline"][1]
        tuned_cv = synthetic_values[model]["tuned"][1]

        candidate_count = viz.CANDIDATE_COUNTS[model]

        winner_number = 3

        searches.append({
            **common(model),
            "winning_candidate": winner_number,
            "baseline_cv_mae": baseline_cv,
            "best_cv_mae": tuned_cv,
            "best_cv_mae_std": 0.2,
            "evaluated_candidates": candidate_count,
            "successful_candidates": candidate_count,
            "failed_candidates": 0,
            "optimization_metric": "mae",
        })

        for number in range(1, candidate_count + 1):
            candidates.append({
                **common(model),
                "candidate_number": number,
                "mean_cv_mae": (
                    tuned_cv
                    + abs(number - winner_number) * 0.1
                ),
                "std_cv_mae": 0.2,
                "status": "ok",
                "is_winner": (
                    "true"
                    if number == winner_number
                    else "false"
                ),
                "optimization_metric": "mae",
            })

        runtimes.append({
            **common(model),
            "baseline_full_fit_seconds": times[model][0],
            "tuned_full_fit_seconds": times[model][1],
            "search_wall_seconds": 30.0,
        })

    ranking.sort(
        key=lambda row: row["validation_mae"]
    )

    previous_score = None
    previous_rank = None

    for position, row in enumerate(ranking, start=1):
        score = row["validation_mae"]

        row["rank"] = (
            previous_rank
            if score == previous_score
            else position
        )

        previous_score = score
        previous_rank = row["rank"]

    return tables


def write_tables(directory, tables):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    for filename, rows in tables.items():
        columns = list(rows[0])

        with (directory / filename).open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=columns,
                lineterminator="\n",
            )

            writer.writeheader()
            writer.writerows(rows)


@pytest.fixture
def source_directory(tmp_path):
    directory = tmp_path / "evidence"

    write_tables(
        directory,
        make_tables(),
    )

    return directory


@pytest.fixture
def plot_data(source_directory):
    return viz.load_plot_data(
        source_directory,
        SPLIT_HASH,
        SEED,
    )


@pytest.fixture(scope="module")
def rendered_figures(tmp_path_factory):
    directory = tmp_path_factory.mktemp("plot_evidence")

    write_tables(
        directory,
        make_tables(),
    )

    data = viz.load_plot_data(
        directory,
        SPLIT_HASH,
        SEED,
    )

    return viz.render_figures(data)


# ============================================================
# 2. Numeric and schema validation tests
# ============================================================

@pytest.mark.parametrize(
    "value",
    [
        "nan",
        "inf",
        "-inf",
        "",
        None,
        True,
        "invalid",
    ],
)
def test_invalid_numbers_rejected(value):
    with pytest.raises(ValueError):
        viz._number(value, "test")


def test_negative_metric_rejected():
    with pytest.raises(ValueError):
        viz._number(
            "-1",
            "MAE",
            nonnegative=True,
        )


def test_signed_value_preserved():
    assert viz._number("-0.5", "gap") == -0.5


def test_zero_baseline_improvement():
    assert viz._percent_improvement(0.0, 2.0) is None


def test_negative_improvement():
    assert viz._percent_improvement(10.0, 12.0) == -20.0


@pytest.mark.parametrize(
    "value, expected",
    [
        ("true", True),
        ("false", False),
        ("True", True),
        ("False", False),
    ],
)
def test_boolean_parsing(value, expected):
    assert viz._boolean(value, "flag") is expected


def test_invalid_boolean():
    with pytest.raises(ValueError):
        viz._boolean("unknown", "flag")


def test_expected_data_counts(plot_data):
    assert len(plot_data["performance"]) == 18
    assert len(plot_data["comparisons"]) == 9
    assert len(plot_data["generalization"]) == 6
    assert len(plot_data["ranking"]) == 6
    assert len(plot_data["searches"]) == 3
    assert len(plot_data["runtimes"]) == 3

    assert sum(
        len(rows)
        for rows in plot_data["candidates"].values()
    ) == 34


def test_missing_source_rejected(source_directory):
    (
        source_directory
        / "generalization_summary.csv"
    ).unlink()

    with pytest.raises(FileNotFoundError):
        viz.load_plot_data(
            source_directory,
            SPLIT_HASH,
            SEED,
        )


@pytest.mark.parametrize(
    "filename, field, value",
    [
        (
            "model_performance_summary.csv",
            "split_hash",
            "wrong",
        ),
        (
            "model_performance_summary.csv",
            "seed",
            99,
        ),
        (
            "model_performance_summary.csv",
            "representation",
            "pca",
        ),
        (
            "model_performance_summary.csv",
            "mae",
            -1,
        ),
        (
            "model_performance_summary.csv",
            "runtime_definition",
            "incorrect",
        ),
        (
            "generalization_summary.csv",
            "cv_train_mae_gap",
            999,
        ),
        (
            "baseline_tuned_comparison.csv",
            "mae_percent_improvement",
            999,
        ),
        (
            "validation_ranking.csv",
            "rank",
            99,
        ),
        (
            "validation_ranking.csv",
            "selection_frozen",
            "true",
        ),
        (
            "validation_ranking.csv",
            "full_fit_seconds",
            0,
        ),
        (
            "validation_ranking.csv",
            "validation_mae",
            999,
        ),
        (
            "tuning_search_summary.csv",
            "winning_candidate",
            99,
        ),
        (
            "tuning_candidate_summary.csv",
            "status",
            "failed",
        ),
        (
            "tuning_candidate_summary.csv",
            "std_cv_mae",
            -1,
        ),
        (
            "tuning_runtime_summary.csv",
            "baseline_full_fit_seconds",
            999,
        ),
    ],
)
def test_inconsistent_evidence_rejected(
    tmp_path,
    filename,
    field,
    value,
):
    tables = make_tables()

    tables[filename][0][field] = value

    write_tables(tmp_path, tables)

    with pytest.raises(ValueError):
        viz.load_plot_data(
            tmp_path,
            SPLIT_HASH,
            SEED,
        )


def test_duplicate_performance_record_rejected(tmp_path):
    tables = make_tables()

    rows = tables[
        "model_performance_summary.csv"
    ]

    rows[1] = deepcopy(rows[0])

    write_tables(tmp_path, tables)

    with pytest.raises(ValueError):
        viz.load_plot_data(
            tmp_path,
            SPLIT_HASH,
            SEED,
        )


def test_wrong_row_count_rejected(tmp_path):
    tables = make_tables()

    tables["validation_ranking.csv"].pop()

    write_tables(tmp_path, tables)

    with pytest.raises(ValueError):
        viz.load_plot_data(
            tmp_path,
            SPLIT_HASH,
            SEED,
        )


def test_competition_ranking_tie(plot_data):
    ridge = [
        row
        for row in plot_data["ranking"]
        if row["model"] == "ridge"
    ]

    assert [int(row["rank"]) for row in ridge] == [5, 5]


def test_negative_generalization_gap(plot_data):
    row = plot_data["generalization"][
        "ridge", "baseline"
    ]

    assert float(
        row["validation_train_mae_gap"]
    ) == -1.0


def test_negative_r2_preserved(plot_data):
    row = plot_data["performance"][
        "decision_tree",
        "baseline",
        "validation",
    ]

    assert float(row["r2"]) == -0.5


def test_candidate_numbering(plot_data):
    for model, rows in plot_data["candidates"].items():
        assert [
            int(row["candidate_number"])
            for row in rows
        ] == list(
            range(
                1,
                viz.CANDIDATE_COUNTS[model] + 1,
            )
        )


# ============================================================
# 3. Plot-level tests
# ============================================================

@pytest.mark.parametrize(
    "filename, expected_axes",
    [
        (viz.FIGURE_NAMES[0], 1),
        (viz.FIGURE_NAMES[1], 4),
        (viz.FIGURE_NAMES[2], 2),
        (viz.FIGURE_NAMES[3], 1),
        (viz.FIGURE_NAMES[4], 2),
        (viz.FIGURE_NAMES[5], 3),
        (viz.FIGURE_NAMES[6], 1),
    ],
)
def test_expected_figure_panels(
    plot_data,
    filename,
    expected_axes,
):
    figure = viz.PLOT_FUNCTIONS[filename](
        plot_data
    )

    try:
        assert len(figure.axes) == expected_axes

        assert all(
            axis.get_ylabel() or axis.get_xlabel()
            for axis in figure.axes
        )

    finally:
        plt.close(figure)


def test_runtime_uses_logarithmic_axis(plot_data):
    figure = viz.plot_accuracy_runtime(plot_data)

    try:
        assert figure.axes[0].get_xscale() == "log"

        assert len(
            figure.axes[0].collections
        ) == 6

    finally:
        plt.close(figure)


def test_negative_r2_visible_in_bars(plot_data):
    figure = viz.plot_validation_metrics(plot_data)

    try:
        r2_axis = figure.axes[3]

        heights = [
            patch.get_height()
            for patch in r2_axis.patches
        ]

        assert -0.5 in heights

        assert r2_axis.get_ylim()[0] < 0

    finally:
        plt.close(figure)


def test_signed_generalization_bar(plot_data):
    figure = viz.plot_generalization_gaps(plot_data)

    try:
        validation_axis = figure.axes[1]

        heights = [
            patch.get_height()
            for patch in validation_axis.patches
        ]

        assert -1.0 in heights

    finally:
        plt.close(figure)


def test_plotting_does_not_modify_data(plot_data):
    before = deepcopy(plot_data)

    for plot in viz.PLOT_FUNCTIONS.values():
        figure = plot(plot_data)

        plt.close(figure)

    assert plot_data == before


def test_mae_bar_values(plot_data):
    figure = viz.plot_mae_by_split(plot_data)

    try:
        actual = [
            patch.get_height()
            for patch in figure.axes[0].patches
        ]

        expected = [
            float(
                plot_data["performance"][
                    model,
                    configuration,
                    split,
                ]["mae"]
            )
            for split in viz.SPLIT_ORDER
            for model in viz.MODEL_ORDER
            for configuration in viz.CONFIGURATION_ORDER
        ]

        assert actual == pytest.approx(expected)

    finally:
        plt.close(figure)


def test_preliminary_ranking_title(plot_data):
    figure = viz.plot_validation_ranking(plot_data)

    try:
        assert "Preliminary" in figure._suptitle.get_text()

        assert figure.axes[0].yaxis_inverted()

    finally:
        plt.close(figure)


# ============================================================
# 4. PNG and reproducibility tests
# ============================================================

def test_all_figures_rendered(rendered_figures):
    assert set(rendered_figures) == set(
        viz.FIGURE_NAMES
    )


@pytest.mark.parametrize(
    "filename",
    viz.FIGURE_NAMES,
)
def test_png_format_and_resolution(
    rendered_figures,
    filename,
):
    content = rendered_figures[filename]

    metadata = viz.validate_png(content)

    assert metadata["width"] >= 1000
    assert metadata["height"] >= 1000
    assert metadata["size_bytes"] > 0
    assert len(metadata["sha256"]) == 64

    with Image.open(io.BytesIO(content)) as image:
        assert image.format == "PNG"

        assert image.info["dpi"][0] == pytest.approx(
            300,
            abs=0.1,
        )


def test_invalid_png_rejected():
    with pytest.raises((ValueError, OSError)):
        viz.validate_png(b"not an image")


def test_deterministic_rendering(
    plot_data,
    rendered_figures,
):
    before = set(plt.get_fignums())

    repeated = viz.render_figures(plot_data)

    assert repeated == rendered_figures

    assert set(plt.get_fignums()) == before


# ============================================================
# 5. Publication and historical evidence tests
# ============================================================

def test_first_publication(
    tmp_path,
    rendered_figures,
):
    result = viz.publish_figures(
        tmp_path,
        rendered_figures,
    )

    assert len(result["created_files"]) == 7
    assert result["reused_files"] == []

    assert len(list(tmp_path.glob("*.png"))) == 7


def test_identical_publication_reused(
    tmp_path,
    rendered_figures,
):
    viz.publish_figures(
        tmp_path,
        rendered_figures,
    )

    before = viz._snapshot(tmp_path)

    result = viz.publish_figures(
        tmp_path,
        rendered_figures,
    )

    assert result["created_files"] == []
    assert len(result["reused_files"]) == 7

    assert viz._snapshot(tmp_path) == before


def test_partial_publication_resume(
    tmp_path,
    rendered_figures,
):
    filename = viz.FIGURE_NAMES[0]

    path = tmp_path / filename

    path.write_bytes(
        rendered_figures[filename]
    )

    before = path.stat().st_mtime_ns

    result = viz.publish_figures(
        tmp_path,
        rendered_figures,
    )

    assert len(result["created_files"]) == 6
    assert result["reused_files"] == [filename]

    assert path.stat().st_mtime_ns == before


def test_conflicting_figure_rejected(
    tmp_path,
    rendered_figures,
):
    filename = viz.FIGURE_NAMES[-1]

    (tmp_path / filename).write_bytes(
        b"existing conflicting figure"
    )

    before = viz._snapshot(tmp_path)

    with pytest.raises(ValueError):
        viz.publish_figures(
            tmp_path,
            rendered_figures,
        )

    assert viz._snapshot(tmp_path) == before


def test_historical_files_preserved(
    tmp_path,
    rendered_figures,
):
    historical = {
        "results.csv": b"historical results",
        "search_results.json": b"historical search evidence",
        "actual_vs_predicted.png": b"historical image",
    }

    for name, content in historical.items():
        (tmp_path / name).write_bytes(content)

    before = viz._snapshot(tmp_path)

    viz.publish_figures(
        tmp_path,
        rendered_figures,
    )

    after = viz._snapshot(tmp_path)

    for name, identity in before.items():
        assert after[name] == identity

    assert len(after) == len(before) + 7


def test_missing_figure_rejected(
    tmp_path,
    rendered_figures,
):
    incomplete = dict(rendered_figures)

    incomplete.pop(viz.FIGURE_NAMES[0])

    with pytest.raises(ValueError):
        viz.publish_figures(
            tmp_path,
            incomplete,
        )

    assert not list(tmp_path.iterdir())


def test_publication_rollback(
    tmp_path,
    rendered_figures,
    monkeypatch,
):
    historical = tmp_path / "results.csv"

    historical.write_bytes(b"protected data")

    before = viz._snapshot(tmp_path)

    original_open = Path.open

    failing_name = viz.FIGURE_NAMES[2]

    def failing_open(self, mode="r", *args, **kwargs):
        if self.name == failing_name and mode == "xb":
            raise OSError("Simulated publication failure")

        return original_open(
            self,
            mode,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        Path,
        "open",
        failing_open,
    )

    with pytest.raises(OSError):
        viz.publish_figures(
            tmp_path,
            rendered_figures,
        )

    assert viz._snapshot(tmp_path) == before


# ============================================================
# 6. Final-test and selection guards
# ============================================================

def test_final_test_lock_required(tmp_path):
    config = {
        "evaluation": {
            "final_test_locked": False,
        },
    }

    with pytest.raises(ValueError):
        viz._require_protected_state(
            config,
            tmp_path,
        )


def test_existing_selection_rejected(tmp_path):
    config = {
        "evaluation": {
            "final_test_locked": True,
        },
    }

    (tmp_path / "selection.json").write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        viz._require_protected_state(
            config,
            tmp_path,
        )


def test_valid_protected_state(tmp_path):
    config = {
        "evaluation": {
            "final_test_locked": True,
        },
    }

    viz._require_protected_state(
        config,
        tmp_path,
    )
