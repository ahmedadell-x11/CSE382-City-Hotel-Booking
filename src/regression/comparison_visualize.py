
"""Generate regression comparison figures from verified development evidence."""

from __future__ import annotations

import argparse
import csv
import io
import math
import subprocess
import sys

from collections import Counter
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from PIL import Image

from src.regression import tuning_summary
from src.utils.config import load_config_for_tasks


# ============================================================
# 1. Visualization contracts
# ============================================================

MODEL_ORDER = (
    "ridge",
    "decision_tree",
    "random_forest",
)

CONFIGURATION_ORDER = (
    "baseline",
    "tuned",
)

SPLIT_ORDER = (
    "train",
    "cv",
    "validation",
)

MODEL_LABELS = {
    "ridge": "Ridge",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}

CONFIGURATION_COLORS = {
    "baseline": "#4477AA",
    "tuned": "#EE7733",
}

SPLIT_COLORS = {
    "train": "#4477AA",
    "cv": "#228833",
    "validation": "#EE7733",
}

METRIC_COLORS = {
    "mae": "#4477AA",
    "mse": "#EE7733",
    "rmse": "#228833",
}

DPI = 300

FIGURE_NAMES = (
    "comparison_mae_by_split.png",
    "comparison_validation_metrics.png",
    "comparison_generalization_gaps.png",
    "comparison_accuracy_runtime.png",
    "comparison_tuning_improvements.png",
    "comparison_search_candidates.png",
    "comparison_validation_ranking.png",
)

SOURCE_COUNTS = {
    "model_performance_summary.csv": 18,
    "baseline_tuned_comparison.csv": 9,
    "generalization_summary.csv": 6,
    "validation_ranking.csv": 6,
    "tuning_search_summary.csv": 3,
    "tuning_candidate_summary.csv": 34,
    "tuning_runtime_summary.csv": 3,
}

CANDIDATE_COUNTS = {
    "ridge": 10,
    "decision_tree": 12,
    "random_forest": 12,
}

COMMON_COLUMNS = {
    "task",
    "model",
    "representation",
    "seed",
    "split_hash",
}

REQUIRED_COLUMNS = {
    "model_performance_summary.csv": {
        "configuration",
        "evaluation_split",
        "mae",
        "mse",
        "rmse",
        "r2",
        "training_time_seconds",
        "runtime_definition",
    },
    "baseline_tuned_comparison.csv": {
        "evaluation_split",
        "mae_percent_improvement",
        "mse_percent_improvement",
        "rmse_percent_improvement",
    },
    "generalization_summary.csv": {
        "configuration",
        "cv_train_mae_gap",
        "validation_train_mae_gap",
    },
    "validation_ranking.csv": {
        "rank",
        "configuration",
        "validation_mae",
        "validation_mse",
        "validation_rmse",
        "validation_r2",
        "cv_mae",
        "full_fit_seconds",
        "ranking_metric",
        "ranking_scope",
        "selection_frozen",
    },
    "tuning_search_summary.csv": {
        "winning_candidate",
        "baseline_cv_mae",
        "best_cv_mae",
        "best_cv_mae_std",
        "evaluated_candidates",
        "successful_candidates",
        "failed_candidates",
        "optimization_metric",
    },
    "tuning_candidate_summary.csv": {
        "candidate_number",
        "mean_cv_mae",
        "std_cv_mae",
        "status",
        "is_winner",
        "optimization_metric",
    },
    "tuning_runtime_summary.csv": {
        "baseline_full_fit_seconds",
        "tuned_full_fit_seconds",
        "search_wall_seconds",
    },
}

PLOT_SETTINGS = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "legend.frameon": False,
}


# ============================================================
# 2. Evidence validation helpers
# ============================================================

def _number(value, label, *, nonnegative=False):
    """Convert a CSV value to a finite number."""

    if isinstance(value, bool):
        raise ValueError(f"Invalid numeric value: {label}")

    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid numeric value: {label}"
        ) from exc

    if not math.isfinite(result):
        raise ValueError(f"Non-finite value: {label}")

    if nonnegative and result < 0:
        raise ValueError(f"Negative value: {label}")

    return result


def _integer(value, label):
    result = _number(
        value,
        label,
        nonnegative=True,
    )

    if not result.is_integer():
        raise ValueError(f"Expected integer: {label}")

    return int(result)


def _boolean(value, label):
    """Read explicitly serialized Boolean values."""

    text = str(value).strip().lower()

    if text == "true":
        return True

    if text == "false":
        return False

    raise ValueError(f"Invalid Boolean: {label}")


def _require_close(actual, expected, label):
    """Require agreement between independently stored values."""

    if not math.isclose(
        actual,
        expected,
        rel_tol=1e-10,
        abs_tol=1e-10,
    ):
        raise ValueError(
            f"Inconsistent evidence: {label}"
        )


def _snapshot(directory):
    """Record exact output bytes and modification timestamps."""

    directory = Path(directory)

    return {
        path.relative_to(directory).as_posix(): (
            sha256(path.read_bytes()).hexdigest(),
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in directory.rglob("*")
        if path.is_file()
    }


def _require_protected_state(config, output):
    if config["evaluation"]["final_test_locked"] is not True:
        raise ValueError("Final test must remain locked.")

    if (Path(output) / "selection.json").exists():
        raise ValueError(
            "Comparison figures require unfrozen selection."
        )


def _read_table(path, expected_rows, required_columns):
    """Load a CSV table without silently accepting malformed rows."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)

        columns = reader.fieldnames

        if not columns:
            raise ValueError(f"Missing header: {path.name}")

        if len(columns) != len(set(columns)):
            raise ValueError(
                f"Duplicate columns: {path.name}"
            )

        if not required_columns.issubset(columns):
            raise ValueError(
                f"Missing required columns: {path.name}"
            )

        rows = list(reader)

    if len(rows) != expected_rows:
        raise ValueError(
            f"Unexpected row count: {path.name}"
        )

    for row in rows:
        if None in row or any(
            value is None for value in row.values()
        ):
            raise ValueError(
                f"Malformed CSV row: {path.name}"
            )

    return rows


def _index_rows(rows, fields, expected_keys):
    """Build a unique index and verify complete key coverage."""

    indexed = {}

    for row in rows:
        key = tuple(row[field] for field in fields)

        if key in indexed:
            raise ValueError(f"Duplicate record: {key}")

        indexed[key] = row

    if set(indexed) != set(expected_keys):
        raise ValueError("Unexpected or missing record keys.")

    return indexed


def _metric(row, name):
    return _number(
        row[name],
        name,
        nonnegative=name in {"mae", "mse", "rmse"},
    )


def _percent_improvement(baseline, tuned):
    if baseline == 0:
        return None

    return 100.0 * (baseline - tuned) / baseline


# ============================================================
# 3. Load and validate plotting data
# ============================================================

def load_plot_data(output, split_hash, seed):
    """Load seven tables and verify cross-table consistency."""

    output = Path(output)

    tables = {}

    for filename, count in SOURCE_COUNTS.items():
        rows = _read_table(
            output / filename,
            count,
            COMMON_COLUMNS | REQUIRED_COLUMNS[filename],
        )

        for row in rows:
            if row["task"] != "regression":
                raise ValueError("Unexpected task.")

            if row["representation"] != "original":
                raise ValueError("Unexpected representation.")

            if row["model"] not in MODEL_ORDER:
                raise ValueError("Unexpected model.")

            if row["split_hash"] != split_hash:
                raise ValueError("Inconsistent split identity.")

            if _integer(row["seed"], "seed") != seed:
                raise ValueError("Inconsistent random seed.")

        tables[filename] = rows

    performance = _index_rows(
        tables["model_performance_summary.csv"],
        ("model", "configuration", "evaluation_split"),
        {
            (model, configuration, split)
            for model in MODEL_ORDER
            for configuration in CONFIGURATION_ORDER
            for split in SPLIT_ORDER
        },
    )

    comparisons = _index_rows(
        tables["baseline_tuned_comparison.csv"],
        ("model", "evaluation_split"),
        {
            (model, split)
            for model in MODEL_ORDER
            for split in SPLIT_ORDER
        },
    )

    generalization = _index_rows(
        tables["generalization_summary.csv"],
        ("model", "configuration"),
        {
            (model, configuration)
            for model in MODEL_ORDER
            for configuration in CONFIGURATION_ORDER
        },
    )

    ranking = _index_rows(
        tables["validation_ranking.csv"],
        ("model", "configuration"),
        {
            (model, configuration)
            for model in MODEL_ORDER
            for configuration in CONFIGURATION_ORDER
        },
    )

    searches = _index_rows(
        tables["tuning_search_summary.csv"],
        ("model",),
        {(model,) for model in MODEL_ORDER},
    )

    runtimes = _index_rows(
        tables["tuning_runtime_summary.csv"],
        ("model",),
        {(model,) for model in MODEL_ORDER},
    )

    candidates = {
        model: []
        for model in MODEL_ORDER
    }

    for row in tables["tuning_candidate_summary.csv"]:
        candidates[row["model"]].append(row)

    # Validate performance metrics and runtime definitions.

    for key, row in performance.items():
        model, configuration, split = key

        for metric in ("mae", "mse", "rmse", "r2"):
            _metric(row, metric)

        _number(
            row["training_time_seconds"],
            "training time",
            nonnegative=True,
        )

        expected_definition = (
            "sum_of_cross_validation_fold_fit_times"
            if split == "cv"
            else "same_full_training_fit_time"
        )

        if row["runtime_definition"] != expected_definition:
            raise ValueError("Invalid runtime definition.")

    for model in MODEL_ORDER:
        for configuration in CONFIGURATION_ORDER:
            train = performance[
                model, configuration, "train"
            ]

            cv = performance[
                model, configuration, "cv"
            ]

            validation = performance[
                model, configuration, "validation"
            ]

            _require_close(
                _number(
                    train["training_time_seconds"],
                    "train runtime",
                ),
                _number(
                    validation["training_time_seconds"],
                    "validation runtime",
                ),
                "shared full-fit runtime",
            )

            gap = generalization[model, configuration]

            _require_close(
                _number(
                    gap["cv_train_mae_gap"],
                    "CV MAE gap",
                ),
                _metric(cv, "mae") - _metric(train, "mae"),
                "CV MAE gap",
            )

            _require_close(
                _number(
                    gap["validation_train_mae_gap"],
                    "validation MAE gap",
                ),
                _metric(validation, "mae")
                - _metric(train, "mae"),
                "validation MAE gap",
            )

            ranked = ranking[model, configuration]

            if ranked["ranking_metric"] != "validation_mae":
                raise ValueError("Invalid ranking metric.")

            if ranked["ranking_scope"] != (
                "original_representation_development_only"
            ):
                raise ValueError("Invalid ranking scope.")

            if _boolean(
                ranked["selection_frozen"],
                "selection_frozen",
            ):
                raise ValueError("Ranking must be preliminary.")

            for metric in ("mae", "mse", "rmse", "r2"):
                _require_close(
                    _number(
                        ranked[f"validation_{metric}"],
                        f"ranked {metric}",
                    ),
                    _metric(validation, metric),
                    f"ranking {metric}",
                )

            _require_close(
                _number(ranked["cv_mae"], "ranked CV MAE"),
                _metric(cv, "mae"),
                "ranking CV MAE",
            )

            full_fit = _number(
                ranked["full_fit_seconds"],
                "full-fit runtime",
                nonnegative=True,
            )

            if full_fit <= 0:
                raise ValueError(
                    "Logarithmic runtime requires positive values."
                )

            _require_close(
                full_fit,
                _number(
                    train["training_time_seconds"],
                    "train runtime",
                ),
                "ranking runtime",
            )

            _require_close(
                full_fit,
                _number(
                    runtimes[(model,)][
                        f"{configuration}_full_fit_seconds"
                    ],
                    "runtime summary",
                ),
                "runtime summary",
            )

    # Validate baseline-versus-tuned improvement percentages.

    for (model, split), row in comparisons.items():
        baseline = performance[
            model, "baseline", split
        ]

        tuned = performance[
            model, "tuned", split
        ]

        for metric in ("mae", "mse", "rmse"):
            expected = _percent_improvement(
                _metric(baseline, metric),
                _metric(tuned, metric),
            )

            recorded = row[f"{metric}_percent_improvement"]

            if expected is None:
                if recorded != "":
                    raise ValueError(
                        "Undefined improvement must be blank."
                    )
            else:
                _require_close(
                    _number(recorded, "percentage improvement"),
                    expected,
                    "percentage improvement",
                )

    # Validate preliminary competition ranking.

    ranking_rows = sorted(
        ranking.values(),
        key=lambda row: (
            _number(
                row["validation_mae"],
                "validation MAE",
            ),
            MODEL_ORDER.index(row["model"]),
            CONFIGURATION_ORDER.index(
                row["configuration"]
            ),
        ),
    )

    previous_score = None
    previous_rank = None

    for position, row in enumerate(ranking_rows, start=1):
        score = _number(
            row["validation_mae"],
            "validation MAE",
        )

        expected_rank = (
            previous_rank
            if score == previous_score
            else position
        )

        if _integer(row["rank"], "rank") != expected_rank:
            raise ValueError("Incorrect validation ranking.")

        previous_score = score
        previous_rank = expected_rank

    # Validate candidate scores and recorded search winners.

    for model in MODEL_ORDER:
        rows = candidates[model]
        search = searches[(model,)]

        expected_count = CANDIDATE_COUNTS[model]

        if len(rows) != expected_count:
            raise ValueError("Unexpected candidate count.")

        if _integer(
            search["evaluated_candidates"],
            "evaluated candidates",
        ) != expected_count:
            raise ValueError("Inconsistent candidate count.")

        if _integer(
            search["successful_candidates"],
            "successful candidates",
        ) != expected_count:
            raise ValueError("Incomplete successful search.")

        if _integer(
            search["failed_candidates"],
            "failed candidates",
        ) != 0:
            raise ValueError("Unexpected failed candidates.")

        if search["optimization_metric"] != "mae":
            raise ValueError("Unexpected optimization metric.")

        numbers = [
            _integer(
                row["candidate_number"],
                "candidate number",
            )
            for row in rows
        ]

        if set(numbers) != set(
            range(1, expected_count + 1)
        ):
            raise ValueError("Invalid candidate numbering.")

        if len(numbers) != len(set(numbers)):
            raise ValueError("Duplicate candidate numbering.")

        winners = []

        for row in rows:
            if row["status"] != "ok":
                raise ValueError("Unexpected candidate status.")

            if row["optimization_metric"] != "mae":
                raise ValueError(
                    "Unexpected candidate optimization metric."
                )

            _number(
                row["mean_cv_mae"],
                "candidate MAE",
                nonnegative=True,
            )

            _number(
                row["std_cv_mae"],
                "candidate standard deviation",
                nonnegative=True,
            )

            if _boolean(row["is_winner"], "is_winner"):
                winners.append(row)

        if len(winners) != 1:
            raise ValueError("Expected exactly one winner.")

        winner = winners[0]

        if _integer(
            winner["candidate_number"],
            "winner number",
        ) != _integer(
            search["winning_candidate"],
            "recorded winner",
        ):
            raise ValueError("Inconsistent search winner.")

        winner_score = _number(
            winner["mean_cv_mae"],
            "winner MAE",
        )

        _require_close(
            winner_score,
            min(
                _number(
                    row["mean_cv_mae"],
                    "candidate MAE",
                )
                for row in rows
            ),
            "optimal candidate",
        )

        _require_close(
            winner_score,
            _number(
                search["best_cv_mae"],
                "best search MAE",
            ),
            "search winner score",
        )

        _require_close(
            _number(
                winner["std_cv_mae"],
                "winner standard deviation",
            ),
            _number(
                search["best_cv_mae_std"],
                "best search standard deviation",
            ),
            "winner standard deviation",
        )

        _require_close(
            winner_score,
            _metric(
                performance[model, "tuned", "cv"],
                "mae",
            ),
            "tuned cross-validation MAE",
        )

        _require_close(
            _number(
                search["baseline_cv_mae"],
                "baseline search MAE",
            ),
            _metric(
                performance[model, "baseline", "cv"],
                "mae",
            ),
            "baseline cross-validation MAE",
        )

        _number(
            runtimes[(model,)]["search_wall_seconds"],
            "search wall time",
            nonnegative=True,
        )

        candidates[model] = sorted(
            rows,
            key=lambda row: int(row["candidate_number"]),
        )

    return {
        "performance": performance,
        "comparisons": comparisons,
        "generalization": generalization,
        "ranking": ranking_rows,
        "searches": searches,
        "candidates": candidates,
        "runtimes": runtimes,
        "split_hash": split_hash,
        "seed": seed,
    }


# ============================================================
# 4. Shared plotting helpers
# ============================================================

def _style_axis(ax, *, zero=False):
    ax.grid(
        axis="y",
        alpha=0.22,
        linewidth=0.7,
    )

    if zero:
        ax.axhline(
            0,
            color="#333333",
            linewidth=0.8,
        )

    ax.margins(y=0.15)


def _model_ticks(ax):
    positions = np.arange(len(MODEL_ORDER))

    ax.set_xticks(
        positions,
        [MODEL_LABELS[m] for m in MODEL_ORDER],
    )

    return positions


def _grouped_configuration_bars(
    ax,
    baseline,
    tuned,
    *,
    fmt="%.2f",
):
    x = _model_ticks(ax)
    width = 0.34

    for offset, name, values in (
        (-width / 2, "baseline", baseline),
        (width / 2, "tuned", tuned),
    ):
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=CONFIGURATION_COLORS[name],
            label=name.title(),
        )

        ax.bar_label(
            bars,
            fmt=fmt,
            padding=3,
            fontsize=8,
        )

    _style_axis(ax, zero=True)


def _footer(fig, text=None):
    fig.text(
        0.5,
        0.015,
        text or (
            "Original representation | Development data only"
            " | Final test locked"
        ),
        ha="center",
        fontsize=8,
        color="#555555",
    )


def _finish(fig, title, footer=None):
    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
    )

    _footer(fig, footer)

    fig.tight_layout(
        rect=(0.02, 0.06, 0.98, 0.93)
    )

    return fig


# ============================================================
# 5. Figure 1: MAE across development splits
# ============================================================

def plot_mae_by_split(data):
    fig, ax = plt.subplots(figsize=(11, 5.5))

    configurations = [
        (model, configuration)
        for model in MODEL_ORDER
        for configuration in CONFIGURATION_ORDER
    ]

    x = np.arange(len(configurations))
    width = 0.25

    performance = data["performance"]

    for index, split in enumerate(SPLIT_ORDER):
        values = [
            _metric(
                performance[model, configuration, split],
                "mae",
            )
            for model, configuration in configurations
        ]

        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width=width,
            label=split.upper(),
            color=SPLIT_COLORS[split],
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=7,
            padding=2,
        )

    ax.set_xticks(
        x,
        [
            f"{MODEL_LABELS[m]}\n{c.title()}"
            for m, c in configurations
        ],
    )

    ax.set_ylabel("MAE (ADR units)")
    ax.set_ylim(bottom=0)

    _style_axis(ax)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        ncol=3,
    )

    return _finish(
        fig,
        "Regression MAE Across Development Splits",
    )


# ============================================================
# 6. Figure 2: Validation metrics
# ============================================================

def plot_validation_metrics(data):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 8),
    )

    performance = data["performance"]

    titles = {
        "mae": "MAE - lower is better",
        "mse": "MSE - lower is better",
        "rmse": "RMSE - lower is better",
        "r2": "R-squared - higher is better",
    }

    units = {
        "mae": "ADR units",
        "mse": "Squared ADR units",
        "rmse": "ADR units",
        "r2": "R-squared",
    }

    for ax, metric in zip(
        axes.flat,
        ("mae", "mse", "rmse", "r2"),
    ):
        baseline = [
            _metric(
                performance[m, "baseline", "validation"],
                metric,
            )
            for m in MODEL_ORDER
        ]

        tuned = [
            _metric(
                performance[m, "tuned", "validation"],
                metric,
            )
            for m in MODEL_ORDER
        ]

        _grouped_configuration_bars(
            ax,
            baseline,
            tuned,
            fmt="%.3f" if metric == "r2" else "%.2f",
        )

        ax.set_title(titles[metric])
        ax.set_ylabel(units[metric])

        if metric != "r2":
            ax.set_ylim(bottom=0)

    axes[0, 0].legend(loc="best")

    return _finish(
        fig,
        "Baseline Versus Tuned Validation Performance",
    )


# ============================================================
# 7. Figure 3: Generalization gaps
# ============================================================

def plot_generalization_gaps(data):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11, 5.5),
        sharey=True,
    )

    generalization = data["generalization"]

    panels = (
        (
            "cv_train_mae_gap",
            "CV MAE minus training MAE",
        ),
        (
            "validation_train_mae_gap",
            "Validation MAE minus training MAE",
        ),
    )

    for ax, (field, title) in zip(axes, panels):
        baseline = [
            _number(
                generalization[m, "baseline"][field],
                field,
            )
            for m in MODEL_ORDER
        ]

        tuned = [
            _number(
                generalization[m, "tuned"][field],
                field,
            )
            for m in MODEL_ORDER
        ]

        _grouped_configuration_bars(
            ax,
            baseline,
            tuned,
            fmt="%.3f",
        )

        ax.set_title(title)
        ax.set_ylabel("Signed MAE gap (ADR units)")

    axes[0].legend(loc="upper left")

    return _finish(
        fig,
        "Regression Generalization Gaps",
        (
            "Signed gaps are preserved. Positive gaps indicate"
            " higher error outside the training set."
        ),
    )


# ============================================================
# 8. Figure 4: Accuracy versus computational cost
# ============================================================

def plot_accuracy_runtime(data):
    fig, ax = plt.subplots(figsize=(10, 6))

    ranking = {
        (row["model"], row["configuration"]): row
        for row in data["ranking"]
    }

    offsets = {
        ("ridge", "baseline"): (-12, 12),
        ("ridge", "tuned"): (12, -18),
        ("decision_tree", "baseline"): (8, 12),
        ("decision_tree", "tuned"): (8, -18),
        ("random_forest", "baseline"): (-10, 14),
        ("random_forest", "tuned"): (-10, -20),
    }

    for model in MODEL_ORDER:
        points = []

        for configuration in CONFIGURATION_ORDER:
            row = ranking[model, configuration]

            runtime = _number(
                row["full_fit_seconds"],
                "full-fit runtime",
            )

            mae = _number(
                row["validation_mae"],
                "validation MAE",
            )

            points.append((runtime, mae))

            marker = (
                "o" if configuration == "baseline" else "s"
            )

            ax.scatter(
                runtime,
                mae,
                s=85,
                marker=marker,
                color=CONFIGURATION_COLORS[configuration],
                edgecolors="white",
                linewidths=0.8,
                zorder=3,
                label=(
                    configuration.title()
                    if model == MODEL_ORDER[0]
                    else None
                ),
            )

            offset = offsets[model, configuration]

            short_configuration = (
                "B" if configuration == "baseline" else "T"
            )

            ax.annotate(
                f"{MODEL_LABELS[model]} {short_configuration}",
                (runtime, mae),
                xytext=offset,
                textcoords="offset points",
                ha="right" if offset[0] < 0 else "left",
                fontsize=8,
            )

        ax.plot(
            [point[0] for point in points],
            [point[1] for point in points],
            linestyle="--",
            color="#777777",
            linewidth=1.0,
            alpha=0.7,
            zorder=1,
        )

    ax.set_xscale("log")

    ax.set_xlabel(
        "Full-training fit time (seconds, logarithmic scale)"
    )

    ax.set_ylabel("Validation MAE (ADR units)")

    ax.grid(
        True,
        which="major",
        alpha=0.25,
    )

    ax.margins(x=0.20, y=0.20)

    ax.legend(loc="best")

    return _finish(
        fig,
        "Predictive Accuracy Versus Full-Fit Runtime",
        (
            "Measured full-fit times exclude hyperparameter"
            " search. B = baseline; T = tuned."
        ),
    )


# ============================================================
# 9. Figure 5: Tuning improvements
# ============================================================

def plot_tuning_improvements(data):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5.5),
        sharey=True,
    )

    comparisons = data["comparisons"]

    for ax, split in zip(
        axes,
        ("cv", "validation"),
    ):
        x = _model_ticks(ax)
        width = 0.25

        for index, metric in enumerate(
            ("mae", "mse", "rmse")
        ):
            values = []
            undefined = []

            for model in MODEL_ORDER:
                raw = comparisons[model, split][
                    f"{metric}_percent_improvement"
                ]

                undefined.append(raw == "")

                values.append(
                    0.0 if raw == ""
                    else _number(raw, "error improvement")
                )

            bars = ax.bar(
                x + (index - 1) * width,
                values,
                width=width,
                label=metric.upper(),
                color=METRIC_COLORS[metric],
            )

            labels = [
                "N/A" if missing else f"{value:.2f}%"
                for value, missing in zip(values, undefined)
            ]

            ax.bar_label(
                bars,
                labels=labels,
                fontsize=7,
                padding=3,
            )

        ax.set_title(
            "Cross-validation"
            if split == "cv"
            else "Validation"
        )

        ax.set_ylabel("Error improvement (%)")

        _style_axis(ax, zero=True)

    axes[0].legend(loc="upper left")

    return _finish(
        fig,
        "Effect of Hyperparameter Tuning on Prediction Error",
        (
            "Positive = error reduction; negative = deterioration."
            " N/A = zero baseline denominator."
        ),
    )


# ============================================================
# 10. Figure 6: Hyperparameter search candidates
# ============================================================

def plot_search_candidates(data):
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 11),
    )

    for ax, model in zip(axes, MODEL_ORDER):
        rows = data["candidates"][model]
        search = data["searches"][(model,)]

        numbers = [
            int(row["candidate_number"])
            for row in rows
        ]

        means = [
            _number(row["mean_cv_mae"], "candidate MAE")
            for row in rows
        ]

        deviations = [
            _number(row["std_cv_mae"], "fold deviation")
            for row in rows
        ]

        winner = int(search["winning_candidate"])

        winner_index = numbers.index(winner)

        ax.errorbar(
            numbers,
            means,
            yerr=deviations,
            fmt="o",
            markersize=5,
            color="#4477AA",
            ecolor="#9AAFC4",
            elinewidth=1.0,
            capsize=3,
            label="Mean CV MAE +/- fold SD",
        )

        ax.scatter(
            winner,
            means[winner_index],
            marker="*",
            s=180,
            color="#EE7733",
            edgecolors="#333333",
            linewidths=0.6,
            zorder=4,
            label=f"Winner #{winner}",
        )

        ax.axhline(
            _number(
                search["baseline_cv_mae"],
                "baseline CV MAE",
            ),
            color="#555555",
            linestyle="--",
            linewidth=1.0,
            label="Baseline CV MAE",
        )

        ax.set_title(MODEL_LABELS[model])
        ax.set_xlabel("Candidate number")
        ax.set_ylabel("Mean CV MAE")

        ax.set_xticks(numbers)

        _style_axis(ax)

        ax.legend(
            loc="best",
            fontsize=8,
        )

    return _finish(
        fig,
        "Hyperparameter Search Candidate Performance",
        (
            "Error bars show standard deviation across CV folds,"
            " not confidence intervals. Candidate order is enumeration."
        ),
    )


# ============================================================
# 11. Figure 7: Preliminary ranking
# ============================================================

def plot_validation_ranking(data):
    fig, ax = plt.subplots(figsize=(10, 5.5))

    rows = data["ranking"]

    labels = [
        f"{row['rank']}. "
        f"{MODEL_LABELS[row['model']]} "
        f"{row['configuration'].title()}"
        for row in rows
    ]

    values = [
        _number(
            row["validation_mae"],
            "validation MAE",
        )
        for row in rows
    ]

    colors = [
        CONFIGURATION_COLORS[row["configuration"]]
        for row in rows
    ]

    positions = np.arange(len(rows))

    bars = ax.barh(
        positions,
        values,
        color=colors,
        height=0.58,
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=5,
        fontsize=9,
    )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()

    ax.set_xlim(
        0,
        max(values) * 1.20,
    )

    ax.set_xlabel("Validation MAE (lower is better)")

    ax.grid(
        axis="x",
        alpha=0.22,
    )

    return _finish(
        fig,
        "Preliminary Validation Ranking",
        (
            "Original representation only. Ties share rank."
            " This is not the final model selection."
        ),
    )


PLOT_FUNCTIONS = {
    FIGURE_NAMES[0]: plot_mae_by_split,
    FIGURE_NAMES[1]: plot_validation_metrics,
    FIGURE_NAMES[2]: plot_generalization_gaps,
    FIGURE_NAMES[3]: plot_accuracy_runtime,
    FIGURE_NAMES[4]: plot_tuning_improvements,
    FIGURE_NAMES[5]: plot_search_candidates,
    FIGURE_NAMES[6]: plot_validation_ranking,
}


# ============================================================
# 12. PNG serialization and validation
# ============================================================

def validate_png(content):
    """Validate rendered image format, size and resolution."""

    if not isinstance(content, bytes):
        raise ValueError("Expected PNG bytes.")

    with Image.open(io.BytesIO(content)) as image:
        if image.format != "PNG":
            raise ValueError("Expected PNG image.")

        width, height = image.size

        if width < 1000 or height < 1000:
            raise ValueError("Insufficient image dimensions.")

        dpi = image.info.get("dpi")

        if not dpi or any(
            not math.isclose(
                value,
                DPI,
                abs_tol=0.1,
            )
            for value in dpi
        ):
            raise ValueError("Incorrect image resolution.")

        image.verify()

    # Reopen because verify() invalidates the decoder state.

    with Image.open(io.BytesIO(content)) as image:
        image.load()

        return {
            "width": image.width,
            "height": image.height,
            "size_bytes": len(content),
            "sha256": sha256(content).hexdigest(),
        }


def render_figures(data):
    """Render every figure in memory before publishing files."""

    rendered = {}

    initial_figures = set(plt.get_fignums())

    try:
        with plt.rc_context(PLOT_SETTINGS):
            for filename in FIGURE_NAMES:
                figure = PLOT_FUNCTIONS[filename](data)

                try:
                    buffer = io.BytesIO()

                    figure.savefig(
                        buffer,
                        format="png",
                        dpi=DPI,
                        facecolor="white",
                        metadata={
                            "Software": (
                                "CSE382 Regression Comparison"
                            )
                        },
                    )

                    content = buffer.getvalue()

                    validate_png(content)

                    rendered[filename] = content

                finally:
                    plt.close(figure)

    finally:
        # Also close figures if a plotting function fails before
        # returning its Figure object.

        for number in (
            set(plt.get_fignums()) - initial_figures
        ):
            plt.close(number)

    return rendered


# ============================================================
# 13. Safe and resumable figure publication
# ============================================================

def publish_figures(output, rendered):
    """Create new figures without overwriting existing evidence."""

    output = Path(output)

    if not output.is_dir():
        raise ValueError("Output directory does not exist.")

    if set(rendered) != set(FIGURE_NAMES):
        raise ValueError("Unexpected figure collection.")

    # Complete preflight verification before writing any file.

    created = []
    reused = []

    for filename in FIGURE_NAMES:
        content = rendered[filename]

        validate_png(content)

        destination = output / filename

        if destination.exists():
            if not destination.is_file():
                raise ValueError(
                    f"Invalid destination: {filename}"
                )

            if destination.read_bytes() != content:
                raise ValueError(
                    f"Conflicting existing figure: {filename}"
                )

            reused.append(filename)

    try:
        for filename in FIGURE_NAMES:
            if filename in reused:
                continue

            destination = output / filename

            with destination.open("xb") as handle:
                created.append(filename)

                handle.write(rendered[filename])

            if destination.read_bytes() != rendered[filename]:
                raise IOError(
                    f"Figure verification failed: {filename}"
                )

        for filename in FIGURE_NAMES:
            if (
                output / filename
            ).read_bytes() != rendered[filename]:
                raise IOError(
                    f"Published figure differs: {filename}"
                )

    except BaseException:
        # Roll back only files created by this invocation.

        for filename in created:
            (output / filename).unlink(missing_ok=True)

        raise

    return {
        "created_files": created,
        "reused_files": reused,
    }


# ============================================================
# 14. Official visualization workflow
# ============================================================

def run_comparison_visualization():
    """Generate figures using the official regression config."""

    config = load_config_for_tasks(["regression"])

    evidence = tuning_summary.load_verified_evidence(config)

    output = Path(evidence["output_directory"]).resolve()

    _require_protected_state(config, output)

    before = _snapshot(output)

    # Require all seven source CSVs before invoking existing
    # summary-generation workflows. Missing evidence is not
    # automatically generated by this visualization module.

    for filename in SOURCE_COUNTS:
        if not (output / filename).is_file():
            raise FileNotFoundError(output / filename)

    # Verify official tuning summary consistency.

    summary_result = tuning_summary.run_tuning_summary(
        config
    )

    if summary_result["created_files"]:
        raise RuntimeError(
            "Unexpected tuning summary publication."
        )

    if set(summary_result["reused_files"]) != set(
        tuning_summary.SUMMARY_SCHEMAS
    ):
        raise RuntimeError(
            "Incomplete tuning summary verification."
        )

    # Reuse the already verified comparison CLI rather than
    # depending on undocumented private functions.

    comparison = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.regression.compare",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    if (
        "Created files: 0" not in comparison.stdout
        or "Reused files: 4" not in comparison.stdout
        or "Total comparison rows: 39"
        not in comparison.stdout
    ):
        raise RuntimeError(
            "Comparison evidence could not be verified."
        )

    if _snapshot(output) != before:
        raise RuntimeError(
            "Historical outputs changed during verification."
        )

    data = load_plot_data(
        output,
        split_hash=evidence["split_hash"],
        seed=evidence["seed"],
    )

    rendered = render_figures(data)

    _require_protected_state(config, output)

    if _snapshot(output) != before:
        raise RuntimeError(
            "Historical outputs changed during rendering."
        )

    publication = publish_figures(
        output,
        rendered,
    )

    after = _snapshot(output)

    expected_files = set(before) | set(FIGURE_NAMES)

    if (
        set(after) != expected_files
        or any(
            after[name] != identity
            for name, identity in before.items()
        )
    ):
        # Preserve all historical files and remove only figures
        # created by this invocation.

        for filename in publication["created_files"]:
            (output / filename).unlink(missing_ok=True)

        raise RuntimeError(
            "Historical evidence integrity violation."
        )

    _require_protected_state(config, output)

    return {
        **publication,
        "output_directory": output,
        "split_hash": data["split_hash"],
        "figures": {
            name: validate_png(content)
            for name, content in rendered.items()
        },
        "total_figures": len(rendered),
    }


# ============================================================
# 15. Command-line entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate regression comparison figures from "
            "verified development evidence."
        )
    )

    parser.parse_args()

    result = run_comparison_visualization()

    print("=== REGRESSION COMPARISON FIGURES ===")

    print("Output directory:", result["output_directory"])
    print("Split hash:", result["split_hash"])

    for name, metadata in result["figures"].items():
        print(f"\n{name}")

        print(
            f"  Dimensions: {metadata['width']} x "
            f"{metadata['height']}"
        )

        print("  Size:", metadata["size_bytes"], "bytes")
        print("  SHA256:", metadata["sha256"])

    print("\nCreated files:", len(result["created_files"]))
    print("Reused files:", len(result["reused_files"]))
    print("Total figures:", result["total_figures"])

    print("Final model selection: NOT FROZEN")
    print("Final test: LOCKED")


if __name__ == "__main__":
    main()
