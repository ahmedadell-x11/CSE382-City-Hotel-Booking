"""Generate preliminary regression figures and residual diagnostics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import (
    PredefinedSplit,
    cross_validate,
)

from src.utils.config import load_config_for_tasks
from src.data.splits import get_task_data, load_splits
from src.evaluation.metrics import regression_metrics
from src.regression.train import train_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _summarize_residuals(
    actual,
    predicted,
    split: str,
) -> dict:
    """Summarize residuals and extreme-error contributions."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    residuals = actual - predicted
    absolute = np.abs(residuals)
    squared = residuals ** 2

    # Identify the largest 1% of absolute residuals.
    count = max(
        1,
        int(np.ceil(len(actual) * 0.01)),
    )

    order = np.argsort(
        -absolute,
        kind="stable",
    )

    largest = order[:count]

    total_squared_error = float(squared.sum())

    top_share = (
        float(
            squared[largest].sum()
            / total_squared_error * 100
        )
        if total_squared_error > 0
        else 0.0
    )

    worst = int(order[0])

    return {
        "split": split,
        "samples": len(actual),
        "metrics": regression_metrics(
            actual,
            predicted,
        ),
        "target_statistics": {
            "min": float(actual.min()),
            "median": float(np.median(actual)),
            "mean": float(actual.mean()),
            "std": float(actual.std()),
            "p99": float(np.quantile(actual, 0.99)),
            "max": float(actual.max()),
        },
        "residual_statistics": {
            "mean": float(residuals.mean()),
            "median": float(np.median(residuals)),
            "std": float(residuals.std()),
            "min": float(residuals.min()),
            "max": float(residuals.max()),
            "absolute_p95": float(
                np.quantile(absolute, 0.95)
            ),
            "absolute_p99": float(
                np.quantile(absolute, 0.99)
            ),
            "max_absolute": float(absolute.max()),
        },
        "extreme_error_analysis": {
            "top_1_percent_count": count,
            "top_1_percent_squared_error_share": top_share,
            "largest_error_actual_adr": float(actual[worst]),
            "largest_error_predicted_adr": float(
                predicted[worst]
            ),
            "largest_error_residual": float(residuals[worst]),
            "negative_predictions": int(
                np.sum(predicted < 0)
            ),
        },
    }


def _save_figure(
    fig,
    directory: Path,
    filename: str,
) -> None:
    """Save a report-ready figure."""

    fig.tight_layout()

    fig.savefig(
        directory / filename,
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def _plot_actual_vs_predicted(
    actual,
    predicted,
    directory: Path,
) -> None:
    """Plot actual and predicted validation ADR."""

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        actual,
        predicted,
        s=9,
        alpha=0.30,
        color="#2563eb",
        edgecolors="none",
    )

    low = min(
        float(np.min(actual)),
        float(np.min(predicted)),
    )

    high = max(
        float(np.max(actual)),
        float(np.max(predicted)),
    )

    ax.plot(
        [low, high],
        [low, high],
        linestyle="--",
        color="#dc2626",
        label="Perfect prediction",
    )

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    ax.set_aspect("equal", adjustable="box")

    ax.set_title("Ridge Baseline: Actual vs. Predicted ADR")
    ax.set_xlabel("Actual ADR")
    ax.set_ylabel("Predicted ADR")
    ax.grid(alpha=0.2)
    ax.legend()

    _save_figure(
        fig,
        directory,
        "actual_vs_predicted.png",
    )


def _plot_residuals(
    actual,
    predicted,
    directory: Path,
) -> None:
    """Plot validation residuals against predicted ADR."""

    residuals = actual - predicted

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        predicted,
        residuals,
        s=9,
        alpha=0.30,
        color="#2563eb",
        edgecolors="none",
    )

    ax.axhline(
        0,
        color="#dc2626",
        linestyle="--",
        label="Zero residual",
    )

    ax.set_title("Ridge Baseline: Validation Residuals")
    ax.set_xlabel("Predicted ADR")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.grid(alpha=0.2)
    ax.legend()

    _save_figure(
        fig,
        directory,
        "residuals.png",
    )


def _plot_distribution(
    train_values,
    validation_values,
    directory: Path,
    *,
    title: str,
    xlabel: str,
    filename: str,
) -> None:
    """Compare full distributions and their central ranges."""

    train_values = np.asarray(train_values)
    validation_values = np.asarray(validation_values)

    combined = np.concatenate([
        train_values,
        validation_values,
    ])

    # Full range includes every observation.
    full_low = float(combined.min())
    full_high = float(combined.max())

    # Central range is only a visualization zoom.
    zoom_low, zoom_high = np.quantile(
        combined,
        [0.01, 0.99],
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    for ax, low, high, subtitle in [
        (
            axes[0],
            full_low,
            full_high,
            "Full range",
        ),
        (
            axes[1],
            float(zoom_low),
            float(zoom_high),
            "Central 1st-99th percentile",
        ),
    ]:

        if high <= low:
            low -= 0.5
            high += 0.5

        bins = np.linspace(low, high, 61)

        for values, label, color in [
            (
                train_values,
                "Training",
                "#2563eb",
            ),
            (
                validation_values,
                "Validation",
                "#d97706",
            ),
        ]:

            ax.hist(
                values,
                bins=bins,
                weights=np.full(
                    len(values),
                    100.0 / len(values),
                ),
                alpha=0.50,
                color=color,
                label=label,
            )

        ax.set_title(subtitle)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Percentage of partition per bin")
        ax.set_xlim(low, high)
        ax.grid(alpha=0.2)
        ax.legend()

    fig.suptitle(title, fontsize=14)

    _save_figure(fig, directory, filename)


def _analyze_cv_folds(
    pipeline,
    X,
    y,
    saved_train,
    config: dict,
) -> list[dict]:
    """Evaluate canonical folds using the official CV protocol."""

    if not X.index.equals(y.index):
        raise ValueError(
            "Training features and targets are misaligned."
        )

    if not np.array_equal(
        X.index.to_numpy(),
        saved_train["row_id"].to_numpy(),
    ):
        raise ValueError(
            "Training rows do not match canonical order."
        )

    fold_ids = saved_train["cv_fold"].to_numpy(
        dtype=int
    )

    expected_folds = config["evaluation"]["cv_folds"]

    if set(fold_ids) != set(range(expected_folds)):
        raise ValueError("Invalid canonical CV folds.")

    cv = PredefinedSplit(test_fold=fold_ids)

    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    # Match the official baseline CV execution protocol.
    # Scikit-learn independently clones and fits each pipeline.
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=config["evaluation"]["n_jobs"],
        error_score="raise",
        return_train_score=False,
        return_estimator=True,
    )

    records = []

    for position, (
        train_indices,
        held_out_indices,
    ) in enumerate(cv.split()):

        fold_number = int(
            fold_ids[held_out_indices[0]]
        )

        # Reuse the estimator fitted by cross_validate.
        fold_pipeline = scores["estimator"][position]

        actual = y.iloc[
            held_out_indices
        ].to_numpy(dtype=float)

        predicted = fold_pipeline.predict(
            X.iloc[held_out_indices]
        )

        summary = _summarize_residuals(
            actual,
            predicted,
            split=f"cv_fold_{fold_number}",
        )

        # Independently verify predictions against CV scores.
        expected_metrics = {
            "mae": float(-scores["test_mae"][position]),
            "mse": float(-scores["test_mse"][position]),
            "rmse": float(-scores["test_rmse"][position]),
            "r2": float(scores["test_r2"][position]),
        }

        for name, expected in expected_metrics.items():

            np.testing.assert_allclose(
                summary["metrics"][name],
                expected,
                rtol=1e-9,
                atol=1e-8,
                err_msg=(
                    f"Fold {fold_number}: "
                    f"{name} does not match CV scoring."
                ),
            )

        summary["fold"] = fold_number
        summary["fit_samples"] = len(train_indices)

        records.append(summary)

        print(
            f"Fold {fold_number}: "
            f"MAE={summary['metrics']['mae']:.4f}, "
            f"RMSE={summary['metrics']['rmse']:.4f}, "
            f"R2={summary['metrics']['r2']:.4f}",
            flush=True,
        )

    return records


def _plot_cv_metrics(
    records: list[dict],
    directory: Path,
) -> None:
    """Compare MAE and RMSE across canonical folds."""

    positions = np.arange(len(records))

    labels = [
        str(record["fold"])
        for record in records
    ]

    mae = [
        record["metrics"]["mae"]
        for record in records
    ]

    rmse = [
        record["metrics"]["rmse"]
        for record in records
    ]

    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        positions - width / 2,
        mae,
        width,
        label="MAE",
        color="#2563eb",
    )

    ax.bar(
        positions + width / 2,
        rmse,
        width,
        label="RMSE",
        color="#d97706",
    )

    ax.set_xticks(positions, labels)
    ax.set_xlabel("Canonical CV fold")
    ax.set_ylabel("ADR error")
    ax.set_title("Ridge Baseline: Individual CV Fold Errors")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()

    _save_figure(
        fig,
        directory,
        "cv_fold_metrics.png",
    )


def generate_diagnostics(config: dict) -> dict:
    """Generate figures using training and validation only."""

    if not config["evaluation"]["final_test_locked"]:
        raise PermissionError(
            "Preliminary analysis requires the final "
            "test set to remain locked."
        )

    directory = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "regression"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    saved = load_splits(config)

    X_train, y_train = get_task_data(
        "regression",
        "train",
        config,
    )

    X_val, y_val = get_task_data(
        "regression",
        "validation",
        config,
    )

    if not X_train.index.equals(y_train.index):
        raise ValueError("Training data are misaligned.")

    if not X_val.index.equals(y_val.index):
        raise ValueError("Validation data are misaligned.")

    if len(X_train.index.intersection(X_val.index)):
        raise ValueError(
            "Training and validation partitions overlap."
        )

    print(
        "Fitting Ridge baseline for diagnostics...",
        flush=True,
    )

    pipeline = train_model(
        "ridge",
        config,
        split="train",
    )

    train_actual = y_train.to_numpy(dtype=float)
    val_actual = y_val.to_numpy(dtype=float)

    train_predicted = pipeline.predict(X_train)
    val_predicted = pipeline.predict(X_val)

    train_summary = _summarize_residuals(
        train_actual,
        train_predicted,
        "train",
    )

    val_summary = _summarize_residuals(
        val_actual,
        val_predicted,
        "validation",
    )

    print(
        "Analyzing canonical CV folds...",
        flush=True,
    )

    fold_records = _analyze_cv_folds(
        pipeline,
        X_train,
        y_train,
        saved["train"],
        config,
    )

    cv_mean_metrics = {
        name: float(np.mean([
            record["metrics"][name]
            for record in fold_records
        ]))
        for name in ["mae", "mse", "rmse", "r2"]
    }

    diagnostics = {
        "task": "regression",
        "model": "ridge",
        "configuration": "baseline",
        "representation": "original",
        "residual_definition": "actual_minus_predicted",
        "parameters": pipeline.named_steps[
            "model"
        ].get_params(deep=False),
        "split_hash": saved["manifest"]["split_hash"],
        "seed": config["project"]["random_state"],
        "final_test_locked": True,
        "training": train_summary,
        "validation": val_summary,
        "cv_folds": fold_records,
        "cv_mean_metrics": cv_mean_metrics,
    }

    content = json.dumps(
        diagnostics,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"

    print("Generating regression figures...", flush=True)

    _plot_actual_vs_predicted(
        val_actual,
        val_predicted,
        directory,
    )

    _plot_residuals(
        val_actual,
        val_predicted,
        directory,
    )

    _plot_distribution(
        train_actual - train_predicted,
        val_actual - val_predicted,
        directory,
        title="Ridge Baseline: Residual Distributions",
        xlabel="Residual (actual - predicted)",
        filename="residual_distribution.png",
    )

    _plot_distribution(
        train_actual,
        val_actual,
        directory,
        title="Training and Validation ADR Distributions",
        xlabel="Actual ADR",
        filename="adr_distribution.png",
    )

    _plot_cv_metrics(
        fold_records,
        directory,
    )

    (directory / "residual_diagnostics.json").write_text(
        content,
        encoding="utf-8",
        newline="\n",
    )

    return diagnostics


def main() -> None:
    """Run preliminary regression diagnostics."""

    config = load_config_for_tasks(["regression"])

    result = generate_diagnostics(config)

    print("\nRegression diagnostics completed.")

    for split in ["training", "validation"]:

        summary = result[split]
        target = summary["target_statistics"]
        residual = summary["residual_statistics"]
        extreme = summary["extreme_error_analysis"]

        print(f"\n{split.upper()}")

        print("Samples:", summary["samples"])
        print("Maximum actual ADR:", target["max"])
        print("99th percentile ADR:", target["p99"])

        print(
            "MAE:",
            round(summary["metrics"]["mae"], 4),
        )

        print(
            "RMSE:",
            round(summary["metrics"]["rmse"], 4),
        )

        print(
            "Mean residual:",
            round(residual["mean"], 4),
        )

        print(
            "Maximum absolute residual:",
            round(residual["max_absolute"], 4),
        )

        print(
            "Largest-error actual ADR:",
            extreme["largest_error_actual_adr"],
        )

        print(
            "Largest-error predicted ADR:",
            round(
                extreme["largest_error_predicted_adr"],
                4,
            ),
        )

        print(
            "Top 1% squared-error contribution (%):",
            round(
                extreme[
                    "top_1_percent_squared_error_share"
                ],
                4,
            ),
        )

        print(
            "Negative predictions:",
            extreme["negative_predictions"],
        )

    print("\nMean CV metrics:")

    for name, value in result["cv_mean_metrics"].items():
        print(f"{name}: {value:.4f}")

    print("\nFigures generated: 5")
    print("Diagnostics JSON generated.")
    print("Final test locked:", result["final_test_locked"])


if __name__ == "__main__":
    main()
