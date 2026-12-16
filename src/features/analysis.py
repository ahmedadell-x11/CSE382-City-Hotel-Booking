"""Training-only PCA dimensionality and explained variance analysis."""

import argparse
import json
from pathlib import Path

import numpy as np

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from src.data.splits import get_task_data, load_splits

from src.features.experiments import get_reference_model

from src.features.pca import (
    build_pca_pipeline,
    summarize_pca,
)

from src.utils.config import (
    PROJECT_ROOT,
    load_config_for_tasks,
)


def analyze_training_pca(task: str, config: dict) -> dict:
    """Analyze PCA fitted exclusively on canonical training data."""

    if task not in {"regression", "classification"}:
        raise ValueError("PCA analysis requires a supervised task.")

    if not config["evaluation"]["final_test_locked"]:
        raise PermissionError(
            "The final test set must remain locked."
        )

    output_directory = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / task
    )

    if (output_directory / "selection.json").exists():
        raise PermissionError(
            f"{task} model selection is already frozen."
        )

    # Reuse the model constructor owned by the task contributor.
    model_name, estimator = get_reference_model(task, config)

    # Load only the canonical training partition.
    X_train, y_train = get_task_data(
        task,
        "train",
        config,
    )

    saved = load_splits(config)

    training_rows = saved["train"]

    # Verify canonical training row order.
    if not np.array_equal(
        X_train.index.to_numpy(),
        training_rows["row_id"].to_numpy(),
    ):
        raise ValueError(
            "Training rows do not match canonical order."
        )

    if not X_train.index.equals(y_train.index):
        raise ValueError(
            "Training features and targets are misaligned."
        )

    # Construct the same PCA pipeline used in our comparisons.
    pipeline = build_pca_pipeline(
        task,
        estimator,
        config,
    )

    # Fit preprocessing, PCA and the reference model.
    pipeline.fit(X_train, y_train)

    summary = summarize_pca(pipeline)

    original_features = summary["original_features"]
    retained_components = summary["n_components"]

    variance_target = config["task_settings"][
        "dimensionality_reduction"
    ]["pca_variance_target"]

    reduction_percentage = (
        (original_features - retained_components)
        / original_features
        * 100
    )

    summary.update({
        "task": task,
        "model": model_name,
        "scope": "train",
        "training_samples": len(X_train),
        "pca_variance_target": variance_target,
        "dimensionality_reduction_percentage": float(
            reduction_percentage
        ),
        "split_hash": saved["manifest"]["split_hash"],
    })

    return summary


def save_pca_analysis(
    summary: dict,
    output_directory: Path,
) -> None:
    """Save the PCA analysis summary and cumulative variance plot."""

    output_directory = Path(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        output_directory / "reduction_summary.json"
    )

    figure_path = (
        output_directory / "explained_variance.png"
    )

    # Save numerical evidence.
    summary_path.write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    cumulative_variance = np.asarray(
        summary["cumulative_explained_variance"]
    ) * 100

    n_components = summary["n_components"]

    target = summary["pca_variance_target"] * 100

    component_numbers = np.arange(
        1,
        n_components + 1,
    )

    # Create a non-interactive figure for reproducible saving.
    figure = Figure(figsize=(10, 6))

    FigureCanvasAgg(figure)

    ax = figure.add_subplot(111)

    ax.plot(
        component_numbers,
        cumulative_variance,
        linewidth=2,
        label="Cumulative explained variance",
    )

    ax.axhline(
        target,
        linestyle="--",
        label=f"{target:.0f}% variance target",
    )

    ax.axvline(
        n_components,
        linestyle=":",
        label=f"{n_components} retained components",
    )

    ax.scatter(
        n_components,
        cumulative_variance[-1],
        zorder=5,
    )

    ax.set_title(
        f"PCA Explained Variance — "
        f"{summary['model'].replace('_', ' ').title()}\n"
        f"Canonical Training Partition"
    )

    ax.set_xlabel("Number of principal components")

    ax.set_ylabel("Cumulative explained variance (%)")

    ax.set_ylim(0, 105)

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend()

    figure.tight_layout()

    figure.savefig(
        figure_path,
        dpi=200,
        bbox_inches="tight",
    )

    print(f"\nSummary saved: {summary_path}")

    print(f"Figure saved: {figure_path}")


def print_summary(summary: dict) -> None:
    """Display the main PCA findings."""

    print("\nPCA TRAINING ANALYSIS")

    print("=" * 60)

    print(f"Task: {summary['task']}")

    print(f"Model: {summary['model']}")

    print(f"Training samples: {summary['training_samples']}")

    print(
        f"Original encoded features: "
        f"{summary['original_features']}"
    )

    print(
        f"Retained PCA components: "
        f"{summary['n_components']}"
    )

    print(
        f"Variance target: "
        f"{summary['pca_variance_target'] * 100:.2f}%"
    )

    print(
        f"Actual explained variance: "
        f"{summary['total_explained_variance'] * 100:.4f}%"
    )

    print(
        f"Dimensionality reduction: "
        f"{summary['dimensionality_reduction_percentage']:.2f}%"
    )

    print("=" * 60)


def main():
    """Run reproducible training-only PCA analysis."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        choices=["regression", "classification"],
        required=True,
    )

    args = parser.parse_args()

    config = load_config_for_tasks([
        args.task,
        "dimensionality_reduction",
    ])

    summary = analyze_training_pca(
        args.task,
        config,
    )

    output_directory = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "dimensionality_reduction"
        / "preliminary"
        / args.task
    )

    print_summary(summary)

    save_pca_analysis(
        summary,
        output_directory,
    )


if __name__ == "__main__":
    main()