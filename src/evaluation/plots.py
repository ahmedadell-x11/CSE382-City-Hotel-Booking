"""Reusable development comparison figures."""

from pathlib import Path

import numpy as np
import pandas as pd

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.evaluation.comparison import REDUCTION_MODELS


PRIMARY_METRICS = {
    "regression": "mae",
    "classification": "f1",
    "clustering": "silhouette",
}


def plot_model_comparison(
    results: pd.DataFrame,
    output_path,
) -> Path:
    """Plot development results separately by task."""

    groups = {}

    for record in results.to_dict("records"):

        task = record["task"]
        split = record["evaluation_split"]

        if task == "dimensionality_reduction":

            task = REDUCTION_MODELS[
                record["model"]
            ]

        allowed = (
            {"cluster_sample"}
            if task == "clustering"
            else {"cv", "validation"}
        )

        if split not in allowed:
            continue

        label = (
            f"{record['model']} / "
            f"{record['configuration']} / "
            f"{record['representation']}"
        )

        if record["task"] == "dimensionality_reduction":
            label += " (reduction study)"

        value = record["metrics"][
            PRIMARY_METRICS[task]
        ]

        if value is not None:

            groups.setdefault(
                task, {}
            ).setdefault(
                label, {}
            )[split] = value

    if not groups:
        raise ValueError(
            "No plottable development results."
        )

    tasks = [
        task
        for task in PRIMARY_METRICS
        if task in groups
    ]

    heights = [
        max(
            2.5,
            0.42 * len(groups[task]) + 1.5,
        )
        for task in tasks
    ]

    figure = Figure(
        figsize=(12, sum(heights)),
        layout="constrained",
    )

    FigureCanvasAgg(figure)

    axes = figure.subplots(
        len(tasks),
        1,
        squeeze=False,
        gridspec_kw={
            "height_ratios": heights,
        },
    )[:, 0]

    for task, axis in zip(tasks, axes):

        rows = groups[task]
        labels = sorted(rows)

        y = np.arange(len(labels))

        # Clustering uses the common comparison sample.
        if task == "clustering":

            axis.barh(
                y,
                [
                    rows[label].get(
                        "cluster_sample",
                        np.nan,
                    )
                    for label in labels
                ],
                label="Common sample",
            )

            axis.set_xlim(-1, 1)

        # Supervised tasks compare CV and validation.
        else:

            axis.barh(
                y - 0.18,
                [
                    rows[label].get("cv", np.nan)
                    for label in labels
                ],
                height=0.34,
                label="Training CV",
            )

            axis.barh(
                y + 0.18,
                [
                    rows[label].get(
                        "validation",
                        np.nan,
                    )
                    for label in labels
                ],
                height=0.34,
                label="Validation",
            )

            if task == "classification":
                axis.set_xlim(0, 1)

        axis.set_yticks(
            y,
            labels,
        )

        axis.invert_yaxis()

        direction = (
            "lower is better"
            if task == "regression"
            else "higher is better"
        )

        axis.set_xlabel(
            f"{PRIMARY_METRICS[task].upper()} "
            f"({direction})"
        )

        axis.set_title(
            task.capitalize()
        )

        axis.grid(
            axis="x",
            alpha=0.25,
        )

        axis.legend(loc="best")

    figure.suptitle(
        "Development model comparison — final test excluded"
    )

    destination = Path(output_path)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        destination,
        dpi=180,
    )

    return destination