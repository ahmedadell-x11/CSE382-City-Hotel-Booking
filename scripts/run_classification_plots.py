"""Generate classification plots from reproduced validation predictions."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.classification.train import train_model
from src.data.splits import get_task_data
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


MODELS = ("logistic_regression", "decision_tree", "random_forest")
CONFIGURATIONS = ("baseline", "tuned")


def main():
    config = load_config_for_tasks(["classification"])
    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError("The final test set must remain locked.")

    output_dir = PROJECT_ROOT / config["paths"]["outputs"] / "classification"
    results_path = output_dir / "results.csv"

    with results_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    records = {
        (row["model"], row["configuration"]): row
        for row in rows
        if row["evaluation_split"] == "validation"
        and row["representation"] == "original"
    }

    expected = {
        (model, configuration)
        for model in MODELS
        for configuration in CONFIGURATIONS
    }
    if set(records) != expected:
        raise ValueError("Expected six original-representation validation records.")

    X_val, y_val = get_task_data("classification", "validation", config)
    y_val = np.asarray(y_val)
    threshold = config["task_settings"]["classification"]["decision_threshold"]

    predictions = {}
    for model in MODELS:
        for configuration in CONFIGURATIONS:
            params = json.loads(records[(model, configuration)]["parameters"])
            pipeline = train_model(model, config, params=params, split="train")

            classes = list(pipeline.named_steps["model"].classes_)
            if classes != [0, 1]:
                raise ValueError(f"Unexpected class order for {model}: {classes}")

            probabilities = pipeline.predict_proba(X_val)[:, classes.index(1)]
            labels = (probabilities >= threshold).astype(int)
            predictions[(model, configuration)] = (labels, probabilities)

    # Confusion matrices
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, key in zip(axes.flat, sorted(expected)):
        labels, _ = predictions[key]
        matrix = confusion_matrix(y_val, labels, labels=[0, 1])
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(f"{key[0]} - {key[1]}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1], labels=["0", "1"])
        ax.set_yticks([0, 1], labels=["0", "1"])
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center")
    fig.suptitle("Classification confusion matrices - validation")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=200)
    plt.close(fig)

    # ROC curves
    fig, ax = plt.subplots(figsize=(9, 7))
    for key in sorted(expected):
        _, probabilities = predictions[key]
        fpr, tpr, _ = roc_curve(y_val, probabilities)
        auc_value = roc_auc_score(y_val, probabilities)
        ax.plot(fpr, tpr, label=f"{key[0]} - {key[1]} (AUC={auc_value:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set(title="Classification ROC curves - validation",
           xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=200)
    plt.close(fig)

    # Precision-recall curves; AP is the project's PR-AUC convention.
    fig, ax = plt.subplots(figsize=(9, 7))
    for key in sorted(expected):
        _, probabilities = predictions[key]
        precision, recall, _ = precision_recall_curve(y_val, probabilities)
        ap = average_precision_score(y_val, probabilities)
        ax.plot(recall, precision, label=f"{key[0]} - {key[1]} (AP={ap:.3f})")
    ax.set(title="Classification precision-recall curves - validation",
           xlabel="Recall", ylabel="Precision")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "pr_curves.png", dpi=200)
    plt.close(fig)

    print("Saved validation plots to:", output_dir)


if __name__ == "__main__":
    main()