"""Compare saved classification experiments without retraining models."""

import csv
import json
from pathlib import Path

from src.utils.config import PROJECT_ROOT, load_config_for_tasks


METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
)


def main():
    config = load_config_for_tasks(["classification"])

    if config["evaluation"]["final_test_locked"] is not True:
        raise ValueError("Final test partition must remain locked.")

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "classification"
    )

    results_path = output_dir / "results.csv"
    comparison_path = output_dir / "model_comparison.csv"

    with results_path.open(
        encoding="utf-8",
        newline="",
    ) as handle:
        records = list(csv.DictReader(handle))

    expected_models = {
        "logistic_regression",
        "decision_tree",
        "random_forest",
    }

    expected = {
        (model, configuration, split)
        for model in expected_models
        for configuration in ("baseline", "tuned")
        for split in ("cv", "validation")
    }

    actual = {
        (
            row["model"],
            row["configuration"],
            row["evaluation_split"],
        )
        for row in records
    }

    if len(records) != 12 or actual != expected:
        raise ValueError(
            "Expected exactly 12 baseline/tuned CV/validation records."
        )

    if len({row["experiment_id"] for row in records}) != 12:
        raise ValueError("Duplicate experiment identifiers.")

    manifest_hashes = {row["split_hash"] for row in records}

    if len(manifest_hashes) != 1:
        raise ValueError("Inconsistent dataset split checksums.")

    comparison = []

    for row in records:
        if row["evaluation_split"] != "validation":
            continue

        metrics = json.loads(row["metrics"])
        parameters = json.loads(row["parameters"])

        if set(metrics) != set(METRICS) | {"confusion_matrix"}:
            raise ValueError("Unexpected classification metric schema.")

        cm = metrics["confusion_matrix"]

        if (
            len(cm) != 2
            or any(len(r) != 2 for r in cm)
            or sum(sum(r) for r in cm) != 8014
        ):
            raise ValueError("Invalid validation confusion matrix.")

        comparison.append({
            "model": row["model"],
            "configuration": row["configuration"],
            **{name: metrics[name] for name in METRICS},
            "tn": cm[0][0],
            "fp": cm[0][1],
            "fn": cm[1][0],
            "tp": cm[1][1],
            "training_time_seconds": float(row["training_time"]),
            "parameters": json.dumps(parameters, sort_keys=True),
        })

    comparison.sort(
        key=lambda row: (
            -row["f1"],
            row["model"],
            row["configuration"],
        )
    )

    columns = (
        "model",
        "configuration",
        *METRICS,
        "tn",
        "fp",
        "fn",
        "tp",
        "training_time_seconds",
        "parameters",
    )

    with comparison_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(comparison)

    print("=" * 85)
    print("CLASSIFICATION M2 — VALIDATION MODEL COMPARISON")
    print("=" * 85)

    print(
        f"{'MODEL':22} {'CONFIG':10} "
        f"{'F1':>9} {'RECALL':>9} {'ROC-AUC':>9} {'PR-AUC':>9}"
    )

    for row in comparison:
        print(
            f"{row['model']:22} "
            f"{row['configuration']:10} "
            f"{row['f1']:9.4f} "
            f"{row['recall']:9.4f} "
            f"{row['roc_auc']:9.4f} "
            f"{row['pr_auc']:9.4f}"
        )

    best = comparison[0]

    print("\nBEST VALIDATION F1 CONFIGURATION")
    print("Model:", best["model"])
    print("Configuration:", best["configuration"])
    print("F1:", best["f1"])
    print("Precision:", best["precision"])
    print("Recall:", best["recall"])

    print("\nConfusion matrix:")
    print(f"TN={best['tn']}  FP={best['fp']}")
    print(f"FN={best['fn']}  TP={best['tp']}")

    print("\nComparison saved:", comparison_path)


if __name__ == "__main__":
    main()