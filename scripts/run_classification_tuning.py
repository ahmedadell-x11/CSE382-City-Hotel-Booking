"""Reproduce and log classification hyperparameter tuning."""

import csv
import json

from sklearn.model_selection import PredefinedSplit

from src.classification.models import get_model
from src.classification.train import train_model
from src.classification.evaluate import evaluate_cv, evaluate_model
from src.data.splits import get_task_data, load_splits
from src.preprocessing.pipelines import build_model_pipeline
from src.tuning.search import run_search
from src.tuning.experiment_logger import (
    write_results,
    write_search_results,
)
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


MODEL_NAME = "logistic_regression"


def load_existing_results(path):
    """Read existing results without losing previous experiments."""

    if not path.exists():
        return []

    with path.open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))

    for record in records:
        record["parameters"] = json.loads(record["parameters"])
        record["metrics"] = json.loads(record["metrics"])
        record["training_time"] = float(record["training_time"])
        record["seed"] = int(record["seed"])

    return records


def main():

    config = load_config_for_tasks(["classification"])

    assert config["evaluation"]["final_test_locked"] is True

    settings = config["task_settings"]["classification"]

    print("=" * 60)
    print("CLASSIFICATION M2 - LOGISTIC REGRESSION TUNING")
    print("=" * 60)

    # Load only the canonical training partition.
    X, y = get_task_data(
        "classification",
        "train",
        config,
    )

    saved = load_splits(config)

    cv = PredefinedSplit(
        test_fold=saved["train"]["cv_fold"].to_numpy()
    )

    # Build the approved classification pipeline.
    model = get_model(MODEL_NAME, config)

    pipeline = build_model_pipeline(
        task="classification",
        estimator=model,
        config=config,
        scale_numeric=True,
    )

    space = {
        f"model__{key}": values
        for key, values in
        settings["search_spaces"][MODEL_NAME].items()
    }

    print("\nRunning grid search...", flush=True)

    search = run_search(
        pipeline=pipeline,
        search_space=space,
        X=X,
        y=y,
        cv=cv,
        scoring="f1",
        config=config,
        method="grid",
    )

    best_params = search["best_params"]

    print("\nBest parameters:", best_params)
    print("Best CV F1:", search["best_cv_score"])

    # Fit the selected model on the complete training partition.
    tuned_pipeline = train_model(
        MODEL_NAME,
        config,
        params=best_params,
        split="train",
    )

    # Evaluate the selected configuration on the saved CV folds.
    print("\nEvaluating tuned CV...", flush=True)

    cv_result = evaluate_cv(tuned_pipeline, config)

    # Evaluate on validation only.
    print("Evaluating tuned validation...", flush=True)

    validation = evaluate_model(
        tuned_pipeline,
        MODEL_NAME,
        config,
        configuration="tuned",
        split="validation",
    )

    assert validation["parameters"]["class_weight"] == "balanced"
    assert validation["parameters"]["C"] == 100.0

    # Create a shared-format CV record.
    cv_record = dict(validation)

    cv_record["experiment_id"] = (
        f"classification:{MODEL_NAME}:"
        "tuned:original:cv:supervised"
    )

    cv_record["evaluation_split"] = "cv"
    cv_record["metrics"] = cv_result["metrics"]
    cv_record["training_time"] = cv_result["total_fit_seconds"]

    # Prepare the complete search evidence.
    search_record = {
        "task": "classification",
        "model": MODEL_NAME,
        "representation": "original",
        "method": "grid",
        "search_space": search["search_space"],
        "optimization_metric": search["optimization_metric"],
        "best_params": best_params,
        "best_cv_score": search["best_cv_score"],
        "fit_seconds": search["fit_seconds"],
        "split_hash": saved["manifest"]["split_hash"],
        "candidates": search["cv_results"],
    }

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "classification"
    )

    results_path = output_dir / "results.csv"
    search_path = output_dir / "search_results.json"

    # Preserve all existing baseline/tuned records.
    existing = load_existing_results(results_path)

    records = {
        record["experiment_id"]: record
        for record in existing
    }

    if len(records) != len(existing):
        raise ValueError("Duplicate existing experiment IDs.")

    records[cv_record["experiment_id"]] = cv_record
    records[validation["experiment_id"]] = validation

    # Preserve search evidence from other models.
    if search_path.exists():
        search_records = json.loads(
            search_path.read_text(encoding="utf-8")
        )
    else:
        search_records = []

    searches = {
        (record["model"], record["representation"]): record
        for record in search_records
    }

    if len(searches) != len(search_records):
        raise ValueError("Duplicate existing search records.")

    searches[(MODEL_NAME, "original")] = search_record

    # Save both experiment results and tuning evidence.
    write_results(
        "classification",
        list(records.values()),
        config,
    )

    write_search_results(
        "classification",
        list(searches.values()),
        config,
    )

    print("\n" + "=" * 60)
    print("TUNING RESULTS SAVED")
    print("=" * 60)

    print("Best CV F1:", search["best_cv_score"])
    print("Re-evaluated CV F1:", cv_result["metrics"]["f1"])
    print("Validation F1:", validation["metrics"]["f1"])
    print("Total experiment records:", len(records))
    print("Total search records:", len(searches))

    print("\nPASS: Logistic Regression tuning completed.")


if __name__ == "__main__":
    main()