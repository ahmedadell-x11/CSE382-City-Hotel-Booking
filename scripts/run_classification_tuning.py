"""Reproduce and log classification hyperparameter tuning."""

import argparse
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


MODEL_METHODS = {
    "logistic_regression": "grid",
    "decision_tree": "random",
    "random_forest": "random",
}


def load_existing_results(path):
    """Load previously saved experiments."""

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


def run_model_tuning(model_name, config=None):
    """Tune, evaluate, and save one classification model."""

    if config is None:
        config = load_config_for_tasks(["classification"])
        
    if config["evaluation"]["final_test_locked"] is not True:
        raise ValueError("Final test partition must remain locked.")

    output_directory = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "classification"
    )
    if (output_directory / "selection.json").exists():
        raise PermissionError(
            "Classification selection is frozen; tuning cannot modify evidence."
        )

    settings = config["task_settings"]["classification"]



    X, y = get_task_data("classification", "train", config)
    saved = load_splits(config)

    cv = PredefinedSplit(
        test_fold=saved["train"]["cv_fold"].to_numpy()
    )

    model = get_model(model_name, config)

    pipeline = build_model_pipeline(
        task="classification",
        estimator=model,
        config=config,
        scale_numeric=(model_name == "logistic_regression"),
    )

    search_space = {
        f"model__{key}": values
        for key, values in
        settings["search_spaces"][model_name].items()
    }

    method = MODEL_METHODS[model_name]

    print(f"\n{'=' * 60}", flush=True)
    print(f"TUNING: {model_name.upper()}", flush=True)
    print(f"Search method: {method}", flush=True)
    print("=" * 60, flush=True)

    search = run_search(
        pipeline=pipeline,
        search_space=search_space,
        X=X,
        y=y,
        cv=cv,
        scoring="f1",
        config=config,
        method=method,
    )

    best_params = search["best_params"]

    print("\nBest parameters:", best_params, flush=True)
    print("Best CV F1:", search["best_cv_score"], flush=True)

    tuned_pipeline = train_model(
        model_name,
        config,
        params=best_params,
        split="train",
    )

    print("\nEvaluating tuned cross-validation...", flush=True)

    cv_result = evaluate_cv(tuned_pipeline, config)

    print("Evaluating tuned validation...", flush=True)

    validation = evaluate_model(
        tuned_pipeline,
        model_name,
        config,
        configuration="tuned",
        split="validation",
    )

    # Ensure selected parameters are correctly recorded.
    for key, value in best_params.items():
        assert validation["parameters"][key] == value

    # Independent CV evaluation should match the selected search score.
    if abs(cv_result["metrics"]["f1"] - search["best_cv_score"]) > 1e-8:
        raise ValueError(
            "CV score mismatch between search and independent evaluation."
        )

    cv_record = dict(validation)
    cv_record["experiment_id"] = (
        f"classification:{model_name}:"
        "tuned:original:cv:supervised"
    )
    cv_record["evaluation_split"] = "cv"
    cv_record["metrics"] = cv_result["metrics"]
    cv_record["training_time"] = cv_result["total_fit_seconds"]

    search_record = {
        "task": "classification",
        "model": model_name,
        "representation": "original",
        "method": method,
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

    existing = load_existing_results(results_path)

    records = {
        record["experiment_id"]: record
        for record in existing
    }

    if len(records) != len(existing):
        raise ValueError("Duplicate existing experiment IDs.")

    records[cv_record["experiment_id"]] = cv_record
    records[validation["experiment_id"]] = validation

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

    searches[(model_name, "original")] = search_record

    # Save the new records while preserving previous experiments.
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

    print(f"\n{'=' * 60}")
    print("TUNING COMPLETED")
    print("=" * 60)
    print("Model:", model_name)
    print("Best CV F1:", search["best_cv_score"])
    print("Validation F1:", validation["metrics"]["f1"])
    print("Total experiment records:", len(records))
    print("Total search records:", len(searches))


def main():
    parser = argparse.ArgumentParser(
        description="Reproducible classification tuning runner."
    )

    parser.add_argument(
        "--model",
        choices=MODEL_METHODS.keys(),
        required=True,
        help="Classifier to tune.",
    )

    args = parser.parse_args()

    run_model_tuning(args.model)


if __name__ == "__main__":
    main()