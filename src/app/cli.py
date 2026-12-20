import argparse
import hashlib
import pandas as pd
import math
import os
import shutil
import tempfile
import sys
from pathlib import Path
from src.utils.config import load_config_for_tasks, PROJECT_ROOT
from src.data.loader import load_data
from src.data.cleaning import clean_data
from src.data.splits import load_splits, create_splits 
from src.eda.analysis import save_tables
from src.eda.plots import (
    plot_distributions,
    plot_outliers,
    plot_correlations
)
from src.regression.baseline import run_baseline
from src.clustering.train import train_model as train_cluster_model
from src.clustering.evaluate import evaluate_model as evaluate_clusters
from src.data.splits import get_task_data
import csv
import json
from src.classification.train import train_model as train_classifier
from src.classification.evaluate import evaluate_model as evaluate_classifier
from src.classification.evaluate import evaluate_cv
from src.tuning.experiment_logger import write_results


# Create the command-line parser
def build_parser():
    parser = argparse.ArgumentParser(
        description="City Hotel Booking ML Application"
    )
    # Optional path to the configuration file
    parser.add_argument("--config", default="config.yaml")
    # Create the available commands
    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    # Add basic commands
    commands.add_parser("prepare", help="Prepare the dataset")
    commands.add_parser("analyze", help="Run exploratory data analysis")
    # Add training command
    train = commands.add_parser("train")
    train.add_argument(
    "--task",
    required=True,
    choices=["regression", "classification"]
)
    train.add_argument("--model", required=True)

    # Add clustering command
    cluster = commands.add_parser("cluster")

    cluster.add_argument(
    "--algorithm",
    required=True,
    choices=["kmeans", "gmm", "agglomerative", "all"]
    )
    cluster.add_argument("--optimize", action="store_true")

    # Add comparison command
    compare = commands.add_parser("compare")

    compare.add_argument(
        "--task",
        required=True,
        choices=[
        "regression",
        "classification",
        "clustering",
        "dimensionality_reduction",
        "all"
    ]
)
    # Recognize prediction commands
    predict = commands.add_parser("predict")

    predict.add_argument(
        "--task",
        required=True,
        choices=["regression", "classification", "all"]
)
    predict.add_argument("--input")

    # Tune models
    tune = commands.add_parser("tune")
    tune.add_argument("--task", required=True,
                  choices=["regression", "classification"])
    tune.add_argument("--model", required=True)

    # Dimensionality reduction
    reduce = commands.add_parser("reduce")
    reduce.add_argument("--method", required=True,
                    choices=["pca", "lda", "all"])

    # Freeze model selection
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--task", required=True,
                    choices=["regression", "classification"])

    # Evaluate models
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--task", required=True,
                      choices=["regression", "classification"])
    evaluate.add_argument("--final-test", action="store_true")

    # Check artifacts
    artifacts = commands.add_parser("artifacts")
    artifacts.add_argument("--check", action="store_true")
    
    return parser

# Run exploratory data analysis
def run_analyze(config_path):
    config = load_config_for_tasks([], path=config_path)

    # Load and clean the dataset
    raw = load_data(config)
    cleaned = clean_data(raw, config)

    # Select training rows only for distributions and correlations
    splits = load_splits(config)
    train_ids = splits["train"]["row_id"]

    train = cleaned[
        cleaned["row_id"].isin(train_ids)
    ].copy()

    # Set the output folder
    output_dir = PROJECT_ROOT / config["paths"]["outputs"] / "eda"

    # Save tables and figures
    save_tables(raw, train, cleaned, output_dir)

    plot_distributions(train, output_dir / "distributions.png")
    plot_outliers(train, output_dir / "outliers.png")
    plot_correlations(train, output_dir / "correlations.png")

    print("EDA completed successfully.")

# Prepare the dataset and its splits
def run_prepare(config_path):
    config = load_config_for_tasks([], path=config_path)

    # Load the original dataset
    raw = load_data(config)

    # Clean the dataset
    cleaned = clean_data(raw, config)

    # Create or verify the saved splits
    splits = create_splits(cleaned, config)

    print("Dataset prepared successfully.")

# Run the requested baseline model
def run_train(config_path, task, model):
    config = load_config_for_tasks([task], path=config_path)

    if task == "regression":
        from src.regression.baseline import run_all_baselines

        run_all_baselines(
            config,
            model_names=None if model == "all" else [model],
        )

    elif task == "classification":
        from scripts.run_classification_baselines import main

        main(
            config=config,
            model=None if model == "all" else model,
        )

    else:
        raise ValueError("Unsupported training task.")
           
# Read previously saved clustering results
def load_cluster_results(path):
    if not path.exists():
        return []

    with path.open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))

    for record in records:
        record["parameters"] = json.loads(record["parameters"])
        record["metrics"] = json.loads(record["metrics"])
        record["training_time"] = float(record["training_time"])
        record["seed"] = int(record["seed"])

    return records

# Train and evaluate K-Means
def _cluster_evidence_matches(saved, current):
    """Compare saved and reproduced clustering evidence."""

    def metrics_match(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(
                metrics_match(a[k], b[k]) for k in a
            )

        if type(a) is float and type(b) is float:
            return (
                math.isfinite(a)
                and math.isfinite(b)
                and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
            )

        return type(a) is type(b) and a == b

    for key in current:
        if key == "training_time":
            continue

        if key == "metrics":
            if not metrics_match(saved.get(key), current[key]):
                return False
        elif saved.get(key) != current[key]:
            return False

    return True


def _publish_cluster_files(files, staging_dir):
    """Publish files and restore previous files if replacement fails."""
    backups = {}
    replaced = []

    for i, (_, destination) in enumerate(files):
        backup = staging_dir / ("backup-" + str(i))

        if destination.exists():
            shutil.copy2(destination, backup)
            backups[destination] = backup
        else:
            backups[destination] = None

    try:
        for source, destination in files:
            os.replace(source, destination)
            replaced.append(destination)

    except OSError:
        for destination in reversed(replaced):
            backup = backups[destination]

            if backup is None:
                destination.unlink(missing_ok=True)
            else:
                os.replace(backup, destination)

        raise


def run_cluster(config_path, algorithm):
    config = load_config_for_tasks(
        ["clustering"], path=config_path
    )

    output_dir = (
        PROJECT_ROOT / config["paths"]["outputs"] / "clustering"
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # Keep temporary training and logging files separate.
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        staged_outputs = staging / "outputs"

        staged_config = {
            **config,
            "paths": {
                **config["paths"],
                "outputs": str(staged_outputs),
            },
        }

        result = train_cluster_model(
            algorithm,
            staged_config,
            adjusted=True,
        )

        X, _ = get_task_data("clustering", "all", config)
        sample = X.loc[result["row_ids"]]
        processed = result["preprocessor"].transform(sample)

        metrics = evaluate_clusters(
            processed,
            result["labels"],
            algorithm,
            configuration="baseline",
            sample_id="common_sample",
        )

        staged_dir = staged_outputs / "clustering"
        staged_dir.mkdir(parents=True, exist_ok=True)
        staged_sample = staged_dir / "sample_indices.csv"

        expected_sample = pd.DataFrame({
            "row_id": result["row_ids"],
            "sample_id": "common_sample",
        })

        if staged_sample.exists():
            actual = pd.read_csv(staged_sample)

            if not actual.equals(expected_sample):
                raise ValueError(
                    "Training sample does not match returned row IDs."
                )
        else:
            expected_sample.to_csv(
                staged_sample, index=False, lineterminator="\n"
            )

        sample_path = output_dir / "sample_indices.csv"

        if sample_path.exists():
            saved_sample = pd.read_csv(sample_path)

            if not saved_sample.equals(expected_sample):
                raise ValueError(
                    "Clustering sample identity conflicts with saved sample."
                )

            shutil.copy2(sample_path, staged_sample)

        sample_hash = hashlib.sha256(
            staged_sample.read_bytes()
        ).hexdigest()

        record = {
            "experiment_id": (
                f"clustering:{algorithm}:baseline:"
                "original:cluster_sample:common_sample"
            ),
            "task": "clustering",
            "model": algorithm,
            "configuration": "baseline",
            "representation": "original",
            "preprocessing": "schema_v1:adjusted:dense",
            "parameters": result["model"].get_params(),
            "evaluation_split": "cluster_sample",
            "metrics": metrics,
            "training_time": result["fit_seconds"],
            "split_hash": sample_hash,
            "seed": config["project"]["random_state"],
            "sample_id": "common_sample",
        }

        records = load_cluster_results(output_dir / "results.csv")

        matches = [
            r for r in records
            if r["experiment_id"] == record["experiment_id"]
        ]

        if len(matches) > 1:
            raise ValueError("Duplicate clustering experiment ID.")

        if matches:
            if (
                not sample_path.exists()
                or not _cluster_evidence_matches(matches[0], record)
            ):
                raise ValueError(
                    "Reproduced clustering results conflict with saved evidence."
                )

            print("Experiment verified. Keeping saved results.")
            return

        records.append(record)

        assignments_path = output_dir / "cluster_assignments.csv"

        assignments = pd.DataFrame({
            "row_id": result["row_ids"],
            "algorithm": algorithm,
            "configuration": "baseline",
            "sample_id": "common_sample",
            "label": result["labels"],
        })

        if assignments_path.exists():
            old = pd.read_csv(assignments_path)

            same = (
                (old["algorithm"] == algorithm)
                & (old["configuration"] == "baseline")
                & (old["sample_id"] == "common_sample")
            )

            if same.any():
                raise ValueError(
                    "Assignments exist without a matching result record."
                )

            assignments = pd.concat(
                [old, assignments], ignore_index=True
            )

        # Validate and save temporary files first.
        write_results("clustering", records, staged_config)

        staged_assignments = staged_dir / "cluster_assignments.csv"

        assignments.to_csv(
            staged_assignments,
            index=False,
            lineterminator="\n",
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        files = [
            (staged_dir / "results.csv", output_dir / "results.csv"),
            (staged_assignments, assignments_path),
        ]

        if not sample_path.exists():
            files.append((staged_sample, sample_path))

        _publish_cluster_files(files, staging)

    print(f"{algorithm} completed.")
    print("Silhouette score:", metrics["silhouette"])
    print("Davies-Bouldin index:", metrics["davies_bouldin"])

    
# Display saved baseline results
# Display results using the shared comparison function
def run_compare(config_path, task):
    from src.evaluation.comparison import compare_results

    config = load_config_for_tasks([], path=config_path)

    results = compare_results(config)

    if task != "all":
        results = results[results["task"] == task]

    if results.empty:
        print("No results available.")
        return

    print(results[
        [
            "task",
            "model",
            "configuration",
            "representation",
            "evaluation_split",
            "metrics"
        ]
    ].to_string(index=False))


def read_booking():
    from src.app.input_validation import (
        EXPECTED_FEATURES,
        SUPERVISED_NUMERIC_FEATURES,
        validate_booking,
    )

    booking = {}

    for feature in EXPECTED_FEATURES:
        value = input(f"{feature}: ").strip()

        if value == "":
            booking[feature] = None
        elif feature in SUPERVISED_NUMERIC_FEATURES:
            booking[feature] = float(value)
        else:
            booking[feature] = value

    validate_booking(booking, list(EXPECTED_FEATURES))
    return booking


def run_predict(task, input_path=None):
    if input_path:
        path = Path(input_path)

        with path.open(encoding="utf-8-sig") as file:
            booking = json.load(file)
    else:
        booking = read_booking()

    if not isinstance(booking, dict):
        raise ValueError("Booking must be a JSON object.")

    if task == "regression":
        from src.regression.inference import predict_adr

        adr = predict_adr(booking)

        if adr < 0:
            print("Warning: predicted ADR is negative.", file=sys.stderr)

        print(json.dumps({
            "task": task,
            "predicted_adr": adr,
        }, indent=2))

    elif task == "classification":
        from src.classification.inference import predict_cancellation

        result = predict_cancellation(booking)

        print(json.dumps({
            "task": task,
            **result,
        }, indent=2))

    elif task == "all":
        from src.regression.inference import predict_adr
        from src.classification.inference import predict_cancellation

        adr = predict_adr(booking)
        cancellation = predict_cancellation(booking)

        print(json.dumps({
            "predicted_adr": adr,
            **cancellation,
        }, indent=2))

    else:
        raise ValueError("Unsupported prediction task.")

def run_artifacts():
    from src.app.artifact_verification import verify_artifact

    for task in ["regression", "classification"]:
        folder = PROJECT_ROOT / "artifacts" / task

        verify_artifact(
            folder / "best_pipeline.joblib",
            folder / "metadata.json",
            task,
        )
        print(f"{task} artifact verified.")

    folder = PROJECT_ROOT / "artifacts" / "clustering"

    with (folder / "SHA256SUMS.txt").open() as file:
        for line in file:
            expected, filename = line.strip().split()

            with (folder / filename).open("rb") as model:
                actual = hashlib.file_digest(model, "sha256").hexdigest()

            if actual != expected:
                raise ValueError(f"Checksum mismatch: {filename}")

            print(f"{filename} verified.")

def run_tune(config_path, task, model):
    config = load_config_for_tasks([task], path=config_path)

    if task == "regression":
        from src.regression.tune_experiments import run_tuned_experiments

        run_tuned_experiments(
            config,
            model_names=None if model == "all" else [model],
        )

    elif task == "classification":
        from scripts.run_classification_tuning import (
            MODEL_METHODS,
            run_model_tuning,
        )

        models = list(MODEL_METHODS) if model == "all" else [model]

        for name in models:
            run_model_tuning(name, config=config)

def run_freeze(config_path, task):
    config = load_config_for_tasks(
        [task, "dimensionality_reduction"],
        path=config_path,
    )

    if task == "regression":
        from src.regression.finalization import freeze_regression_with_manifest

        selection = freeze_regression_with_manifest(config)

    else:
        from src.evaluation.comparison import freeze_selection

        selection = freeze_selection(task, config)

    print(json.dumps(selection, indent=2))

def run_reduce(config_path, method):
    from src.features.experiments import EXPERIMENTS, run_task_experiments
    from src.features.persistence import run_and_persist_baselines

    tasks = ["classification"] if method == "lda" else [
        "regression", "classification"
    ]

    config = load_config_for_tasks(
        tasks + ["dimensionality_reduction"],
        path=config_path,
    )

    representations = {
        task: tuple(
            r for r in EXPERIMENTS[task]
            if method == "all" or r in {"original", method}
        )
        for task in tasks
    }

    def run(task, config):
        return run_task_experiments(
            task, config, representations[task]
        )

    run_and_persist_baselines(
        tasks,
        config,
        runner=run,
        representations=representations,
    )

def run_evaluate(config_path, task, final_test=False):
    config = load_config_for_tasks([task], path=config_path)

    output_dir = (
        PROJECT_ROOT / config["paths"]["outputs"] / task
    )

    if final_test:
        if task == "classification":
            from src.app.artifact_verification import verify_artifact
            from src.classification.finalization import (
                evaluate_frozen_classifier_on_test,
            )

            folder = PROJECT_ROOT / config["paths"]["artifacts"] / task

            verify_artifact(
                folder / "best_pipeline.joblib",
                folder / "metadata.json",
                task,
            )

            result = evaluate_frozen_classifier_on_test(
                config, authorized=True
            )
            print(json.dumps(result, indent=2))
            return

        from src.regression.final_evaluation import evaluate_once

        result = evaluate_once(config)
        print(json.dumps(result, indent=2))
        return
    
    for filename in ["selection.json", "final_test_evaluation.json"]:
        path = output_dir / filename

        if path.exists():
            with path.open(encoding="utf-8-sig") as file:
                result = json.load(file)

            print(json.dumps(result, indent=2))


# Read the command entered by the user
# Read and execute the selected command
def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "analyze":
        run_analyze(args.config)

    elif args.command == "prepare":
        run_prepare(args.config)
    
    elif args.command == "train":
        run_train(args.config, args.task, args.model)

    elif args.command == "cluster":
        if args.optimize and args.algorithm != "all":
            parser.error("Use --algorithm all with --optimize.")

        algorithms = (
            ["kmeans", "gmm", "agglomerative"]
            if args.algorithm == "all"
            else [args.algorithm]
        )

        for algorithm in algorithms:
            run_cluster(args.config, algorithm)

        if args.optimize:
            from src.clustering.optimize import run_optimization

            config = load_config_for_tasks(
                ["clustering"], path=args.config
            )
            run_optimization(config)
            
    elif args.command == "compare":
        run_compare(args.config, args.task)

    elif args.command == "predict":
        try:
            run_predict(args.task, args.input)
        except (ValueError, OSError, ImportError) as error:
            parser.error(str(error))

    elif args.command == "artifacts":
        if args.check:
            run_artifacts()
        else:
            parser.error("Use artifacts --check.")

    elif args.command == "tune":
        try:
            run_tune(args.config, args.task, args.model)
        except (ValueError, OSError) as error:
            parser.error(str(error))

    elif args.command == "freeze":
        try:
            run_freeze(args.config, args.task)
        except (ValueError, OSError) as error:
            parser.error(str(error))

    elif args.command == "reduce":
        try:
            run_reduce(args.config, args.method)
        except (ValueError, OSError) as error:
            parser.error(str(error))

    elif args.command == "evaluate":
        try:
            run_evaluate(args.config, args.task, args.final_test)
        except (ValueError, OSError) as error:
            parser.error(str(error))