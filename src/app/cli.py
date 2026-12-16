import argparse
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
        choices=["regression", "classification"]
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

    if task == "regression" and model == "ridge":
        config = load_config_for_tasks(
            ["regression"], path=config_path
        )

        run_baseline(config)
        print("Ridge baseline completed.")

    elif task == "classification" and model == "logistic_regression":
        config = load_config_for_tasks(
            ["classification"], path=config_path
        )

        # Train Logistic Regression
        pipeline = train_classifier(model, config)

        # Evaluate on validation data
        result = evaluate_classifier(
            pipeline,
            model,
            config,
            configuration="baseline",
            split="validation"
        )

        print("Logistic Regression completed.")
        print("Validation metrics:", result["metrics"])

        # Check whether results already exist
        results_path = (
            PROJECT_ROOT
            / config["paths"]["outputs"]
            / "classification"
            / "results.csv"
        )

        if results_path.exists():
            print("Existing classification results preserved.")

        else:
            # Run five-fold cross-validation
            cv = evaluate_cv(pipeline, config)

            # Create the CV result record
            cv_record = result.copy()
            cv_record["experiment_id"] = (
                "classification:logistic_regression:baseline:"
                "original:cv:supervised"
            )
            cv_record["evaluation_split"] = "cv"
            cv_record["metrics"] = cv["metrics"]
            cv_record["training_time"] = cv["total_fit_seconds"]

            # Save CV and validation results
            write_results(
                "classification",
                [cv_record, result],
                config
            )

            print("Classification results saved.")

    else:
        raise ValueError("Unsupported Milestone 1 model.")
    
# Train and evaluate K-Means
def run_cluster(config_path, algorithm):
    config = load_config_for_tasks(["clustering"], path=config_path)

    # Train the model
    result = train_cluster_model(algorithm, config)

    # Get the same bookings used for training
    X, _ = get_task_data("clustering", "all", config)
    sample = X.loc[result["row_ids"]]

    # Prepare the data for evaluation
    processed = result["preprocessor"].transform(sample)

    # Calculate clustering metrics
    metrics = evaluate_clusters(
        processed,
        result["labels"],
        algorithm,
        configuration="baseline",
        sample_id="common_sample"
    )

    print("K-Means completed.")
    print("Silhouette score:", metrics["silhouette"])
    print("Davies-Bouldin index:", metrics["davies_bouldin"])

# Display saved baseline results
def run_compare(config_path, task):
    config = load_config_for_tasks([], path=config_path)
    output_dir = PROJECT_ROOT / config["paths"]["outputs"]

    tasks = ["regression", "classification", "clustering"]

    if task != "all":
        tasks = [task]

    for name in tasks:
        path = output_dir / name / "results.csv"

        if not path.exists():
            print(name, "results are not available yet.")
            continue

        print("\n", name.upper())

        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row["configuration"] == "baseline":
                    print(row["model"], row["evaluation_split"])
                    print(json.loads(row["metrics"]))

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
        run_cluster(args.config, args.algorithm)

    elif args.command == "compare":
        run_compare(args.config, args.task)

    elif args.command == "predict":
        parser.error("Prediction will be available in Milestone 2.")

    elif args.command in ["tune", "reduce", "freeze", "evaluate", "artifacts"]:
        parser.error(f"{args.command} will be connected in Milestone 2.")