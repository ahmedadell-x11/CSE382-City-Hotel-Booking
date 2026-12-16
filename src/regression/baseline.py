
"""Execute and persist the Milestone 1 regression baseline."""

import csv
import json
from pathlib import Path

from src.utils.config import load_config_for_tasks
from src.data.splits import load_splits
from src.preprocessing.pipelines import build_model_pipeline
from src.tuning.experiment_logger import write_results

from src.regression.models import get_model
from src.regression.train import train_model
from src.regression.evaluate import evaluate_cv, evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _check_selection_freeze(output_directory: Path) -> None:
    """Prevent baseline execution after regression selection is frozen."""

    selection_path = output_directory / "selection.json"

    if selection_path.exists():
        raise PermissionError(
            "Regression selection is frozen. Baseline execution "
            "would modify protected experimental evidence."
        )


def _check_existing_results(
    output_directory: Path,
    expected_ids: set[str],
) -> None:
    """Prevent a baseline rerun from deleting other experiments."""

    path = output_directory / "results.csv"

    if not path.exists():
        return

    with path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if (
            reader.fieldnames is None
            or "experiment_id" not in reader.fieldnames
        ):
            raise ValueError(
                "Existing regression results have an invalid schema."
            )

        existing_ids = {
            row["experiment_id"]
            for row in reader
        }

    unexpected_ids = existing_ids - expected_ids

    if unexpected_ids:
        raise ValueError(
            "Baseline execution would overwrite other experiments: "
            f"{sorted(unexpected_ids)}."
        )


def run_baseline(config: dict) -> dict:
    """Execute the untuned regression baseline and save its results."""

    # Protect the final test partition.
    if not config["evaluation"]["final_test_locked"]:
        raise PermissionError(
            "Baseline execution requires the final test set "
            "to remain locked."
        )

    settings = config["task_settings"]["regression"]

    model_name = settings["baseline_model"]

    if model_name != "ridge":
        raise ValueError(
            "The Milestone 1 reference model must be Ridge."
        )

    output_directory = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "regression"
    )

    # Protect frozen experimental evidence before any data access,
    # model construction, training, evaluation or output writing.
    _check_selection_freeze(output_directory)

    expected_ids = {
        f"regression:{model_name}:baseline:original:cv:supervised",
        f"regression:{model_name}:baseline:original:validation:supervised",
    }

    # The shared logger overwrites complete files.
    # Do not accidentally erase future M2 experiments.
    _check_existing_results(
        output_directory,
        expected_ids,
    )

    saved_splits = load_splits(config)

    split_hash = saved_splits["manifest"]["split_hash"]

    # Construct an unfitted baseline pipeline for CV.
    cv_pipeline = build_model_pipeline(
        task="regression",
        estimator=get_model(model_name, config),
        config=config,
        scale_numeric=True,
        dense_output=False,
    )

    print("Running canonical five-fold CV...", flush=True)

    cv_record = evaluate_cv(
        cv_pipeline,
        model_name,
        config,
        configuration="baseline",
        representation="original",
    )

    # Fit the complete training partition once.
    print("Fitting Ridge on the training partition...", flush=True)

    fitted_pipeline = train_model(
        model_name,
        config,
        split="train",
    )

    # Calculate training diagnostics.
    print("Evaluating training performance...", flush=True)

    train_record = evaluate_model(
        fitted_pipeline,
        model_name,
        config,
        configuration="baseline",
        split="train",
    )

    # Evaluate the independent validation partition.
    print("Evaluating validation performance...", flush=True)

    validation_record = evaluate_model(
        fitted_pipeline,
        model_name,
        config,
        configuration="baseline",
        split="validation",
    )

    records = [
        cv_record,
        validation_record,
    ]

    # Verify experiment identities and canonical checksum.
    if {
        record["experiment_id"]
        for record in records
    } != expected_ids:
        raise ValueError("Unexpected baseline experiment IDs.")

    for record in [train_record, *records]:

        if record["split_hash"] != split_hash:
            raise ValueError(
                "Experiment checksum does not match "
                "the canonical split manifest."
            )

    # Prepare separate training diagnostics.
    diagnostics = {
        "purpose": "training_diagnostics_only",
        "target": config["tasks"]["regression"]["target"],
        "training_samples": len(saved_splits["train"]),
        "validation_samples": len(saved_splits["validation"]),
        "cv_folds": config["evaluation"]["cv_folds"],
        "cv_aggregation": "arithmetic_mean_of_fold_metrics",
        "cv_runtime_definition": "sum_of_fold_fit_seconds",
        "training_runtime_definition": "full_pipeline_fit_seconds",
        "final_test_locked": True,
        "training_result": train_record,
    }

    # Reject nonfinite values before writing any outputs.
    diagnostics_content = json.dumps(
        diagnostics,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"

    # Save official CV and validation records.
    write_results(
        "regression",
        records,
        config,
    )

    # Save training metrics separately.
    diagnostics_path = (
        output_directory
        / "training_diagnostics.json"
    )

    diagnostics_path.write_text(
        diagnostics_content,
        encoding="utf-8",
        newline="\n",
    )

    return {
        "records": records,
        "training_diagnostics": diagnostics,
        "output_directory": output_directory,
    }


def main() -> None:
    """Run the official regression baseline experiment."""

    config = load_config_for_tasks(["regression"])

    result = run_baseline(config)

    train_record = result[
        "training_diagnostics"
    ]["training_result"]

    records = [
        train_record,
        *result["records"],
    ]

    print("\nRidge baseline experiment completed successfully.\n")

    print(
        f"{'Split':<14}"
        f"{'MAE':>12}"
        f"{'MSE':>14}"
        f"{'RMSE':>12}"
        f"{'R2':>12}"
    )

    print("-" * 64)

    for record in records:

        metrics = record["metrics"]

        print(
            f"{record['evaluation_split']:<14}"
            f"{metrics['mae']:>12.4f}"
            f"{metrics['mse']:>14.4f}"
            f"{metrics['rmse']:>12.4f}"
            f"{metrics['r2']:>12.4f}"
        )

    print(
        "\nCanonical split hash:",
        train_record["split_hash"],
    )

    print(
        "CV summed fold fit time:",
        round(result["records"][0]["training_time"], 4),
    )

    print(
        "Full training fit time:",
        round(train_record["training_time"], 4),
    )

    print(
        "\nResults CSV:",
        result["output_directory"] / "results.csv",
    )

    print(
        "Training diagnostics:",
        result["output_directory"] / "training_diagnostics.json",
    )

    print("Final test locked:", config["evaluation"]["final_test_locked"])


if __name__ == "__main__":
    main()
