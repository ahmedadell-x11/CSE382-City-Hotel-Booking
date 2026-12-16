"""
Reproduce all three classification baseline experiments.

Models:
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest

For each model:
    - Train using the canonical training partition.
    - Evaluate using five-fold cross-validation.
    - Evaluate using the validation partition.
    - Create standardized experiment records.

Safety:
    - Never access the final test partition.
    - Never perform hyperparameter tuning or model selection.
    - Preserve unrelated experiment records.
    - Reject conflicting existing experimental evidence.
    - Preserve existing results when no new records are needed.
    - Back up existing results before writing.

Run:
    python -m scripts.run_classification_baselines
"""

import csv
import json
import math
import shutil
from datetime import datetime, timezone

from src.classification.train import train_model
from src.classification.evaluate import evaluate_cv, evaluate_model
from src.tuning.experiment_logger import write_results
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


MODELS = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
)
def check_selection_freeze(output_directory):
    """Prevent baseline execution after classification selection is frozen."""

    selection_path = output_directory / "selection.json"

    if selection_path.exists():
        raise PermissionError(
            "Classification selection is frozen. Baseline execution "
            "would modify protected experimental evidence."
        )

# ============================================================
# 1. LOAD EXISTING EXPERIMENTS
# ============================================================

def load_existing_results(path):
    """Load existing experiment records without modifying the file."""

    if not path.exists():
        return []

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        records = list(csv.DictReader(file))

    for record in records:
        record["parameters"] = json.loads(record["parameters"])
        record["metrics"] = json.loads(record["metrics"])
        record["training_time"] = float(record["training_time"])
        record["seed"] = int(record["seed"])

    return records


# ============================================================
# 2. COMPARE EXPERIMENTAL EVIDENCE
# ============================================================

def values_match(a, b):
    """Compare nested experiment values with numerical tolerance."""

    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False

        return all(
            values_match(a[key], b[key])
            for key in a
        )

    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False

        return all(
            values_match(x, y)
            for x, y in zip(a, b)
        )

    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b

    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
    ):
        return math.isclose(
            a,
            b,
            rel_tol=1e-8,
            abs_tol=1e-10,
        )

    return a == b


def verify_existing_record(existing, reproduced):
    """Ensure a previously saved experiment has not changed."""

    # Runtime is expected to vary between executions.
    excluded = {"training_time"}

    old_evidence = {
        key: value
        for key, value in existing.items()
        if key not in excluded
    }

    new_evidence = {
        key: value
        for key, value in reproduced.items()
        if key not in excluded
    }

    if not values_match(old_evidence, new_evidence):
        raise ValueError(
            "Reproduced results conflict with existing evidence: "
            + reproduced["experiment_id"]
        )


# ============================================================
# 3. BUILD CROSS-VALIDATION RECORD
# ============================================================

def build_cv_record(validation_record, cv_result):
    """Convert canonical CV results into the shared logger schema."""

    record = dict(validation_record)

    record["evaluation_split"] = "cv"

    record["experiment_id"] = (
        f"classification:{record['model']}:"
        "baseline:original:cv:supervised"
    )

    record["metrics"] = cv_result["metrics"]

    record["training_time"] = cv_result["total_fit_seconds"]

    return record


# ============================================================
# 4. MAIN BASELINE EXPERIMENT
# ============================================================

def main(config=None, model=None):
    
    print("=" * 70)
    print("CLASSIFICATION M1 - BASELINE REPRODUCTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load and validate configuration
    # --------------------------------------------------------

    if config is None:
        config = load_config_for_tasks(["classification"])    

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError(
            "The final test set must remain locked."
        )

    if config["evaluation"]["cv_folds"] != 5:
        raise ValueError(
            "Expected exactly five canonical CV folds."
        )

    if config["project"]["random_state"] != 42:
        raise ValueError(
            "Expected random seed 42."
        )

    settings = config["task_settings"]["classification"]

    if settings["decision_threshold"] != 0.5:
        raise ValueError(
            "Expected the approved baseline threshold of 0.5."
        )

    if set(settings["models"]) != set(MODELS):
        raise ValueError(
            "Classification model configuration mismatch."
        )
    if model is not None and model not in MODELS:
        raise ValueError("Unsupported classification model.")

    selected_models = MODELS if model is None else (model,)


    # --------------------------------------------------------
    # Load existing experimental records
    # --------------------------------------------------------

    output_directory = (
    PROJECT_ROOT
    / config["paths"]["outputs"]
    / "classification"
)

    # Protect frozen selection before loading or modifying experiments.
    check_selection_freeze(output_directory)

    output_path = output_directory / "results.csv"

    existing_records = load_existing_results(output_path)

    records = {
        record["experiment_id"]: record
        for record in existing_records
    }

    if len(records) != len(existing_records):
        raise ValueError(
            "Duplicate experiment IDs detected."
        )

    # Recover records from the previous runner's backup,
    # without replacing any current records.
    legacy_backup = output_path.with_suffix(".csv.bak")

    if legacy_backup.exists():
        backup_records = load_existing_results(legacy_backup)

        for record in backup_records:
            experiment_id = record["experiment_id"]

            if experiment_id in records:
                verify_existing_record(
                    records[experiment_id],
                    record,
                )
            else:
                records[experiment_id] = record
                print(
                    "Recovered previous experiment:",
                    experiment_id,
                    flush=True,
                )

    initial_count = len(records)

    print("\nExisting and recovered records:", initial_count)
    print("Models:", len(MODELS))
    print("CV folds: 5")
    print("Final test: LOCKED")

    new_count = 0
    verified_count = 0

    # ========================================================
    # RUN ALL THREE MODELS
    # ========================================================

    for model_name in selected_models:

        print("\n" + "=" * 70)
        print("TRAINING MODEL:", model_name)
        print("=" * 70)

        # ----------------------------------------------------
        # Train on canonical training partition
        # ----------------------------------------------------

        pipeline = train_model(
            model_name,
            config,
            split="train",
        )

        # ----------------------------------------------------
        # Five-fold cross-validation
        # ----------------------------------------------------

        print("Running five-fold CV...", flush=True)

        cv_result = evaluate_cv(
            pipeline,
            config,
        )

        # ----------------------------------------------------
        # Validation evaluation
        # ----------------------------------------------------

        print("Evaluating validation...", flush=True)

        validation_record = evaluate_model(
            pipeline,
            model_name,
            config,
            configuration="baseline",
            split="validation",
            representation="original",
        )

        # ----------------------------------------------------
        # Construct CV experiment record
        # ----------------------------------------------------

        cv_record = build_cv_record(
            validation_record,
            cv_result,
        )

        # ----------------------------------------------------
        # Store BOTH CV and validation records
        # This loop MUST remain inside the model loop.
        # ----------------------------------------------------

        for new_record in (cv_record, validation_record):

            experiment_id = new_record["experiment_id"]

            if experiment_id in records:

                verify_existing_record(
                    records[experiment_id],
                    new_record,
                )

                verified_count += 1

                print(
                    "VERIFIED:",
                    experiment_id,
                    flush=True,
                )

            else:

                records[experiment_id] = new_record

                new_count += 1

                print(
                    "ADDED:",
                    experiment_id,
                    flush=True,
                )

        # ----------------------------------------------------
        # Print metrics for CURRENT model
        # ----------------------------------------------------

        print(
            f"\nCV F1: {cv_result['metrics']['f1']:.6f}"
        )

        print(
            "Validation F1: "
            f"{validation_record['metrics']['f1']:.6f}"
        )

    # ========================================================
    # VERIFY ALL SIX BASELINE RECORDS
    # ========================================================

    expected_ids = {
        (
            f"classification:{model}:"
            f"baseline:original:{split}:supervised"
        )
        for model in selected_models
        for split in ("cv", "validation")
    }

    missing = expected_ids - set(records)

    if missing:
        raise ValueError(
            f"Missing baseline experiment records: {sorted(missing)}"
        )

    print("\nPASS: All six baseline records verified.")

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    current_ids = {
        record["experiment_id"]
        for record in existing_records
    }

    needs_write = (
        set(records) != current_ids
    )

    if needs_write:

        # Create a unique backup instead of overwriting
        # an existing backup.

        if output_path.exists():

            timestamp = datetime.now(
                timezone.utc
            ).strftime("%Y%m%dT%H%M%S%fZ")

            backup_path = output_path.with_name(
                f"results.before_baselines.{timestamp}.csv.bak"
            )

            shutil.copy2(
                output_path,
                backup_path,
            )

            print("\nBackup created:", backup_path)

        write_results(
            "classification",
            list(records.values()),
            config,
        )

        print("Results saved:", output_path)

    else:

        print("\nNo new records to save.")
        print("Existing results file preserved.")

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("CLASSIFICATION BASELINE SUMMARY")
    print("=" * 70)

    print("Models evaluated:", len(selected_models))
    print("CV folds:", config["evaluation"]["cv_folds"])
    print("New records added:", new_count)
    print("Existing records verified:", verified_count)
    print("Total experiment records:", len(records))

    print("\nPASS: All three baseline models evaluated.")
    print("PASS: Six baseline experiment records present.")
    print("PASS: Existing experiment evidence preserved.")
    print("PASS: Final test remained locked.")
    print("PASS: No tuning or model selection performed.")


if __name__ == "__main__":
    main()