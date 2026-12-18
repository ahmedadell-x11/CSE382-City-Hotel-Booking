"""Controlled PCA and LDA development experiments."""

from time import perf_counter
import numpy as np

from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit, cross_validate

from src.data.splits import get_task_data, load_splits

from src.evaluation.metrics import (
    regression_metrics,
    classification_metrics,
)

from src.preprocessing.pipelines import build_model_pipeline

from src.features.pca import (
    build_pca_pipeline,
    GuardedDensePreprocessor,
)

from src.features.lda import build_lda_pipeline

from src.utils.config import (
    PROJECT_ROOT,
    load_config_for_tasks,
)


EXPERIMENTS = {
    "regression": ("original", "pca"),
    "classification": ("original", "pca", "lda"),
}


def get_reference_model(task: str, config: dict):
    """Reuse the model constructors provided by the task owners."""

    settings = config["task_settings"]["dimensionality_reduction"]

    if task == "regression":

        from src.regression.models import get_model

        model_name = settings["regression_model"]

    elif task == "classification":

        from src.classification.models import get_model

        model_name = settings["classification_model"]

    else:
        raise ValueError(f"Unsupported task: {task}")

    return model_name, get_model(model_name, config)


def build_experiment_pipeline(
    task: str,
    representation: str,
    estimator,
    config: dict,
):
    """Build an unfitted pipeline for one representation."""

    if representation not in EXPERIMENTS.get(task, ()):

        raise ValueError(
            f"Invalid representation {representation} for {task}."
        )

    if representation == "pca":

        return build_pca_pipeline(
            task,
            estimator,
            config,
        )

    if representation == "lda":

        return build_lda_pipeline(
            task,
            estimator,
            config,
        )

    # Original representation: no dimensionality reducer.
    pipeline = build_model_pipeline(
        task=task,
        estimator=estimator,
        config=config,
        scale_numeric=True,
        dense_output=True,
    )

    preprocessor = pipeline.named_steps["preprocess"]

    pipeline.set_params(
        preprocess=GuardedDensePreprocessor(
            **preprocessor.get_params(deep=False)
        )
    )

    return pipeline


def calculate_metrics(
    task: str,
    pipeline,
    X,
    y,
    config: dict,
) -> dict:
    """Evaluate a fitted pipeline without refitting."""

    if task == "regression":

        predictions = pipeline.predict(X)

        return regression_metrics(
            y,
            predictions,
        )

    if task != "classification":
        raise ValueError(f"Unsupported task: {task}")

    classes = list(
        pipeline.named_steps["model"].classes_
    )

    if classes != [0, 1]:
        raise ValueError("Expected binary classes [0, 1].")

    threshold = config["task_settings"]["classification"][
        "decision_threshold"
    ]

    probabilities = pipeline.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return classification_metrics(
        y,
        predictions,
        probabilities,
    )


def aggregate_fold_metrics(fold_metrics: list[dict]) -> dict:
    """Calculate mean CV metrics and sum confusion matrices."""

    if not fold_metrics:
        raise ValueError("No cross-validation metrics supplied.")

    result = {}

    for name in fold_metrics[0]:

        values = [
            metrics[name]
            for metrics in fold_metrics
        ]

        if name == "confusion_matrix":

            result[name] = np.sum(
                values,
                axis=0,
            ).tolist()

        elif any(value is None for value in values):

            result[name] = None

        else:

            result[name] = float(
                np.mean(values)
            )

    return result


def make_record(
    model_name: str,
    representation: str,
    parameters: dict,
    split: str,
    metrics: dict,
    training_time: float,
    split_hash: str,
    config: dict,
) -> dict:
    """Construct a standardized dimensionality reduction record."""

    experiment_id = (
        f"dimensionality_reduction:{model_name}:baseline:"
        f"{representation}:{split}:supervised"
    )

    schema_version = config["project"]["schema_version"]

    return {
        "experiment_id": experiment_id,
        "task": "dimensionality_reduction",
        "model": model_name,
        "configuration": "baseline",
        "representation": representation,
        "preprocessing": f"schema_v{schema_version}:scaled:dense",
        "parameters": parameters,
        "evaluation_split": split,
        "metrics": metrics,
        "training_time": float(training_time),
        "split_hash": split_hash,
        "seed": config["project"]["random_state"],
        "sample_id": "supervised",
    }


def run_task_experiments(
    task: str,
    config: dict,
    representations=None,
) -> list[dict]:
    """Run the development comparisons for one supervised task."""

    if task not in EXPERIMENTS:
        raise ValueError(f"Unsupported task: {task}")

    if not config["evaluation"]["final_test_locked"]:

        raise PermissionError(
            "Development experiments require the final test lock."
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

    model_name, estimator = get_reference_model(
        task,
        config,
    )

    X_train, y_train = get_task_data(
        task,
        "train",
        config,
    )

    X_validation, y_validation = get_task_data(
        task,
        "validation",
        config,
    )

    saved = load_splits(config)

    training_rows = saved["train"]

    validation_rows = saved["validation"]

    if not X_train.index.equals(y_train.index):

        raise ValueError("Training features and targets are misaligned.")

    if not X_validation.index.equals(y_validation.index):

        raise ValueError("Validation features and targets are misaligned.")

    if not np.array_equal(
        X_train.index.to_numpy(),
        training_rows["row_id"].to_numpy(),
    ):

        raise ValueError("Training rows do not match canonical order.")

    if not np.array_equal(
        X_validation.index.to_numpy(),
        validation_rows["row_id"].to_numpy(),
    ):

        raise ValueError("Validation rows do not match canonical order.")

    fold_ids = training_rows["cv_fold"].to_numpy()

    expected_folds = config["evaluation"]["cv_folds"]

    if set(fold_ids) != set(range(expected_folds)):

        raise ValueError("Invalid canonical CV folds.")

    cv = PredefinedSplit(
        test_fold=fold_ids,
    )

    split_hash = saved["manifest"]["split_hash"]

    records = []

    for representation in (representations or EXPERIMENTS[task]):
        
        print(
            f"Running {model_name} | {representation}",
            flush=True,
        )

        pipeline = build_experiment_pipeline(
            task,
            representation,
            estimator,
            config,
        )

        scoring = (
            "neg_mean_absolute_error"
            if task == "regression"
            else "f1"
        )

        # Each CV fold fits its own preprocessing,
        # reducer and prediction model.
        cv_result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_estimator=True,
            n_jobs=config["evaluation"]["n_jobs"],
            error_score="raise",
        )

        fold_metrics = []

        for (_, validation_indices), fitted in zip(
            cv.split(X_train),
            cv_result["estimator"],
        ):

            metrics = calculate_metrics(
                task,
                fitted,
                X_train.iloc[validation_indices],
                y_train.iloc[validation_indices],
                config,
            )

            fold_metrics.append(metrics)

        cv_metrics = aggregate_fold_metrics(
            fold_metrics,
        )

        parameters = estimator.get_params(deep=False)

        records.append(
            make_record(
                model_name,
                representation,
                parameters,
                "cv",
                cv_metrics,
                np.sum(cv_result["fit_time"]),
                split_hash,
                config,
            )
        )

        # Independently fit on the full training partition.
        fitted_pipeline = clone(pipeline)

        start = perf_counter()

        fitted_pipeline.fit(
            X_train,
            y_train,
        )

        fit_seconds = perf_counter() - start

        validation_metrics = calculate_metrics(
            task,
            fitted_pipeline,
            X_validation,
            y_validation,
            config,
        )

        records.append(
            make_record(
                model_name,
                representation,
                parameters,
                "validation",
                validation_metrics,
                fit_seconds,
                split_hash,
                config,
            )
        )

    return records


def run_experiments(config: dict) -> list[dict]:
    """Run all five required baseline configurations."""

    return (
        run_task_experiments("regression", config)
        + run_task_experiments("classification", config)
    )


def main():
    """Execute and persist controlled development experiments."""

    import argparse

    from src.features.persistence import (
        run_and_persist_baselines,
    )

    parser = argparse.ArgumentParser(
        description=(
            "Run controlled dimensionality reduction "
            "baseline experiments."
        )
    )

    parser.add_argument(
        "--task",
        choices=[
            "regression",
            "classification",
            "all",
        ],
        required=True,
    )

    args = parser.parse_args()

    tasks = (
        ["regression", "classification"]
        if args.task == "all"
        else [args.task]
    )

    config = load_config_for_tasks(
        tasks + ["dimensionality_reduction"]
    )

    records = run_and_persist_baselines(
        tasks,
        config,
        runner=run_task_experiments,
        representations=EXPERIMENTS,
    )

    print("\nEXPERIMENT RESULTS")
    print("=" * 65)

    for record in records:

        print(
            record["model"],
            record["representation"],
            record["evaluation_split"],
        )

        for name, value in record["metrics"].items():

            if isinstance(value, float):
                print(f"  {name}: {value:.6f}")

            else:
                print(f"  {name}: {value}")

        print(
            f"  training_time: "
            f"{record['training_time']:.6f} seconds"
        )

        print("-" * 65)

    output = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "dimensionality_reduction"
        / "results.csv"
    )

    print(f"\nSaved {len(records)} new experiment records.")
    print(f"Results file: {output}")
    print("Final test partition remains locked.")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()