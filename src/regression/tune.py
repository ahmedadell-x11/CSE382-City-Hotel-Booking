
"""Hyperparameter tuning and evaluation for original-feature regression models."""

from copy import deepcopy
from math import isfinite, isclose
from time import perf_counter

from sklearn.model_selection import ParameterGrid, PredefinedSplit

from src.data.splits import get_task_data, load_splits
from src.preprocessing.pipelines import build_model_pipeline

from src.regression.models import get_model
from src.regression.train import train_model
from src.regression.evaluate import evaluate_cv, evaluate_model
from src.regression.baseline import (
    _check_selection_freeze,
    _output_directory,
    _require_final_test_lock,
    _validate_regression_metrics,
    _build_training_diagnostics,
)

from src.tuning.search import run_search


SEARCH_METHODS = {
    "ridge": "grid",
    "decision_tree": "random",
    "random_forest": "random",
}

SCORING = "neg_mean_absolute_error"


def _validate_tuning_request(model_name: str, config: dict) -> None:
    """Validate model selection and experimental protection."""

    _require_final_test_lock(config)
    _check_selection_freeze(_output_directory(config))

    if not isinstance(model_name, str) or model_name not in SEARCH_METHODS:
        raise ValueError(
            f"Unsupported regression tuning model: {model_name!r}."
        )

    evaluation = config["evaluation"]

    if evaluation["regression_selection_metric"] != "mae":
        raise ValueError("Regression tuning requires MAE optimization.")

    if evaluation["cv_folds"] != 5:
        raise ValueError("Regression tuning requires five CV folds.")

    if config["project"]["random_state"] != 42:
        raise ValueError("Regression tuning requires random seed 42.")

    iterations = evaluation["search_iterations"]

    if type(iterations) is not int or iterations <= 0:
        raise ValueError("Search iterations must be a positive integer.")


def _get_search_space(model_name: str, config: dict) -> dict:
    """Return an independent, pipeline-compatible search space."""

    settings = config["task_settings"]["regression"]
    space = deepcopy(settings["search_spaces"][model_name])

    if not isinstance(space, dict) or not space:
        raise ValueError("Regression search space cannot be empty.")

    valid_parameters = get_model(model_name, config).get_params(deep=False)

    for parameter, values in space.items():

        if (
            not isinstance(parameter, str)
            or parameter.startswith("model__")
            or parameter not in valid_parameters
        ):
            raise ValueError(
                f"Invalid search parameter: {parameter!r}."
            )

        if not isinstance(values, list) or not values:
            raise ValueError(
                f"Search values for {parameter} must be a nonempty list."
            )

        for value in values:

            if type(value) not in (str, int, float, bool, type(None)):
                raise ValueError("Invalid search parameter value.")

            if isinstance(value, float) and not isfinite(value):
                raise ValueError("Search values must be finite.")

        if len(values) != len(set(values)):
            raise ValueError(
                f"Duplicate search values for {parameter}."
            )

    return {
        f"model__{parameter}": values
        for parameter, values in space.items()
    }


def _candidate_count(
    search_space: dict,
    method: str,
    config: dict,
) -> int:
    """Calculate the configured number of search candidates."""

    combinations = len(ParameterGrid(search_space))

    if method == "grid":
        return combinations

    if method == "random":
        return min(
            combinations,
            config["evaluation"]["search_iterations"],
        )

    raise ValueError(f"Unsupported search method: {method!r}.")


def tune_model(model_name: str, config: dict) -> dict:
    """Search for optimal original-feature regression parameters.

    Search uses only the canonical training partition and saved
    cross-validation folds. Mean CV MAE is minimized.

    The returned dictionary follows the shared run_search contract.
    This function does not fit a final model or persist official
    experiment results.
    """

    _validate_tuning_request(model_name, config)

    method = SEARCH_METHODS[model_name]
    search_space = _get_search_space(model_name, config)

    candidates = _candidate_count(search_space, method, config)

    saved = load_splits(config)

    X_train, y_train = get_task_data(
        "regression",
        "train",
        config,
    )

    cv = PredefinedSplit(
        test_fold=saved["train"]["cv_fold"].to_numpy()
    )

    pipeline = build_model_pipeline(
        task="regression",
        estimator=get_model(model_name, config),
        config=config,
        scale_numeric=(model_name == "ridge"),
        dense_output=False,
    )

    print(f"\n=== {model_name.upper()} HYPERPARAMETER SEARCH ===")
    print("Search method:", method)
    print("Candidate configurations:", candidates)
    print("CV folds:", config["evaluation"]["cv_folds"])
    print(
        "Total search fits:",
        candidates * config["evaluation"]["cv_folds"],
    )
    print("Optimization metric: MAE")
    print("Training observations:", len(X_train))
    print("Canonical split hash:", saved["manifest"]["split_hash"])
    print("Final test locked: True", flush=True)

    result = run_search(
        pipeline,
        search_space,
        X_train,
        y_train,
        cv,
        SCORING,
        config,
        method=method,
    )

    _validate_tuning_request(model_name, config)

    if len(result["cv_results"]) != candidates:
        raise RuntimeError("Unexpected number of evaluated candidates.")

    _validate_search_winner(model_name, result, config)

    print("\nSearch completed.")
    print("Best parameters:", result["best_params"])
    print(f"Best CV MAE: {result['best_cv_score']:.4f}")
    print(
        f"Search elapsed time: {result['fit_seconds']:.2f}s",
        flush=True,
    )

    return result


def _validate_search_winner(
    model_name: str,
    search_result: dict,
    config: dict,
) -> None:
    """Verify that the selected parameters represent a valid winner."""

    expected_fields = {
        "best_params",
        "best_cv_score",
        "search_space",
        "optimization_metric",
        "cv_results",
        "fit_seconds",
    }

    if not isinstance(search_result, dict):
        raise ValueError("Search result must be a dictionary.")

    if set(search_result) != expected_fields:
        raise ValueError("Invalid search result fields.")

    if search_result["optimization_metric"] != "mae":
        raise ValueError("Search result must optimize MAE.")

    space = {
        key.removeprefix("model__"): values
        for key, values in _get_search_space(model_name, config).items()
    }

    if search_result["search_space"] != space:
        raise ValueError("Search space does not match configuration.")

    best_params = search_result["best_params"]

    if not isinstance(best_params, dict):
        raise ValueError("Best parameters must be a dictionary.")

    if set(best_params) != set(space):
        raise ValueError("Invalid best parameter names.")

    for name, value in best_params.items():
        if value not in space[name]:
            raise ValueError(
                f"Best parameter {name} is outside the search space."
            )

    best_score = search_result["best_cv_score"]

    if (
        type(best_score) not in (int, float)
        or not isfinite(best_score)
        or best_score < 0
    ):
        raise ValueError("Invalid best CV MAE.")

    duration = search_result["fit_seconds"]

    if (
        type(duration) not in (int, float)
        or not isfinite(duration)
        or duration < 0
    ):
        raise ValueError("Invalid search runtime.")

    candidates = search_result["cv_results"]

    expected_count = _candidate_count(
        space,
        SEARCH_METHODS[model_name],
        config,
    )

    if (
        not isinstance(candidates, list)
        or len(candidates) != expected_count
    ):
        raise ValueError("Invalid search candidate count.")

    successful = []

    for candidate in candidates:

        if not isinstance(candidate, dict):
            raise ValueError("Invalid search candidate structure.")

        if candidate.get("status") not in {"ok", "failed"}:
            raise ValueError("Invalid search candidate status.")

        if candidate["status"] != "ok":
            continue

        score = candidate["mean_score"]

        if (
            type(score) not in (int, float)
            or not isfinite(score)
            or score < 0
        ):
            raise ValueError("Invalid successful candidate MAE.")

        successful.append(candidate)

    if not successful:
        raise ValueError("No successful search candidates.")

    optimal_score = min(
        candidate["mean_score"]
        for candidate in successful
    )

    if not isclose(
        best_score,
        optimal_score,
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError("Reported search winner is not optimal.")

    if not any(
        candidate["params"] == best_params
        and isclose(
            candidate["mean_score"],
            best_score,
            rel_tol=1e-9,
            abs_tol=1e-12,
        )
        for candidate in successful
    ):
        raise ValueError(
            "Best parameters do not match a successful candidate."
        )


def evaluate_tuned_model(
    model_name: str,
    search_result: dict,
    config: dict,
) -> dict:
    """Evaluate the winning original-feature configuration.

    Perform canonical CV with all regression metrics, fit the complete
    training partition, and evaluate training and validation performance.

    No official experiment files are written.
    """

    _validate_tuning_request(model_name, config)
    _validate_search_winner(model_name, search_result, config)

    start = perf_counter()
    saved = load_splits(config)

    best_params = deepcopy(search_result["best_params"])

    estimator = get_model(model_name, config)
    estimator.set_params(**best_params)

    cv_pipeline = build_model_pipeline(
        task="regression",
        estimator=estimator,
        config=config,
        scale_numeric=(model_name == "ridge"),
        dense_output=False,
    )

    print(f"\n=== {model_name.upper()} TUNED EVALUATION ===")
    print("Best parameters:", best_params)

    # Evaluate the winning configuration on the canonical CV folds.
    print(
        f"[{model_name}] [1/4] Evaluating winning configuration "
        "with canonical CV...",
        flush=True,
    )

    cv_record = evaluate_cv(
        cv_pipeline,
        model_name,
        config,
        configuration="tuned",
        representation="original",
    )

    _validate_regression_metrics(cv_record["metrics"])

    search_mae = search_result["best_cv_score"]
    evaluation_mae = cv_record["metrics"]["mae"]

    if not isclose(
        search_mae,
        evaluation_mae,
        rel_tol=1e-9,
        abs_tol=1e-8,
    ):
        raise ValueError(
            "Winning configuration CV MAE does not match "
            f"the search result: {evaluation_mae} vs {search_mae}."
        )

    print(
        f"[{model_name}] CV MAE: {evaluation_mae:.4f}",
        flush=True,
    )

    _validate_tuning_request(model_name, config)

    # Fit a fresh pipeline using the complete training partition.
    print(
        f"[{model_name}] [2/4] Fitting the complete "
        "training partition...",
        flush=True,
    )

    fitted_pipeline = train_model(
        model_name,
        config,
        params=best_params,
        split="train",
    )

    print(
        f"[{model_name}] Training fit time: "
        f"{fitted_pipeline.fit_seconds_:.2f}s.",
        flush=True,
    )

    # Evaluate training performance without refitting.
    print(
        f"[{model_name}] [3/4] Evaluating training performance...",
        flush=True,
    )

    train_record = evaluate_model(
        fitted_pipeline,
        model_name,
        config,
        configuration="tuned",
        split="train",
        representation="original",
    )

    # Evaluate independent validation performance.
    print(
        f"[{model_name}] [4/4] Evaluating validation performance...",
        flush=True,
    )

    validation_record = evaluate_model(
        fitted_pipeline,
        model_name,
        config,
        configuration="tuned",
        split="validation",
        representation="original",
    )

    expected_parameters = estimator.get_params(deep=False)
    split_hash = saved["manifest"]["split_hash"]

    # Verify the consistency of all generated evaluation records.
    for record, split in (
        (cv_record, "cv"),
        (train_record, "train"),
        (validation_record, "validation"),
    ):

        _validate_regression_metrics(record["metrics"])

        expected_id = (
            f"regression:{model_name}:tuned:"
            f"original:{split}:supervised"
        )

        if record["experiment_id"] != expected_id:
            raise ValueError("Invalid tuned experiment identifier.")

        if record["parameters"] != expected_parameters:
            raise ValueError("Inconsistent tuned parameters.")

        if record["split_hash"] != split_hash:
            raise ValueError("Inconsistent canonical split identity.")

        duration = record["training_time"]

        if (
            type(duration) not in (int, float)
            or not isfinite(duration)
            or duration < 0
        ):
            raise ValueError("Invalid tuned training runtime.")

        if split != "cv":

            metrics = record["metrics"]

            if not isclose(
                metrics["rmse"],
                metrics["mse"] ** 0.5,
                rel_tol=1e-9,
                abs_tol=1e-8,
            ):
                raise ValueError("Inconsistent RMSE and MSE.")

    if (
        train_record["training_time"]
        != validation_record["training_time"]
    ):
        raise ValueError("Inconsistent full-training runtimes.")

    diagnostics = _build_training_diagnostics(
        train_record,
        saved,
        config,
    )

    _validate_tuning_request(model_name, config)

    elapsed = perf_counter() - start

    print(
        f"[{model_name}] Tuned evaluation completed "
        f"in {elapsed:.2f}s.",
        flush=True,
    )

    return {
        "records": [cv_record, validation_record],
        "training_diagnostics": diagnostics,
        "elapsed_seconds": elapsed,
    }
