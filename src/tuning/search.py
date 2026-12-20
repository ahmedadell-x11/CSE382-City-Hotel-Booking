
"""Shared hyperparameter search for supervised learning."""

from time import perf_counter

import numpy as np
import pandas as pd

from src.data.splits import load_splits
from sklearn.base import clone
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    ParameterGrid,
    PredefinedSplit,
)
from sklearn.pipeline import Pipeline


SCORING_METRICS = {
    "neg_mean_absolute_error": "mae",
    "f1": "f1",
}


def _validate_canonical_cv(
    X: pd.DataFrame,
    cv: PredefinedSplit,
    config: dict,
) -> None:
    """Verify training rows and CV folds against canonical splits."""

    saved = load_splits(config)

    canonical_train = saved["train"]

    expected_ids = canonical_train["row_id"].to_numpy()

    supplied_ids = X.index.to_numpy()

    if not pd.api.types.is_integer_dtype(X.index.dtype):
        raise ValueError(
            "Training index must contain integer row IDs."
        )

    if not np.array_equal(supplied_ids, expected_ids):
        raise ValueError(
            "Training row IDs do not match the canonical "
            "training partition in its saved order."
        )

    expected_folds = canonical_train["cv_fold"].to_numpy()

    supplied_folds = np.asarray(cv.test_fold)

    if not np.array_equal(
        supplied_folds,
        expected_folds,
    ):
        raise ValueError(
            "CV fold assignments do not match the "
            "canonical saved training folds."
        )


def _validate_search_inputs(
    pipeline: Pipeline,
    search_space: dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv: PredefinedSplit,
    scoring: str,
    config: dict,
    method: str,
) -> None:
    """Validate search inputs and shared CV requirements."""

    if not isinstance(pipeline, Pipeline):
        raise ValueError("Expected a sklearn Pipeline.")

    if "preprocess" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain preprocessing.")

    if "model" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain a model step.")

    if method not in {"grid", "random"}:
        raise ValueError(
            "Search method must be 'grid' or 'random'."
        )

    if scoring not in SCORING_METRICS:
        raise ValueError(
            f"Unsupported scoring metric: {scoring}."
        )

    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a pandas DataFrame.")

    if not isinstance(y, pd.Series):
        raise ValueError("y must be a pandas Series.")

    if X.empty or y.empty:
        raise ValueError("Training data cannot be empty.")

    if not X.index.equals(y.index):
        raise ValueError(
            "Training features and targets are not aligned."
        )

    if not X.index.is_unique:
        raise ValueError("Training row IDs must be unique.")

    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError("Targets must be finite.")

    if scoring == "f1":
        if not y.isin([0, 1]).all():
            raise ValueError(
                "Classification targets must be 0 or 1."
            )

    if not isinstance(cv, PredefinedSplit):
        raise ValueError(
            "Use the saved folds through PredefinedSplit."
        )

    folds = np.asarray(cv.test_fold)

    if len(folds) != len(X):
        raise ValueError(
            "CV assignments do not match training rows."
        )

    expected_folds = config["evaluation"]["cv_folds"]

    if expected_folds != 5:
        raise ValueError("Exactly five CV folds are required.")

    if set(folds) != set(range(expected_folds)):
        raise ValueError("Invalid CV fold assignments.")

    if config["project"]["random_state"] != 42:
        raise ValueError("The search seed must be 42.")

    if config["evaluation"]["final_test_locked"] is not True:
        raise ValueError(
            "The final test set must remain locked during tuning."
        )

    # Verify the actual canonical training rows and folds.
    _validate_canonical_cv(X, cv, config)

    if not isinstance(search_space, dict) or not search_space:
        raise ValueError("Search space cannot be empty.")

    valid_parameters = pipeline.get_params(deep=True)

    for parameter, values in search_space.items():

        if not parameter.startswith("model__"):
            raise ValueError(
                f"Search parameter must use model__ prefix: "
                f"{parameter}"
            )

        if parameter not in valid_parameters:
            raise ValueError(
                f"Unknown model parameter: {parameter}."
            )

        if not isinstance(values, list) or not values:
            raise ValueError(
                f"Search values for {parameter} "
                "must be a nonempty list."
            )


def _native_value(value):
    """Convert numpy scalars to JSON-compatible Python values."""

    if isinstance(value, np.generic):
        return value.item()

    return value


def _unprefix_params(params: dict) -> dict:
    """Remove model__ prefixes from estimator parameters."""

    return {
        key.removeprefix("model__"): _native_value(value)
        for key, value in params.items()
    }


def _report_score(value, scoring: str) -> float | None:
    """Convert sklearn scores into report-friendly values."""

    value = float(value)

    if not np.isfinite(value):
        return None

    if scoring == "neg_mean_absolute_error":
        return -value

    return value


def _format_cv_results(
    raw_results: dict,
    scoring: str,
    n_folds: int,
) -> list[dict]:
    """Convert sklearn CV results into handbook candidate records."""

    candidates = []

    for index, params in enumerate(raw_results["params"]):

        fold_scores = [
            _report_score(
                raw_results[f"split{fold}_test_score"][index],
                scoring,
            )
            for fold in range(n_folds)
        ]

        failed = any(
            score is None
            for score in fold_scores
        )

        mean_score = _report_score(
            raw_results["mean_test_score"][index],
            scoring,
        )

        std_score = float(
            raw_results["std_test_score"][index]
        )

        fit_seconds = float(
            raw_results["mean_fit_time"][index]
        )

        if not np.isfinite(std_score):
            std_score = None

        if not np.isfinite(fit_seconds):
            fit_seconds = None

        candidates.append({
            "params": _unprefix_params(params),

            "mean_score": None if failed else mean_score,

            "std_score": None if failed else std_score,

            "fold_scores": fold_scores,

            "fit_seconds": fit_seconds,

            "status": "failed" if failed else "ok",

            "reason": (
                "One or more cross-validation folds failed "
                "or produced a nonfinite score. "
                "Inspect sklearn warnings for details."
                if failed
                else None
            ),
        })

    return candidates


def run_search(
    pipeline: Pipeline,
    search_space: dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv: PredefinedSplit,
    scoring: str,
    config: dict,
    *,
    method: str,
) -> dict:
    """Tune a supervised pipeline using saved training CV folds."""

    _validate_search_inputs(
        pipeline,
        search_space,
        X,
        y,
        cv,
        scoring,
        config,
        method,
    )

    seed = config["project"]["random_state"]

    evaluation = config["evaluation"]

    n_jobs = evaluation["n_jobs"]

    n_folds = evaluation["cv_folds"]

    # Never modify or fit the caller's original pipeline.
    estimator = clone(pipeline)

    # Avoid nested parallelism in ensemble models.
    if "model__n_jobs" in estimator.get_params():
        estimator.set_params(model__n_jobs=1)

    # Match the classification metric implementation.
    scorer = (
        make_scorer(
            f1_score,
            pos_label=1,
            zero_division=0,
        )
        if scoring == "f1"
        else scoring
    )

    common_settings = {
        "estimator": estimator,
        "scoring": scorer,
        "cv": cv,
        "n_jobs": n_jobs,
        "refit": False,
        "error_score": np.nan,
        "return_train_score": False,
    }

    # Grid Search evaluates every candidate.
    if method == "grid":

        search = GridSearchCV(
            param_grid=search_space,
            **common_settings,
        )

    # Randomized Search evaluates a limited subset.
    else:

        total_combinations = len(
            ParameterGrid(search_space)
        )

        n_iter = min(
            evaluation["search_iterations"],
            total_combinations,
        )

        if n_iter <= 0:
            raise ValueError(
                "Search iterations must be positive."
            )

        search = RandomizedSearchCV(
            param_distributions=search_space,
            n_iter=n_iter,
            random_state=seed,
            **common_settings,
        )

    # Measure actual search runtime.
    start = perf_counter()

    search.fit(X, y)

    fit_seconds = perf_counter() - start

    candidates = _format_cv_results(
        search.cv_results_,
        scoring,
        n_folds,
    )

    valid_candidates = [
        candidate
        for candidate in candidates
        if candidate["status"] == "ok"
        and candidate["mean_score"] is not None
    ]

    if not valid_candidates:
        raise ValueError(
            "No valid hyperparameter configurations found."
        )

    # Report MAE as a positive value and minimize it.
    if scoring == "neg_mean_absolute_error":

        best = min(
            valid_candidates,
            key=lambda candidate: candidate["mean_score"],
        )

    # F1 is maximized.
    else:

        best = max(
            valid_candidates,
            key=lambda candidate: candidate["mean_score"],
        )

    return {
        "best_params": best["params"],

        "best_cv_score": best["mean_score"],

        "search_space": {
            key.removeprefix("model__"): [
                _native_value(value)
                for value in values
            ]
            for key, values in search_space.items()
        },

        "optimization_metric": SCORING_METRICS[scoring],

        "cv_results": candidates,

        "fit_seconds": float(fit_seconds),
    }
