"""Tune reduced models using canonical folds and preserve search evidence."""

import argparse
import json
import os
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit, cross_validate

from src.data.splits import get_task_data, load_splits
from src.features.experiments import (
    aggregate_fold_metrics,
    build_experiment_pipeline,
    calculate_metrics,
    get_reference_model,
    make_record,
)
from src.features.persistence import (
    _check_protection,
    _read_records,
    _snapshot,
)
from src.tuning.experiment_logger import (
    _canonical_split_hash,
    _check_split_identity,
    _validate_search_record,
    write_results,
    write_search_results,
)
from src.tuning.search import run_search
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


def _publish_evidence(
    staged_search,
    search_path,
    staged_results,
    result_path,
    old_search,
):
    """Publish both evidence files or restore the prior search JSON."""

    os.replace(staged_search, search_path)

    try:
        os.replace(staged_results, result_path)
    except Exception:
        if old_search is None:
            search_path.unlink(missing_ok=True)
        else:
            search_path.write_bytes(old_search)
        raise


def run(task, representation, config):
    """Run one reduced-model search and save its evidence."""

    if task not in {"regression", "classification"}:
        raise ValueError("Unsupported task.")

    allowed = (
        {"pca"}
        if task == "regression"
        else {"pca", "lda"}
    )

    if representation not in allowed:
        raise ValueError("Unsupported reduced representation.")

    _check_protection([task], config)

    model, estimator = get_reference_model(task, config)

    directory = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "dimensionality_reduction"
    )

    directory.mkdir(parents=True, exist_ok=True)

    result_path = directory / "results.csv"
    search_path = directory / "search_results.json"
    lock = directory / "results.csv.lock"

    with lock.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))

    try:
        old_csv = _snapshot(result_path)
        old_search = _snapshot(search_path)

        split_hash = _canonical_split_hash(config)
        existing = _read_records(old_csv, split_hash)

        baseline = [
            record
            for record in existing
            if record["model"] == model
            and record["configuration"] == "baseline"
            and record["representation"] == representation
        ]

        if (
            len(baseline) != 2
            or {
                record["evaluation_split"]
                for record in baseline
            } != {"cv", "validation"}
        ):
            raise ValueError(
                "Complete reduced baseline is required before tuning."
            )

        if any(
            record["model"] == model
            and record["configuration"] == "tuned"
            and record["representation"] == representation
            for record in existing
        ):
            raise ValueError(
                "Tuned results already exist; refusing to overwrite."
            )

        searches = (
            json.loads(old_search)
            if old_search is not None
            else []
        )

        if not isinstance(searches, list):
            raise ValueError("Existing search evidence is invalid.")

        for record in searches:
            _validate_search_record(
                "dimensionality_reduction",
                record,
                config,
            )
            _check_split_identity(record, split_hash)

        if any(
            record["model"] == model
            and record["representation"] == representation
            for record in searches
        ):
            raise ValueError(
                "Search evidence already exists; refusing to overwrite."
            )

        X, y = get_task_data(task, "train", config)
        X_val, y_val = get_task_data(task, "validation", config)
        saved = load_splits(config)

        if (
            not X.index.equals(y.index)
            or not X_val.index.equals(y_val.index)
        ):
            raise ValueError("Features and targets are misaligned.")

        if not np.array_equal(
            X.index.to_numpy(),
            saved["train"]["row_id"].to_numpy(),
        ):
            raise ValueError("Training rows are not canonical.")

        if not np.array_equal(
            X_val.index.to_numpy(),
            saved["validation"]["row_id"].to_numpy(),
        ):
            raise ValueError("Validation rows are not canonical.")

        cv = PredefinedSplit(
            saved["train"]["cv_fold"].to_numpy()
        )

        space = config["task_settings"][task][
            "search_spaces"
        ][model]

        scoring = (
            "neg_mean_absolute_error"
            if task == "regression"
            else "f1"
        )

        pipeline = build_experiment_pipeline(
            task,
            representation,
            estimator,
            config,
        )

        found = run_search(
            pipeline,
            {
                "model__" + name: values
                for name, values in space.items()
            },
            X,
            y,
            cv,
            scoring,
            config,
            method="grid",
        )

        search_record = {
            "task": "dimensionality_reduction",
            "model": model,
            "representation": representation,
            "method": "grid",
            "search_space": found["search_space"],
            "optimization_metric": found["optimization_metric"],
            "best_params": found["best_params"],
            "best_cv_score": found["best_cv_score"],
            "fit_seconds": found["fit_seconds"],
            "split_hash": split_hash,
            "candidates": found["cv_results"],
        }

        tuned = clone(pipeline).set_params(
            **{
                "model__" + name: value
                for name, value in found["best_params"].items()
            }
        )

        scores = cross_validate(
            tuned,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_estimator=True,
            n_jobs=config["evaluation"]["n_jobs"],
            error_score="raise",
        )

        folds = [
            calculate_metrics(
                task,
                fitted,
                X.iloc[indices],
                y.iloc[indices],
                config,
            )
            for (_, indices), fitted in zip(
                cv.split(X),
                scores["estimator"],
            )
        ]

        cv_metrics = aggregate_fold_metrics(folds)
        criterion = "mae" if task == "regression" else "f1"

        if not np.isclose(
            cv_metrics[criterion],
            found["best_cv_score"],
            rtol=1e-8,
            atol=1e-10,
        ):
            raise ValueError(
                "Search winner and evaluation CV metrics differ."
            )

        start = perf_counter()
        tuned.fit(X, y)
        validation_time = perf_counter() - start

        val_metrics = calculate_metrics(
            task,
            tuned,
            X_val,
            y_val,
            config,
        )

        parameters = tuned.named_steps[
            "model"
        ].get_params(deep=False)

        new = [
            make_record(
                model,
                representation,
                parameters,
                "cv",
                cv_metrics,
                float(sum(scores["fit_time"])),
                split_hash,
                config,
            ),
            make_record(
                model,
                representation,
                parameters,
                "validation",
                val_metrics,
                validation_time,
                split_hash,
                config,
            ),
        ]

        for record in new:
            record["configuration"] = "tuned"
            record["experiment_id"] = record[
                "experiment_id"
            ].replace(":baseline:", ":tuned:")

        with TemporaryDirectory(dir=directory) as temporary:
            staged_config = {
                **config,
                "paths": {
                    **config["paths"],
                    "outputs": temporary,
                },
            }

            write_results(
                "dimensionality_reduction",
                existing + new,
                staged_config,
            )

            write_search_results(
                "dimensionality_reduction",
                searches + [search_record],
                staged_config,
            )

            _check_protection([task], config)

            if (
                _snapshot(result_path) != old_csv
                or _snapshot(search_path) != old_search
            ):
                raise RuntimeError(
                    "Evidence changed during tuning."
                )

            staged_directory = os.path.join(
                temporary,
                "dimensionality_reduction",
            )

            _publish_evidence(
                os.path.join(
                    staged_directory,
                    "search_results.json",
                ),
                search_path,
                os.path.join(
                    staged_directory,
                    "results.csv",
                ),
                result_path,
                old_search,
            )

        return new, search_record

    finally:
        lock.unlink(missing_ok=True)


def main():
    """Run one requested reduced-model tuning experiment."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        choices=["regression", "classification"],
        required=True,
    )

    parser.add_argument(
        "--representation",
        choices=["pca", "lda"],
        required=True,
    )

    args = parser.parse_args()

    config = load_config_for_tasks(
        [args.task, "dimensionality_reduction"]
    )

    records, search = run(
        args.task,
        args.representation,
        config,
    )

    print(
        f"Saved {len(records)} tuned records and "
        f"{len(search['candidates'])} candidates."
    )

    print(
        f"Best parameters: {search['best_params']}; "
        f"CV {search['optimization_metric']}: "
        f"{search['best_cv_score']}"
    )

    print(f"Validation metrics: {records[-1]['metrics']}")

    print(
        f"Search wall time: "
        f"{search['fit_seconds']:.3f} seconds"
    )


if __name__ == "__main__":
    main()
