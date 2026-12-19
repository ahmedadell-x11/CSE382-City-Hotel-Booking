"""Tests for comparison, model selection and evaluation plots."""

import hashlib
import json

from pathlib import Path

import pytest

from sklearn.model_selection import ParameterGrid, ParameterSampler

from src.evaluation.comparison import (
    compare_results,
    freeze_selection,
)

from src.evaluation.plots import (
    plot_model_comparison,
)

from src.tuning.experiment_logger import (
    MODEL_IDS,
    RESULT_COLUMNS,
    write_results,
    write_search_results,
)


HASH = "a" * 64


# ============================================================
# SYNTHETIC EXPERIMENT FIXTURES
# ============================================================


@pytest.fixture
def config(tmp_path):

    splits = tmp_path / "splits"

    splits.mkdir()

    (splits / "split_manifest.json").write_text(
        json.dumps({
            "split_hash": HASH,
        }),
        encoding="utf-8",
    )

    return {
        "project": {
            "random_state": 42,
        },
        "paths": {
            "outputs": str(tmp_path / "outputs"),
        },
        "split": {
            "directory": str(splits),
        },
        "evaluation": {
            "final_test_locked": True,
            "cv_folds": 5,
            "search_iterations": 1,
        },
        "task_settings": {
            "regression": {
                "search_spaces": {
                    "decision_tree": {
                        "max_depth": [20],
                    },
                    "random_forest": {
                        "n_estimators": [200],
                    },
                    "ridge": {
                        "alpha": [0.1, 1.0],
                    },
                },
            },
            "classification": {
                "search_spaces": {
                    "decision_tree": {
                        "max_depth": [20],
                    },
                    "logistic_regression": {
                        "C": [0.1, 1.0],
                    },
                    "random_forest": {
                        "n_estimators": [200],
                    },
                },
            },
        },
    }


def record(
    task,
    model,
    configuration="baseline",
    representation="original",
    split="validation",
    score=10.0,
    params=None,
):
    """Construct a synthetic experiment record."""

    underlying = task

    if task == "dimensionality_reduction":

        underlying = (
            "regression"
            if model == "ridge"
            else "classification"
        )

    if underlying == "regression":

        metrics = {
            "mae": score,
            "mse": score**2,
            "rmse": score,
            "r2": 0.5,
        }

    else:

        metrics = {
            "accuracy": 0.7,
            "precision": 0.6,
            "recall": 0.5,
            "f1": score,
            "roc_auc": 0.75,
            "pr_auc": 0.6,
            "confusion_matrix": [
                [50, 10],
                [20, 20],
            ],
        }

    return {
        "experiment_id": (
            f"{task}:{model}:{configuration}:"
            f"{representation}:{split}:supervised"
        ),
        "task": task,
        "model": model,
        "configuration": configuration,
        "representation": representation,
        "preprocessing": (
            "schema_v1:scaled:dense"
            if task == "dimensionality_reduction"
            else "schema_v1:scaled:sparse"
        ),
        "parameters": (
            {} if params is None else params
        ),
        "evaluation_split": split,
        "metrics": metrics,
        "training_time": 0.1,
        "split_hash": HASH,
        "seed": 42,
        "sample_id": "supervised",
    }


def pair(
    task,
    model,
    configuration="baseline",
    representation="original",
    cv=10.0,
    validation=10.0,
    params=None,
):
    """Create matching CV and validation records."""

    return [
        record(
            task,
            model,
            configuration,
            representation,
            split,
            score,
            params,
        )
        for split, score in (
            ("cv", cv),
            ("validation", validation),
        )
    ]


def directory(config, task):

    return (
        Path(config["paths"]["outputs"])
        / task
    )


BEST_PARAMS = {
    "regression": {
        "decision_tree": {"max_depth": 20},
        "random_forest": {"n_estimators": 200},
        "ridge": {"alpha": 1.0},
    },
    "classification": {
        "decision_tree": {"max_depth": 20},
        "logistic_regression": {"C": 1.0},
        "random_forest": {"n_estimators": 200},
    },
}


def write_ordinary_search_evidence(config, task, cv_scores):
    """Write valid search evidence for every ordinary tuned model."""

    criterion = "mae" if task == "regression" else "f1"
    reference = (
        "ridge"
        if task == "regression"
        else "logistic_regression"
    )

    searches = []

    for model in sorted(MODEL_IDS[task]):

        space = config["task_settings"][task][
            "search_spaces"
        ][model]

        best = BEST_PARAMS[task][model]
        grid = list(ParameterGrid(space))
        method = "grid" if model == reference else "random"

        candidates = grid if method == "grid" else [best]
        best_score = cv_scores[model]

        def score(parameters):
            if parameters == best:
                return best_score
            return (
                best_score + 1.0
                if task == "regression"
                else best_score - 0.1
            )

        searches.append({
            "task": task,
            "model": model,
            "representation": "original",
            "method": method,
            "search_space": space,
            "optimization_metric": criterion,
            "best_params": best,
            "best_cv_score": best_score,
            "fit_seconds": 0.2,
            "split_hash": HASH,
            "candidates": [
                {
                    "params": parameters,
                    "mean_score": score(parameters),
                    "std_score": 0.0,
                    "fold_scores": [score(parameters)] * 5,
                    "fit_seconds": 0.1,
                    "status": "ok",
                    "reason": None,
                }
                for parameters in candidates
            ],
        })

    write_search_results(
        task,
        searches,
        config,
    )


def complete_regression(
    config,
    scores=None,
    reduced_tuned=False,
    include_test=False,
):
    """Create a complete synthetic regression candidate pool."""

    scores = scores or {}

    rows = []

    for model in sorted(MODEL_IDS["regression"]):

        for configuration in (
            "baseline",
            "tuned",
        ):

            cv, val = scores.get(
                (model, configuration),
                (10.0, 10.0),
            )

            rows.extend(
                pair(
                    "regression",
                    model,
                    configuration,
                    cv=cv,
                    validation=val,
                    params=(
                        BEST_PARAMS["regression"][model]
                        if configuration == "tuned"
                        else None
                    ),
                )
            )

    if include_test:

        rows.append(
            record(
                "regression",
                "decision_tree",
                split="test",
                score=0,
            )
        )

    write_results(
        "regression",
        rows,
        config,
    )

    write_ordinary_search_evidence(
        config,
        "regression",
        {
            model: scores.get(
                (model, "tuned"),
                (10.0, 10.0),
            )[0]
            for model in MODEL_IDS["regression"]
        },
    )

    reduced = (
        pair(
            "dimensionality_reduction",
            "ridge",
            cv=1,
            validation=1,
        )
        + pair(
            "dimensionality_reduction",
            "ridge",
            representation="pca",
            cv=2,
            validation=2,
        )
    )

    if reduced_tuned:

        reduced += pair(
            "dimensionality_reduction",
            "ridge",
            "tuned",
            "pca",
            cv=1,
            validation=1,
            params={
                "alpha": 0.1,
            },
        )

    write_results(
        "dimensionality_reduction",
        reduced,
        config,
    )


# ============================================================
# SYNTHETIC TUNING EVIDENCE
# ============================================================


def write_ridge_search_evidence(
    config,
    fault=None,
):
    """Generate schema-compliant synthetic tuning evidence."""

    search_space = {
        "alpha": [0.1, 1.0],
    }

    def candidate(alpha, score):

        return {
            "params": {
                "alpha": alpha,
            },
            "mean_score": score,
            "std_score": 0.0,
            "fold_scores": [score] * 5,
            "fit_seconds": 0.1,
            "status": "ok",
            "reason": None,
        }

    original = {
        "task": "regression",
        "model": "ridge",
        "representation": "original",
        "method": "grid",
        "search_space": search_space.copy(),
        "optimization_metric": "mae",
        "best_params": {
            "alpha": 1.0,
        },
        "best_cv_score": 10.0,
        "fit_seconds": 0.2,
        "split_hash": HASH,
        "candidates": [
            candidate(0.1, 11.0),
            candidate(1.0, 10.0),
        ],
    }

    reduced = {
        "task": "dimensionality_reduction",
        "model": "ridge",
        "representation": "pca",
        "method": "grid",
        "search_space": search_space.copy(),
        "optimization_metric": "mae",
        "best_params": {
            "alpha": 0.1,
        },
        "best_cv_score": 1.0,
        "fit_seconds": 0.2,
        "split_hash": HASH,
        "candidates": [
            candidate(0.1, 1.0),
            candidate(1.0, 3.0),
        ],
    }

    # Incorrect search space.

    if fault == "search_space":

        reduced["search_space"] = {
            "alpha": [0.1, 10.0],
        }

        reduced["candidates"] = [
            candidate(0.1, 1.0),
            candidate(10.0, 3.0),
        ]

    # Missing grid candidate.

    elif fault == "incomplete_grid":

        reduced["candidates"] = [
            candidate(0.1, 1.0),
        ]

    # Search winner differs from evaluated parameters.

    elif fault == "parameters":

        reduced["best_params"] = {
            "alpha": 1.0,
        }

        reduced["candidates"] = [
            candidate(0.1, 3.0),
            candidate(1.0, 1.0),
        ]

    # Search winner score differs from evaluated CV score.

    elif fault == "score":

        reduced["best_cv_score"] = 0.5

        reduced["candidates"] = [
            candidate(0.1, 0.5),
            candidate(1.0, 3.0),
        ]

    # Use the actual shared experiment logger.

    search_path = (
        directory(config, "regression")
        / "search_results.json"
    )

    ordinary = [
        record
        for record in json.loads(
            search_path.read_text(encoding="utf-8")
        )
        if record["model"] != "ridge"
    ]

    if fault != "missing_original":

        write_search_results(
            "regression",
            ordinary + [original],
            config,
        )

    else:

        write_search_results(
            "regression",
            ordinary,
            config,
        )

    if fault != "missing_reduced":

        write_search_results(
            "dimensionality_reduction",
            [reduced],
            config,
        )


# ============================================================
# COMPARISON TESTS
# ============================================================


def test_empty_comparison(config):

    results = compare_results(config)

    assert results.empty

    assert list(results.columns) == RESULT_COLUMNS


def test_read_cv_validation_and_ignore_test(config):

    rows = pair(
        "regression",
        "ridge",
    )

    rows.append(
        record(
            "regression",
            "ridge",
            split="test",
            score=0,
        )
    )

    write_results(
        "regression",
        rows,
        config,
    )

    results = compare_results(config)

    assert len(results) == 2

    assert set(results["evaluation_split"]) == {
        "cv",
        "validation",
    }

    assert isinstance(
        results.iloc[0]["metrics"],
        dict,
    )


def test_missing_cv_pair_rejected(config):

    write_results(
        "regression",
        [
            record(
                "regression",
                "ridge",
            ),
        ],
        config,
    )

    with pytest.raises(
        ValueError,
        match="Missing CV/validation",
    ):

        compare_results(config)


@pytest.mark.parametrize(
    "field",
    [
        "parameters",
        "preprocessing",
    ],
)
def test_inconsistent_pairs_rejected(
    config,
    field,
):

    rows = pair(
        "regression",
        "ridge",
    )

    rows[1][field] = (
        {"alpha": 10}
        if field == "parameters"
        else "schema_v1:unscaled:sparse"
    )

    write_results(
        "regression",
        rows,
        config,
    )

    with pytest.raises(
        ValueError,
        match="Inconsistent CV/validation",
    ):

        compare_results(config)


@pytest.mark.parametrize(
    "metric,value",
    [
        ("mae", -1),
        ("r2", 1.1),
        ("rmse", True),
    ],
)
def test_invalid_metric_rejected(
    config,
    metric,
    value,
):

    rows = pair(
        "regression",
        "ridge",
    )

    rows[0]["metrics"][metric] = value

    write_results(
        "regression",
        rows,
        config,
    )

    with pytest.raises(
        ValueError,
        match="[Mm]etric",
    ):

        compare_results(config)


def test_negative_and_undefined_r2_preserved(config):

    rows = pair(
        "regression",
        "ridge",
    )

    rows[0]["metrics"]["r2"] = -2.0

    rows[1]["metrics"]["r2"] = None

    write_results(
        "regression",
        rows,
        config,
    )

    values = {
        row["evaluation_split"]: row["metrics"]["r2"]
        for row in compare_results(config).to_dict("records")
    }

    assert values == {
        "cv": -2.0,
        "validation": None,
    }


def test_duplicate_record_rejected(config):

    write_results(
        "regression",
        pair(
            "regression",
            "ridge",
        ),
        config,
    )

    path = (
        directory(config, "regression")
        / "results.csv"
    )

    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()

    with path.open(
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            lines[1] + "\n"
        )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        compare_results(config)


def test_split_hash_mismatch_rejected(config):

    write_results(
        "regression",
        pair(
            "regression",
            "ridge",
        ),
        config,
    )

    path = (
        directory(config, "regression")
        / "results.csv"
    )

    path.write_text(
        path.read_text(
            encoding="utf-8"
        ).replace(
            HASH,
            "b" * 64,
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="[Cc]hecksum",
    ):

        compare_results(config)


def test_reduction_model_mismatch_rejected(config):

    rows = pair(
        "dimensionality_reduction",
        "ridge",
        representation="lda",
    )

    write_results(
        "dimensionality_reduction",
        rows,
        config,
    )

    with pytest.raises(
        ValueError,
        match="reduction model/representation",
    ):

        compare_results(config)


def test_common_clustering_sample_checksum(config):

    path = directory(
        config,
        "clustering",
    )

    path.mkdir(
        parents=True
    )

    sample = path / "sample_indices.csv"

    sample.write_text(
        "row_id,sample_id\n"
        "0,common_sample\n"
        "1,common_sample\n",
        encoding="utf-8",
    )

    row = {
        "experiment_id": (
            "clustering:kmeans:baseline:original:"
            "cluster_sample:common_sample"
        ),
        "task": "clustering",
        "model": "kmeans",
        "configuration": "baseline",
        "representation": "original",
        "preprocessing": "schema_v1:scaled:dense",
        "parameters": {},
        "evaluation_split": "cluster_sample",
        "metrics": {
            "silhouette": 0.3,
            "davies_bouldin": 1.0,
            "n_clusters": 2,
            "cluster_sizes": {
                "0": 1,
                "1": 1,
            },
        },
        "training_time": 0.1,
        "split_hash": hashlib.sha256(
            sample.read_bytes()
        ).hexdigest(),
        "seed": 42,
        "sample_id": "common_sample",
    }

    write_results(
        "clustering",
        [row],
        config,
    )

    assert len(
        compare_results(config)
    ) == 1

    sample.write_text(
        "changed\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="checksum mismatch",
    ):

        compare_results(config)


def test_reduction_baseline_requires_matched_control_parameters(
    config,
):

    rows = pair(
        "dimensionality_reduction",
        "ridge",
        params={
            "alpha": 1,
        },
    )

    rows += pair(
        "dimensionality_reduction",
        "ridge",
        representation="pca",
        params={
            "alpha": 10,
        },
    )

    write_results(
        "dimensionality_reduction",
        rows,
        config,
    )

    with pytest.raises(
        ValueError,
        match="differs from its control",
    ):

        compare_results(config)


# ============================================================
# R2 AND R3: MISSING ORIGINAL CONTROL TESTS
# ============================================================


@pytest.mark.parametrize(
    "model,representation,score",
    [
        ("ridge", "pca", 10.0),
        ("logistic_regression", "pca", 0.5),
        ("logistic_regression", "lda", 0.5),
    ],
)
def test_reduced_comparison_requires_original_control(
    config,
    model,
    representation,
    score,
):

    rows = pair(
        "dimensionality_reduction",
        model,
        representation=representation,
        cv=score,
        validation=score,
    )

    write_results(
        "dimensionality_reduction",
        rows,
        config,
    )

    with pytest.raises(
        ValueError,
        match="Missing original control",
    ):

        compare_results(config)


# ============================================================
# MODEL SELECTION TESTS
# ============================================================


def test_freeze_uses_validation_not_cv_or_test(config):

    complete_regression(
        config,
        {
            ("ridge", "tuned"): (8, 3),
            ("decision_tree", "baseline"): (1, 4),
        },
        include_test=True,
    )

    selected = freeze_selection(
        "regression",
        config,
    )

    assert selected["selected"]["model"] == "ridge"

    assert selected["selected"]["configuration"] == "tuned"

    assert selected["selected"]["representation"] == "original"

    assert selected["criterion"] == "mae"

    assert selected["test_evaluated"] is False

    path = (
        directory(config, "regression")
        / "selection.json"
    )

    assert json.loads(
        path.read_text()
    ) == selected


def test_freeze_uses_cv_as_first_tie_break(config):

    complete_regression(
        config,
        {
            ("ridge", "tuned"): (1, 3),
            ("decision_tree", "baseline"): (2, 3),
        },
    )

    selected = freeze_selection(
        "regression",
        config,
    )

    assert selected["selected"]["model"] == "ridge"


def test_freeze_prefers_baseline_then_lexical(config):

    complete_regression(config)

    selected = freeze_selection(
        "regression",
        config,
    )["selected"]

    assert selected["configuration"] == "baseline"

    assert selected["model"] == "decision_tree"


def test_freeze_requires_all_configurations(config):

    write_results(
        "regression",
        pair(
            "regression",
            "ridge",
        ),
        config,
    )

    with pytest.raises(
        ValueError,
        match="Missing required",
    ):

        freeze_selection(
            "regression",
            config,
        )

    assert not (
        directory(config, "regression")
        / "selection.json"
    ).exists()


def test_freeze_requires_ordinary_tuning_evidence(config):

    complete_regression(config)

    path = (
        directory(config, "regression")
        / "search_results.json"
    )

    searches = json.loads(
        path.read_text(encoding="utf-8")
    )

    write_search_results(
        "regression",
        [
            search
            for search in searches
            if search["model"] != "decision_tree"
        ],
        config,
    )

    with pytest.raises(
        ValueError,
        match="decision_tree/original",
    ):

        freeze_selection(
            "regression",
            config,
        )

    assert not (
        directory(config, "regression")
        / "selection.json"
    ).exists()


def test_freeze_rejects_candidate_outside_seeded_random_sample(config):
    """An in-grid candidate must also belong to the actual search draw."""

    space = {"max_depth": [20, 30]}
    config["task_settings"]["regression"]["search_spaces"][
        "decision_tree"
    ] = space

    assert list(ParameterSampler(
        space, n_iter=1, random_state=42,
    )) == [{"max_depth": 30}]

    complete_regression(config)

    with pytest.raises(
        ValueError,
        match="Random search candidates differ from the saved seed",
    ):
        freeze_selection("regression", config)

    assert not (
        directory(config, "regression") / "selection.json"
    ).exists()


def test_freeze_never_overwrites(config):

    complete_regression(config)

    freeze_selection(
        "regression",
        config,
    )

    path = (
        directory(config, "regression")
        / "selection.json"
    )

    previous = path.read_bytes()

    with pytest.raises(
        PermissionError,
        match="already frozen",
    ):

        freeze_selection(
            "regression",
            config,
        )

    assert path.read_bytes() == previous


def test_freeze_requires_locked_test(config):

    config["evaluation"]["final_test_locked"] = False

    with pytest.raises(
        PermissionError,
        match="lock",
    ):

        freeze_selection(
            "classification",
            config,
        )


def test_tuned_reduced_candidate_can_win(config):
    """A reduced candidate can win with valid tuning evidence."""

    complete_regression(
        config,
        reduced_tuned=True,
    )

    write_ridge_search_evidence(config)

    selected = freeze_selection(
        "regression",
        config,
    )["selected"]

    assert selected == {
        "model": "ridge",
        "representation": "pca",
        "configuration": "tuned",
        "params": {
            "alpha": 0.1,
        },
    }

def test_reduced_baseline_cannot_win_using_tuned_evidence(config):
    """Tuning evidence makes the tuned candidate eligible, not its baseline."""

    complete_regression(
        config,
        reduced_tuned=True,
    )

    write_ridge_search_evidence(config)

    path = (
        directory(config, "dimensionality_reduction")
        / "results.csv"
    )

    import csv

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        if (
            row["model"] == "ridge"
            and row["configuration"] == "baseline"
            and row["representation"] == "pca"
        ):
            metrics = json.loads(row["metrics"])
            metrics["mae"] = 0.1
            row["metrics"] = json.dumps(metrics)

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=RESULT_COLUMNS,
        )
        writer.writeheader()
        writer.writerows(rows)

    selected = freeze_selection(
        "regression",
        config,
    )["selected"]

    assert selected["model"] == "ridge"
    assert selected["representation"] == "pca"
    assert selected["configuration"] == "tuned"
    assert selected["params"] == {"alpha": 0.1}

def test_classification_freeze_maximizes_f1(config):

    rows = []

    for model in sorted(MODEL_IDS["classification"]):

        for configuration in (
            "baseline",
            "tuned",
        ):

            val = (
                0.8
                if (
                    model,
                    configuration,
                ) == (
                    "random_forest",
                    "tuned",
                )
                else 0.5
            )

            rows += pair(
                "classification",
                model,
                configuration,
                cv=0.6,
                validation=val,
                params=(
                    BEST_PARAMS["classification"][model]
                    if configuration == "tuned"
                    else None
                ),
            )

    write_results(
        "classification",
        rows,
        config,
    )

    write_ordinary_search_evidence(
        config,
        "classification",
        {
            model: 0.6
            for model in MODEL_IDS["classification"]
        },
    )

    reduced = [
        row
        for representation in (
            "original",
            "pca",
            "lda",
        )
        for row in pair(
            "dimensionality_reduction",
            "logistic_regression",
            representation=representation,
            cv=0.9,
            validation=0.9,
        )
    ]

    write_results(
        "dimensionality_reduction",
        reduced,
        config,
    )

    selected = freeze_selection(
        "classification",
        config,
    )

    assert selected["criterion"] == "f1"

    assert selected["selected"]["model"] == "random_forest"

    assert selected["selected"]["configuration"] == "tuned"


# ============================================================
# R1 AND R3: INVALID TUNING EVIDENCE TESTS
# ============================================================


@pytest.mark.parametrize(
    "fault,expected_error",
    [
        (
            "missing_original",
            "Missing tuning evidence",
        ),
        (
            "missing_reduced",
            "Missing tuning evidence",
        ),
        (
            "search_space",
            "search space differs",
        ),
        (
            "incomplete_grid",
            "Incomplete tuning candidate grid",
        ),
        (
            "parameters",
            "parameter mismatch",
        ),
        (
            "score",
            "CV score does not match",
        ),
    ],
)
def test_freeze_rejects_invalid_reduced_tuning_evidence(
    config,
    fault,
    expected_error,
):

    complete_regression(
        config,
        reduced_tuned=True,
    )

    write_ridge_search_evidence(
        config,
        fault=fault,
    )

    with pytest.raises(
        ValueError,
        match=expected_error,
    ):

        freeze_selection(
            "regression",
            config,
        )

    selection_path = (
        directory(config, "regression")
        / "selection.json"
    )

    # Invalid evidence must never freeze model selection.

    assert not selection_path.exists()


# ============================================================
# VISUALIZATION TESTS
# ============================================================


def test_plot_writes_png(
    config,
    tmp_path,
):

    write_results(
        "regression",
        pair(
            "regression",
            "ridge",
        ),
        config,
    )

    write_results(
        "classification",
        pair(
            "classification",
            "logistic_regression",
            cv=0.5,
            validation=0.6,
        ),
        config,
    )

    destination = tmp_path / "comparison.png"

    assert plot_model_comparison(
        compare_results(config),
        destination,
    ) == destination

    assert destination.read_bytes().startswith(
        b"\x89PNG\r\n\x1a\n"
    )


def test_empty_plot_rejected(
    config,
    tmp_path,
):

    with pytest.raises(
        ValueError,
        match="No plottable",
    ):

        plot_model_comparison(
            compare_results(config),
            tmp_path / "comparison.png",
        )
