"""Regression coverage for valid clustering searches without a winner."""

from copy import deepcopy
import json

import pytest

from src.tuning.experiment_logger import write_search_results


@pytest.fixture
def logger_config(tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "split_manifest.json").write_text(
        json.dumps({"split_hash": "a" * 64}), encoding="utf-8"
    )
    return {"paths": {"outputs": str(tmp_path)},
            "split": {"directory": str(splits)},
            "evaluation": {"cv_folds": 5}}


@pytest.fixture
def rejected_search():
    return {
        "task": "clustering", "model": "agglomerative",
        "representation": "original", "method": "systematic",
        "search_space": {"n_clusters": [2, 3]},
        "optimization_metric": "silhouette", "best_params": {},
        "best_cv_score": None, "fit_seconds": 0.3, "split_hash": "b" * 64,
        "candidates": [
            {"params": {"n_clusters": 2}, "mean_score": None,
             "std_score": None, "fold_scores": [], "fit_seconds": 0.2,
             "status": "failed", "reason": "Cluster below minimum size.",
             "sample_id": "common_sample", "metrics": {
                 "silhouette": 0.8, "davies_bouldin": 0.2,
                 "n_clusters": 2, "cluster_sizes": {"0": 4997, "1": 3}}},
            {"params": {"n_clusters": 3}, "mean_score": None,
             "std_score": None, "fold_scores": [], "fit_seconds": 0.1,
             "status": "failed", "reason": "Fit failed.",
             "sample_id": "common_sample", "metrics": {
                 "silhouette": None, "davies_bouldin": None,
                 "n_clusters": None, "cluster_sizes": {}}},
        ],
    }


def test_no_winner_preserves_diagnostics_and_other_searches(logger_config, rejected_search, tmp_path):
    accepted = deepcopy(rejected_search)
    accepted.update(model="kmeans", best_params={"n_clusters": 2}, best_cv_score=0.4)
    accepted["candidates"][0].update(status="ok", reason=None, mean_score=0.4,
        metrics={"silhouette": 0.4, "davies_bouldin": 1.2,
                 "n_clusters": 2, "cluster_sizes": {"0": 2500, "1": 2500}})
    records = [accepted, rejected_search]
    write_search_results("clustering", records, logger_config)
    path = tmp_path / "clustering" / "search_results.json"
    first = path.read_bytes()
    assert json.loads(first) == [rejected_search, accepted]
    write_search_results("clustering", list(reversed(records)), logger_config)
    assert path.read_bytes() == first


@pytest.mark.parametrize("case, message", [
    ("params", "empty best_params"), ("score", "null best_cv_score"),
    ("zero_score", "null best_cv_score"), ("empty", "cannot be empty"),
    ("reason", "require a reason"), ("candidate_score", "scores must be null"),
    ("folds", "must not use supervised CV"), ("hash", "checksum"),
    ("metrics", "Invalid metric keys"), ("successful_without_winner", "finite numbers"),
])
def test_no_winner_does_not_bypass_validation(logger_config, rejected_search, case, message):
    record = rejected_search
    candidate = record["candidates"][0]
    if case == "params":
        record["best_params"] = {"n_clusters": 2}
    elif case in {"score", "zero_score"}:
        record["best_cv_score"] = 0.8 if case == "score" else 0.0
    elif case == "empty":
        record["candidates"] = []
    elif case == "reason":
        candidate["reason"] = " "
    elif case == "candidate_score":
        candidate["mean_score"] = 0.8
    elif case == "folds":
        candidate["fold_scores"] = [0.8]
    elif case == "hash":
        record["split_hash"] = "bad"
    elif case == "metrics":
        del candidate["metrics"]["silhouette"]
    else:
        candidate.update(status="ok", reason=None, mean_score=0.8)
    with pytest.raises(ValueError, match=message):
        write_search_results("clustering", [record], logger_config)


@pytest.mark.parametrize("task, model, metric", [
    ("regression", "ridge", "mae"),
    ("classification", "logistic_regression", "f1"),
    ("dimensionality_reduction", "ridge", "mae"),
])
def test_supervised_no_winner_still_rejected(logger_config, rejected_search, task, model, metric):
    record = rejected_search
    record.update(task=task, model=model, method="grid", optimization_metric=metric,
                  search_space={"alpha": [1.0]}, split_hash="a" * 64)
    candidate = record["candidates"][0]
    candidate["params"] = {"alpha": 1.0}
    del candidate["metrics"]
    del candidate["sample_id"]
    record["candidates"] = [candidate]
    with pytest.raises(ValueError, match="at least one successful candidate"):
        write_search_results(task, [record], logger_config)
