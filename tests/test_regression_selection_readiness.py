"""Safety tests for the read-only regression readiness checker."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
from sklearn.pipeline import Pipeline

import scripts.check_regression_selection_readiness as readiness


EVIDENCE_FILES = (
    Path("outputs/regression/results.csv"),
    Path("outputs/regression/search_results.json"),
    Path("outputs/dimensionality_reduction/results.csv"),
    Path("outputs/dimensionality_reduction/search_results.json"),
)


def evidence_hashes():
    return {
        str(path): sha256(path.read_bytes()).hexdigest()
        for path in EVIDENCE_FILES
    }



def _simulate_unfrozen_selection(monkeypatch):
    """Simulate the pre-freeze state without modifying real files."""
    original_exists = Path.exists

    selection_path = (
        readiness.PROJECT_ROOT
        / "outputs"
        / "regression"
        / "selection.json"
    ).resolve()

    def simulated_exists(candidate):
        if candidate.resolve() == selection_path:
            return False
        return original_exists(candidate)

    monkeypatch.setattr(Path, "exists", simulated_exists)


def test_real_regression_readiness_is_non_mutating(monkeypatch):
    _simulate_unfrozen_selection(monkeypatch)
    before = evidence_hashes()

    selection = Path("outputs/regression/selection.json")
    assert not selection.exists()

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Readiness must never fit a model.")

    monkeypatch.setattr(Pipeline, "fit", forbidden_fit)

    result = readiness.check_readiness()

    assert result["task"] == "regression"
    assert result["ready"] is True
    assert result["final_test_locked"] is True
    assert result["selection_frozen"] is False
    assert result["verified_reductions"] == ["pca"]
    assert result["eligible_count"] == 7
    assert len(result["eligible"]) == 7

    assert evidence_hashes() == before
    assert not selection.exists()


def test_readiness_rejects_unlocked_final_test(monkeypatch):
    original_loader = readiness.load_config_for_tasks

    def unlocked_loader(tasks):
        config = deepcopy(original_loader(tasks))
        config["evaluation"]["final_test_locked"] = False
        return config

    monkeypatch.setattr(
        readiness,
        "load_config_for_tasks",
        unlocked_loader,
    )

    with pytest.raises(PermissionError, match="lock"):
        readiness.check_readiness()


def test_readiness_rejects_existing_selection(
    monkeypatch,
    tmp_path,
):
    config = readiness.load_config_for_tasks(
        ["regression", "dimensionality_reduction"]
    )

    assert config["paths"]["outputs"] == "outputs"

    marker = (
        tmp_path / "outputs" / "regression" / "selection.json"
    )
    marker.parent.mkdir(parents=True)
    marker.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(readiness, "PROJECT_ROOT", tmp_path)

    with pytest.raises(PermissionError, match="already frozen"):
        readiness.check_readiness()

    assert marker.read_text(encoding="utf-8") == "{}"


def test_readiness_rejects_missing_required_configuration(monkeypatch):
    _simulate_unfrozen_selection(monkeypatch)
    original = readiness._validate_development_pairs

    def incomplete_pairs(rows):
        pairs = original(rows)
        pairs = dict(pairs)

        key = (
            "regression",
            "random_forest",
            "tuned",
            "original",
        )

        assert key in pairs
        del pairs[key]

        return pairs

    monkeypatch.setattr(
        readiness,
        "_validate_development_pairs",
        incomplete_pairs,
    )

    with pytest.raises(ValueError, match="Missing required"):
        readiness.check_readiness()


def test_readiness_rejects_invalid_saved_parameters(monkeypatch):
    _simulate_unfrozen_selection(monkeypatch)
    original = readiness._validate_development_pairs

    def corrupted_pairs(rows):
        pairs = deepcopy(original(rows))

        for configuration in ("baseline", "tuned"):
            key = (
                "regression",
                "ridge",
                configuration,
                "original",
            )

            assert key in pairs

            for split in ("validation", "cv"):
                parameters = dict(
                    pairs[key][split]["parameters"]
                )
                parameters["not_a_real_ridge_parameter"] = 123
                pairs[key][split]["parameters"] = parameters

        return pairs

    monkeypatch.setattr(
        readiness,
        "_validate_development_pairs",
        corrupted_pairs,
    )

    with pytest.raises(ValueError, match="Invalid parameter"):
        readiness.check_readiness()
