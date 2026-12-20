"""Automated tests for the hotel booking classification module."""

from copy import deepcopy

import numpy as np
import pytest
import hashlib

from src.classification.models import get_model
from src.classification.train import train_model
from src.classification.evaluate import evaluate_cv, evaluate_model
from src.preprocessing.feature_schema import get_feature_columns
from src.utils.config import load_config_for_tasks


@pytest.fixture(scope="module")
def config():
    """Load the approved classification configuration."""
    return load_config_for_tasks(["classification"])


@pytest.fixture(scope="module")
def trained_pipeline(config):
    """Train the baseline once for all tests in this module."""
    return train_model("logistic_regression", config)


def test_logistic_regression_constructor(config):
    model = get_model("logistic_regression", config)

    assert model.__class__.__name__ == "LogisticRegression"
    assert model.C == 1.0
    assert model.max_iter == 1000
    assert model.random_state == 42


def test_decision_tree_constructor(config):
    model = get_model("decision_tree", config)

    assert model.__class__.__name__ == "DecisionTreeClassifier"
    assert model.random_state == 42


def test_random_forest_constructor(config):
    model = get_model("random_forest", config)

    assert model.__class__.__name__ == "RandomForestClassifier"
    assert model.n_estimators == 100
    assert model.random_state == 42


def test_invalid_model_rejected(config):
    with pytest.raises(ValueError):
        get_model("unsupported_model", config)


def test_feature_count_and_target_exclusion(config):
    features = get_feature_columns("classification", config)

    assert len(features) == 18
    assert "IsCanceled" not in features
    assert "ADR" not in features
    assert "ReservationStatus" not in features
    assert "ReservationStatusDate" not in features
    assert "row_id" not in features


def test_training_returns_fitted_pipeline(trained_pipeline):
    assert "preprocess" in trained_pipeline.named_steps
    assert "model" in trained_pipeline.named_steps

    model = trained_pipeline.named_steps["model"]

    assert hasattr(model, "classes_")
    assert list(model.classes_) == [0, 1]


def test_training_time_is_recorded(trained_pipeline):
    assert hasattr(trained_pipeline, "training_time_seconds_")
    assert np.isfinite(trained_pipeline.training_time_seconds_)
    assert trained_pipeline.training_time_seconds_ >= 0


def test_invalid_training_split_rejected(config):
    with pytest.raises(ValueError):
        train_model("logistic_regression", config, split="test")


def test_premature_final_refit_rejected(config):
    with pytest.raises(PermissionError):
        train_model(
            "logistic_regression",
            config,
            split="train_validation",
        )


def test_invalid_parameter_prefix_rejected(config):
    with pytest.raises(ValueError):
        train_model(
            "logistic_regression",
            config,
            params={"model__C": 0.1},
        )


def test_model_parameter_override(config):
    model = get_model("logistic_regression", config)
    model.set_params(C=0.1)

    assert model.C == 0.1


def test_validation_metrics(trained_pipeline, config):
    result = evaluate_model(
        trained_pipeline,
        "logistic_regression",
        config,
        configuration="baseline",
        split="validation",
    )

    metrics = result["metrics"]

    required = {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
    }

    assert set(metrics) == required

    for name in required - {"confusion_matrix"}:
        assert 0 <= metrics[name] <= 1

    confusion = np.asarray(metrics["confusion_matrix"])
    assert confusion.shape == (2, 2)
    assert confusion.sum() == 8014


def test_validation_experiment_identifier(trained_pipeline, config):
    result = evaluate_model(
        trained_pipeline,
        "logistic_regression",
        config,
        configuration="baseline",
        split="validation",
    )

    assert result["experiment_id"] == (
        "classification:logistic_regression:"
        "baseline:original:validation:supervised"
    )


def test_final_test_remains_locked(trained_pipeline, config):
    with pytest.raises(ValueError):
        evaluate_model(
            trained_pipeline,
            "logistic_regression",
            config,
            configuration="baseline",
            split="test",
        )


def test_cv_uses_five_folds(config):
    from src.preprocessing.pipelines import build_model_pipeline

    pipeline = build_model_pipeline(
        "classification",
        get_model("logistic_regression", config),
        config,
        scale_numeric=True,
    )

    result = evaluate_cv(pipeline, config)

    assert len(result["fold_metrics"]) == 5
    assert len(result["fold_fit_seconds"]) == 5

    confusion = np.asarray(result["metrics"]["confusion_matrix"])

    assert confusion.shape == (2, 2)
    assert confusion.sum() == 37399


def test_negative_threshold_rejected(trained_pipeline, config):
    invalid_config = deepcopy(config)

    invalid_config["task_settings"]["classification"][
        "decision_threshold"
    ] = -0.1

    with pytest.raises(ValueError, match="Decision threshold"):
        evaluate_model(
            trained_pipeline,
            "logistic_regression",
            invalid_config,
            configuration="baseline",
            split="validation",
        )
# ============================================================
# R2: EXPERIMENT IDENTITY VALIDATION TESTS
# ============================================================


def test_model_identity_mismatch_rejected(trained_pipeline, config):
    """Reject an incorrect model identifier."""

    with pytest.raises(ValueError, match="Model identity mismatch"):
        evaluate_model(
            trained_pipeline,
            "random_forest",
            config,
            configuration="baseline",
            split="validation",
        )


@pytest.mark.parametrize("representation", ["pca", "lda"])
def test_representation_identity_mismatch_rejected(
    trained_pipeline,
    config,
    representation,
):
    """Reject incorrect PCA/LDA representation identifiers."""

    with pytest.raises(ValueError, match="Representation mismatch"):
        evaluate_model(
            trained_pipeline,
            "logistic_regression",
            config,
            configuration="baseline",
            split="validation",
            representation=representation,
        )


def test_original_identifier_rejects_pca_pipeline(
    trained_pipeline,
    config,
):
    """Reject an original identifier for a pipeline containing PCA."""

    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline

    pca_pipeline = Pipeline([
        ("preprocess", trained_pipeline.named_steps["preprocess"]),
        ("reducer", PCA(n_components=2)),
        ("model", trained_pipeline.named_steps["model"]),
    ])

    with pytest.raises(ValueError, match="Representation mismatch"):
        evaluate_model(
            pca_pipeline,
            "logistic_regression",
            config,
            configuration="baseline",
            split="validation",
            representation="original",
        )

def test_tuned_parameters_recorded(config):
    """Ensure tuned parameters are preserved in experiment records."""

    pipeline = train_model(
        "logistic_regression",
        config,
        params={
            "C": 100.0,
            "class_weight": "balanced",
        },
    )

    result = evaluate_model(
        pipeline,
        "logistic_regression",
        config,
        configuration="tuned",
        split="validation",
    )

    parameters = result["parameters"]

    assert parameters["C"] == 100.0
    assert parameters["class_weight"] == "balanced"
    assert parameters["max_iter"] == 1000
    assert parameters["random_state"] == 42
    assert parameters["solver"] == "lbfgs"

    assert result["configuration"] == "tuned"
    assert result["evaluation_split"] == "validation"


def test_tuning_stops_when_selection_is_frozen(tmp_path, monkeypatch):
    """Do not load data or search after classification selection is frozen."""

    from scripts import run_classification_tuning as tuning

    output_dir = tmp_path / "outputs" / "classification"
    output_dir.mkdir(parents=True)
    (output_dir / "selection.json").write_text("{}", encoding="utf-8")

    config = {
        "evaluation": {"final_test_locked": True},
        "paths": {"outputs": "outputs"},
    }
    monkeypatch.setattr(tuning, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tuning, "load_config_for_tasks", lambda tasks: config)

    def unexpected_call(*args, **kwargs):
        pytest.fail("Tuning continued after selection was frozen")

    monkeypatch.setattr(tuning, "get_task_data", unexpected_call)
    monkeypatch.setattr(tuning, "load_splits", unexpected_call)
    monkeypatch.setattr(tuning, "get_model", unexpected_call)
    monkeypatch.setattr(tuning, "run_search", unexpected_call)
    monkeypatch.setattr(tuning, "train_model", unexpected_call)

    with pytest.raises(PermissionError, match="selection is frozen"):
        tuning.run_model_tuning("logistic_regression")

def test_final_test_evaluation_requires_explicit_authorization(monkeypatch):
    import pytest

    from src.classification import finalization
    from src.utils.config import load_config_for_tasks

    config = load_config_for_tasks(["classification"])

    monkeypatch.setattr(
        finalization,
        "get_task_data",
        lambda *args, **kwargs: pytest.fail(
            "Final-test data must not be accessed without authorization."
        ),
    )

    with pytest.raises(
        PermissionError,
        match="Explicit final-test evaluation authorization",
    ):
        finalization.evaluate_frozen_classifier_on_test(config)

def test_predict_cancellation_returns_class_and_probability(
    tmp_path,
    monkeypatch,
):
    import json

    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier

    from src.classification import inference

    class FakePreprocessor:
        feature_names_in_ = np.array(["LeadTime"])

    class FakePipeline:
        def __init__(self):
            model = RandomForestClassifier(
                class_weight="balanced",
                max_depth=20,
                max_features="sqrt",
                n_estimators=100,
                n_jobs=1,
                random_state=42,
            )
            model.classes_ = np.array([0, 1])
            self.named_steps = {
                "preprocess": FakePreprocessor(),
                "model": model,
            }

        def predict_proba(self, X):
            return np.tile([0.4, 0.6], (len(X), 1))

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"fake model")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "task": "classification",
                "artifact_sha256": hashlib.sha256(b"fake model").hexdigest(),
                "target": "IsCanceled",
                "selected": {
                    "model": "random_forest",
                    "configuration": "tuned",
                    "representation": "original",
                    "params": {
                        "class_weight": "balanced",
                        "max_depth": 20,
                        "max_features": "sqrt",
                        "n_estimators": 100,
                        "n_jobs": 1,
                        "random_state": 42,
                    },
                },
                "classes": [0, 1],
                "decision_threshold": 0.5,
                "feature_columns": ["LeadTime"],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        inference.joblib,
        "load",
        lambda _path: FakePipeline(),
    )
    monkeypatch.setattr(
        inference,
        "validate_booking",
        lambda booking, columns: pd.DataFrame(
            [booking],
            columns=columns,
        ),
    )

    result = inference.predict_cancellation(
        {"LeadTime": 10},
        model_path=model_path,
        metadata_path=metadata_path,
    )

    assert result["prediction"] == 1
    assert result["cancellation_probability"] == 0.6


@pytest.mark.parametrize(
    ("selected", "error_message"),
    [
        (
            {
                "model": "decision_tree",
                "configuration": "tuned",
                "representation": "original",
                "params": {"random_state": 42},
            },
            "identity differs from selected metadata",
        ),
        (
            {
                "model": "random_forest",
                "configuration": "tuned",
                "representation": "original",
                "params": {"random_state": 99},
            },
            "parameters differ from selected metadata",
        ),
    ],
)
def test_predict_cancellation_rejects_mismatched_artifact(
    tmp_path,
    monkeypatch,
    selected,
    error_message,
):
    import json

    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier

    from src.classification import inference

    class FakePreprocessor:
        feature_names_in_ = np.array(["LeadTime"])

    class FakePipeline:
        def __init__(self):
            model = RandomForestClassifier(random_state=42)
            model.classes_ = np.array([0, 1])
            self.named_steps = {
                "preprocess": FakePreprocessor(),
                "model": model,
            }

        def predict_proba(self, X):
            return np.tile([0.4, 0.6], (len(X), 1))

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"fake model")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "task": "classification",
                "artifact_sha256": hashlib.sha256(b"fake model").hexdigest(),
                "target": "IsCanceled",
                "selected": selected,
                "classes": [0, 1],
                "decision_threshold": 0.5,
                "feature_columns": ["LeadTime"],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        inference.joblib,
        "load",
        lambda _path: FakePipeline(),
    )
    monkeypatch.setattr(
        inference,
        "validate_booking",
        lambda booking, columns: pd.DataFrame(
            [booking],
            columns=columns,
        ),
    )

    with pytest.raises(
        ValueError,
        match=error_message,
    ):
        inference.predict_cancellation(
            {"LeadTime": 10},
            model_path=model_path,
            metadata_path=metadata_path,
        )


def test_second_final_test_call_is_rejected_without_reading_test_data(
    monkeypatch,
):
    from src.classification import finalization
    from src.utils.config import load_config_for_tasks

    config = load_config_for_tasks(["classification"])

    monkeypatch.setattr(
        finalization,
        "get_task_data",
        lambda *args, **kwargs: pytest.fail(
            "A second call must not request test data."
        ),
    )

    with pytest.raises(
        PermissionError,
        match="already been evaluated",
    ):
        finalization.evaluate_frozen_classifier_on_test(
            config,
            authorized=True,
        )
