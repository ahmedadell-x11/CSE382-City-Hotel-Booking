"""Build, save, and evaluate the frozen classification winner."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone

from src.classification.models import MODEL_CLASSES, get_model
from src.data.splits import get_task_data
from src.evaluation.comparison import (
    MODEL_IDS,
    REDUCTION_REPRESENTATIONS,
    _read_task_results,
    _validate_development_pairs,
    _verify_reduced_eligibility,
)
from src.preprocessing.feature_schema import get_feature_columns
from src.preprocessing.pipelines import build_model_pipeline
from src.utils.config import PROJECT_ROOT


def _selected_pipeline(selection: dict, config: dict):
    """Construct an unfitted original-feature classifier from selection."""

    if not isinstance(selection, dict) or selection.get("task") != "classification":
        raise ValueError("Expected a classification selection.")
    if selection.get("criterion") != "f1":
        raise ValueError("Classification selection criterion must be F1.")
    if not isinstance(selection.get("test_evaluated"), bool):
        raise ValueError("test_evaluated must be a boolean.")

    selected = selection.get("selected")
    if not isinstance(selected, dict):
        raise ValueError("Missing selected classifier.")

    model_name = selected.get("model")
    configuration = selected.get("configuration")
    representation = selected.get("representation")
    params = selected.get("params")

    if model_name not in MODEL_CLASSES:
        raise ValueError("Unsupported selected classification model.")
    if configuration not in {"baseline", "tuned"}:
        raise ValueError("Invalid selected configuration.")
    if representation != "original":
        raise ValueError("Only original-feature classifiers can be exported.")
    if not isinstance(params, dict):
        raise ValueError("Selected parameters must be a dictionary.")
    if any(
        not isinstance(name, str) or name.startswith("model__")
        for name in params
    ):
        raise ValueError("Invalid selected parameter name.")

    estimator = get_model(model_name, config)
    supported = estimator.get_params(deep=False)
    unsupported = set(params) - set(supported)
    if unsupported:
        raise ValueError(
            f"Unsupported selected estimator parameters: {sorted(unsupported)}"
        )
    estimator.set_params(**params)

    pipeline = build_model_pipeline(
        task="classification",
        estimator=estimator,
        config=config,
        scale_numeric=(model_name == "logistic_regression"),
    )
    reconstructed = clone(pipeline)
    if (
        reconstructed.named_steps["model"].get_params(deep=False)
        != estimator.get_params(deep=False)
    ):
        raise ValueError("Selected parameters changed during cloning.")

    return reconstructed


def verify_frozen_selection(config: dict) -> dict:
    """Check the saved choice against validated development evidence."""

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError("Final-test lock must remain enabled.")

    selection_path = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "classification"
        / "selection.json"
    ).resolve()
    if not selection_path.is_file():
        raise FileNotFoundError("Classification selection is not frozen.")

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    ordinary = _read_task_results("classification", config)
    reference = "logistic_regression"
    reduction = [
        row
        for row in _read_task_results("dimensionality_reduction", config)
        if row["model"] == reference
    ]
    pairs = _validate_development_pairs(ordinary + reduction)

    required = {
        ("classification", model, choice, "original")
        for model in MODEL_IDS["classification"]
        for choice in ("baseline", "tuned")
    }
    required.update(
        ("dimensionality_reduction", reference, "baseline", representation)
        for representation in REDUCTION_REPRESENTATIONS["classification"]
    )
    missing = required - set(pairs)
    if missing:
        raise ValueError(
            f"Missing required development configurations: {sorted(missing)}"
        )

    verified_representations = _verify_reduced_eligibility(
        "classification",
        reference,
        pairs,
        config,
    )

    eligible = []
    for (owner, _model, choice, representation), pair in pairs.items():
        if owner == "dimensionality_reduction" and (
            representation == "original"
            or choice != "tuned"
            or representation not in verified_representations
        ):
            continue
        eligible.append(pair)

    expected = min(
        eligible,
        key=lambda pair: (
            -pair["validation"]["metrics"]["f1"],
            -pair["cv"]["metrics"]["f1"],
            pair["validation"]["configuration"] != "baseline",
            pair["validation"]["model"],
            pair["validation"]["representation"],
            pair["validation"]["configuration"],
        ),
    )["validation"]

    test_evaluated = selection.get("test_evaluated")
    if not isinstance(test_evaluated, bool):
        raise ValueError("test_evaluated must be a boolean.")

    expected_selection = {
        "task": "classification",
        "criterion": "f1",
        "selected": {
            "model": expected["model"],
            "configuration": expected["configuration"],
            "representation": expected["representation"],
            "params": expected["parameters"],
        },
        "test_evaluated": test_evaluated,
    }
    if selection != expected_selection:
        raise ValueError(
            "Frozen selection differs from the validated development winner."
        )

    _selected_pipeline(selection, config)
    return selection


def fit_and_save_selected_classifier(
    config: dict,
    *,
    authorized: bool = False,
) -> Path:
    """Fit the frozen classifier on train+validation and save it exclusively.

    This function does not read the test split or update selection/results.
    """

    if authorized is not True:
        raise PermissionError("Explicit final-fitting authorization is required.")
    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError("Final-test lock must remain enabled.")

    selection = verify_frozen_selection(config)
    output_root = (
        PROJECT_ROOT / config["paths"]["artifacts"] / "classification"
    )
    artifact_path = (output_root / "best_pipeline.joblib").resolve()
    metadata_path = (output_root / "metadata.json").resolve()

    if artifact_path.exists() or metadata_path.exists():
        raise FileExistsError(
            "Classification artifact or metadata already exists."
        )

    pipeline = _selected_pipeline(selection, config)
    X, y = get_task_data("classification", "train_validation", config)
    pipeline.fit(X, y)

    classes = [
        int(value)
        for value in pipeline.named_steps["model"].classes_
    ]
    if classes != [0, 1]:
        raise ValueError("Expected fitted classifier classes [0, 1].")

    probe = pipeline.predict_proba(X.iloc[:10])
    if probe.shape != (min(10, len(X)), 2) or not np.isfinite(probe).all():
        raise ValueError("Fitted classifier returned invalid probabilities.")

    metadata = {
        "schema_version": 1,
        "task": "classification",
        "target": "IsCanceled",
        "selected": selection["selected"],
        "decision_threshold": config["task_settings"]["classification"][
            "decision_threshold"
        ],
        "classes": classes,
        "feature_columns": get_feature_columns("classification", config),
        "training_rows": int(len(X)),
        "sklearn_version": sklearn.__version__,
        "test_evaluated": selection["test_evaluated"],
    }

    output_root.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    published: list[Path] = []

    try:
        writers = (
            (artifact_path, lambda stream: joblib.dump(pipeline, stream)),
            (
                metadata_path,
                lambda stream: stream.write(
                    (
                        json.dumps(
                            metadata,
                            indent=2,
                            sort_keys=True,
                            allow_nan=False,
                        )
                        + "\n"
                    ).encode("utf-8")
                ),
            ),
        )

        for destination, writer in writers:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{destination.stem}_",
                suffix=".tmp",
                dir=output_root,
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                temporary_paths.append(temporary)
                writer(stream)

        for temporary, destination in zip(
            temporary_paths,
            (artifact_path, metadata_path),
        ):
            os.link(temporary, destination)
            published.append(destination)

    except Exception:
        for destination in published:
            destination.unlink(missing_ok=True)
        raise

    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)

    return artifact_path


def evaluate_frozen_classifier_on_test(
    config: dict,
    *,
    authorized: bool = False,
) -> dict:
    """Evaluate the frozen classifier on the final test set once."""

    if authorized is not True:
        raise PermissionError(
            "Explicit final-test evaluation authorization is required."
        )
    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError("Final-test lock must remain enabled.")

    # Verify selection and artifacts before requesting test data.
    selection = verify_frozen_selection(config)
    if selection["test_evaluated"] is not False:
        raise PermissionError("The final test has already been evaluated.")

    output_dir = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "classification"
    )
    selection_path = output_dir / "selection.json"
    result_path = output_dir / "final_test_evaluation.json"
    attempt_path = output_dir / ".final_test_evaluation_started"

    if result_path.exists() or attempt_path.exists():
        raise FileExistsError(
            "A final-test evaluation has already been attempted."
        )

    artifact_dir = (
        PROJECT_ROOT
        / config["paths"]["artifacts"]
        / "classification"
    )
    artifact_path = artifact_dir / "best_pipeline.joblib"
    metadata_path = artifact_dir / "metadata.json"

    if not artifact_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            "The final classification model and metadata must exist first."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("selected") != selection["selected"]:
        raise ValueError(
            "Saved classifier does not match the frozen selection."
        )

    pipeline = joblib.load(artifact_path)
    model_name = selection["selected"]["model"]

    from src.classification.evaluate import (
        _predict_binary,
        _validate_pipeline_identity,
    )
    from src.evaluation.metrics import classification_metrics

    _validate_pipeline_identity(
        pipeline,
        model_name,
        selection["selected"]["representation"],
    )

    # This marker prevents a second attempt after test data is requested.
    with attempt_path.open("x", encoding="utf-8") as attempt:
        attempt.write("Final-test evaluation started.\n")

    # Unlock only this in-memory config copy for this evaluation call.
    test_config = {
        **config,
        "evaluation": {
            **config["evaluation"],
            "final_test_locked": False,
        },
    }
    X_test, y_test = get_task_data(
        "classification",
        "test",
        test_config,
    )

    threshold = config["task_settings"]["classification"][
        "decision_threshold"
    ]
    predictions, probabilities = _predict_binary(
        pipeline,
        X_test,
        threshold,
    )
    metrics = classification_metrics(
        y_test,
        predictions,
        probabilities,
    )

    result = {
        "task": "classification",
        "selected": selection["selected"],
        "evaluation_split": "test",
        "sample_count": int(len(y_test)),
        "decision_threshold": float(threshold),
        "metrics": metrics,
        "test_evaluated": True,
    }

    # Save without replacing an existing final-test result.
    with result_path.open("x", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2, allow_nan=False)
        result_file.write("\n")

    # Mark selection as evaluated with an atomic replacement.
    selection["test_evaluated"] = True
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".selection_",
        suffix=".tmp",
        dir=output_dir,
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        json.dump(selection, temporary_file, indent=2, allow_nan=False)
        temporary_file.write("\n")

    os.replace(temporary_path, selection_path)
    return result
