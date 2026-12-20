"""Reconstruct regression pipelines from frozen selection metadata.

This module does not train, evaluate, serialize, or freeze models.
"""

from __future__ import annotations

from sklearn.base import clone

from src.features.experiments import build_experiment_pipeline
from src.preprocessing.pipelines import build_model_pipeline
from src.regression.models import get_model


import json
from pathlib import Path

from src.evaluation.comparison import (
    _read_task_results,
    _validate_development_pairs,
    _verify_reduced_eligibility,
)
from src.utils.config import PROJECT_ROOT

SUPPORTED_MODELS = frozenset({
    "ridge",
    "decision_tree",
    "random_forest",
})


def build_selected_pipeline(selection: dict, config: dict):
    """Return an unfitted pipeline matching a regression selection."""

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError("Final-test lock must remain enabled.")

    if not isinstance(selection, dict):
        raise ValueError("Selection must be a dictionary.")

    if selection.get("task") != "regression":
        raise ValueError("Expected a regression selection.")

    if selection.get("criterion") != "mae":
        raise ValueError("Regression selection criterion must be MAE.")

    if selection.get("test_evaluated") is not False:
        raise ValueError("Selection must precede final-test evaluation.")

    selected = selection.get("selected")

    if not isinstance(selected, dict):
        raise ValueError("Missing selected configuration.")

    model_name = selected.get("model")
    configuration = selected.get("configuration")
    representation = selected.get("representation")
    params = selected.get("params")

    if model_name not in SUPPORTED_MODELS:
        raise ValueError("Unsupported selected regression model.")

    if configuration not in {"baseline", "tuned"}:
        raise ValueError("Invalid selected configuration.")

    if representation not in {"original", "pca"}:
        raise ValueError("Invalid selected representation.")

    if representation == "pca" and model_name != "ridge":
        raise ValueError(
            "Only the verified Ridge PCA comparison is eligible."
        )

    if representation == "pca" and configuration != "tuned":
        raise ValueError("Only tuned Ridge PCA is eligible.")

    if not isinstance(params, dict):
        raise ValueError("Selected parameters must be a dictionary.")

    if any(
        not isinstance(name, str)
        or name.startswith("model__")
        for name in params
    ):
        raise ValueError("Invalid selected parameter name.")

    estimator = get_model(model_name, config)

    supported = estimator.get_params(deep=False)

    unsupported = set(params) - set(supported)

    if unsupported:
        raise ValueError(
            "Unsupported selected estimator parameters: "
            f"{sorted(unsupported)}"
        )

    estimator.set_params(**params)

    if representation == "original":
        pipeline = build_model_pipeline(
            task="regression",
            estimator=estimator,
            config=config,
            scale_numeric=(model_name == "ridge"),
            dense_output=False,
        )
    else:
        pipeline = build_experiment_pipeline(
            "regression",
            "pca",
            estimator,
            config,
        )

    reconstructed = clone(pipeline)

    if (
        reconstructed.named_steps["model"].get_params(deep=False)
        != estimator.get_params(deep=False)
    ):
        raise ValueError("Selected parameters changed during cloning.")

    return reconstructed


def verify_frozen_selection(config: dict) -> dict:
    """Verify the canonical frozen regression winner without fitting.

    Does not create, overwrite, or evaluate a selection.
    """

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError("Final-test lock must remain enabled.")

    destination = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "regression"
        / "selection.json"
    ).resolve()

    if not destination.is_file():
        raise FileNotFoundError(
            "Regression selection is not frozen."
        )

    selection = json.loads(
        destination.read_text(encoding="utf-8")
    )

    ordinary = _read_task_results("regression", config)

    reduction = [
        row
        for row in _read_task_results(
            "dimensionality_reduction",
            config,
        )
        if row["model"] == "ridge"
    ]

    pairs = _validate_development_pairs(ordinary + reduction)

    required = {
        ("regression", model, configuration, "original")
        for model in SUPPORTED_MODELS
        for configuration in ("baseline", "tuned")
    }

    required.update(
        (
            "dimensionality_reduction",
            "ridge",
            "baseline",
            representation,
        )
        for representation in ("original", "pca")
    )

    missing = required - set(pairs)

    if missing:
        raise ValueError(
            f"Missing required development configurations: "
            f"{sorted(missing)}"
        )

    verified = _verify_reduced_eligibility(
        "regression",
        "ridge",
        pairs,
        config,
    )

    eligible = []

    for key, pair in pairs.items():
        owner, model, configuration, representation = key

        if owner == "dimensionality_reduction":
            if (
                representation == "original"
                or configuration != "tuned"
                or representation not in verified
            ):
                continue

        eligible.append(pair)

    def rank(pair):
        row = pair["validation"]
        return (
            row["metrics"]["mae"],
            pair["cv"]["metrics"]["mae"],
            row["configuration"] != "baseline",
            row["model"],
            row["representation"],
            row["configuration"],
        )

    expected_winner = min(
        eligible,
        key=rank,
    )["validation"]

    expected_selection = {
        "task": "regression",
        "criterion": "mae",
        "selected": {
            "model": expected_winner["model"],
            "configuration": expected_winner["configuration"],
            "representation": expected_winner["representation"],
            "params": expected_winner["parameters"],
        },
        "test_evaluated": False,
    }

    if selection != expected_selection:
        raise ValueError(
            "Frozen selection differs from the validated "
            "development winner."
        )

    # Validate reconstructibility, without training.
    build_selected_pipeline(selection, config)

    return selection

def regression_artifact_sha256(path):
    import hashlib

    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def fit_and_save_selected_regression(
    config: dict,
    *,
    authorized: bool = False,
):
    """Fit and persist the verified regression winner.

    This operation never reads the final-test partition.
    It must only run after selection has been formally frozen.

    Returns the local artifact path. Existing artifacts are never
    overwritten.
    """

    if authorized is not True:
        raise PermissionError(
            "Explicit final-fitting authorization is required."
        )

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError(
            "Final-test lock must remain enabled."
        )

    # Both the canonical winner and its frozen evidence must pass
    # verification before any training data can be accessed.
    selection = verify_frozen_selection(config)
    verify_regression_evidence_manifest(config)

    if selection["test_evaluated"] is not False:
        raise PermissionError(
            "Final fitting must precede final-test evaluation."
        )

    artifact_path = (
        PROJECT_ROOT
        / config["paths"]["artifacts"]
        / "regression"
        / "final_pipeline.joblib"
    ).resolve()

    if artifact_path.exists():
        raise FileExistsError(
            f"Final regression artifact already exists: "
            f"{artifact_path}"
        )

    # Build the selected pipeline without fitting or changing
    # any of the development experiment records.
    pipeline = build_selected_pipeline(selection, config)

    # Deliberately bypass the ordinary train_model() function:
    # its train_validation restriction protects development fits.
    # This separate workflow requires a verified frozen selection.
    from src.data.splits import get_task_data

    X, y = get_task_data(
        "regression",
        "train_validation",
        config,
    )

    # The held-out test partition is never requested.
    pipeline.fit(X, y)

    # Verify predictions before serialization.
    predictions_before = pipeline.predict(X.iloc[:10])

    import joblib
    import numpy as np

    import os
    import tempfile

    artifact_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Write to a unique temporary file first. A failed serialization
    # must never leave a partially written final artifact.
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=".final_pipeline_",
            suffix=".joblib.tmp",
            dir=artifact_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            joblib.dump(pipeline, temporary_file)

        loaded = joblib.load(temporary_path)

        predictions_after = loaded.predict(X.iloc[:10])

        np.testing.assert_allclose(
            predictions_before,
            predictions_after,
            rtol=1e-10,
            atol=1e-10,
        )

        # A hard-link creation is exclusive: unlike os.replace(),
        # this operation cannot overwrite an existing final artifact.
        checksum_path = artifact_path.with_suffix(".sha256")

        with tempfile.TemporaryDirectory(dir=artifact_path.parent) as staging:
            staged_checksum = Path(staging) / "checksum.sha256"
            staged_checksum.write_text(
                regression_artifact_sha256(temporary_path),
                encoding="utf-8",
            )

            os.link(temporary_path, artifact_path)

            try:
                os.link(staged_checksum, checksum_path)
            except OSError:
                artifact_path.unlink()
                raise
                
    finally:
        # Only remove the temporary file owned by this invocation.
        # Never remove or overwrite the final destination.
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return artifact_path


# ------------------------------------------------------------
# Frozen development-evidence integrity
# ------------------------------------------------------------

REGRESSION_EVIDENCE_FILES = (
    "outputs/regression/results.csv",
    "outputs/regression/search_results.json",
    "outputs/dimensionality_reduction/results.csv",
    "outputs/dimensionality_reduction/search_results.json",
)


def _regression_evidence_fingerprints() -> dict:
    """Hash the four files used by regression model selection."""
    import hashlib

    fingerprints = {}

    for relative_path in REGRESSION_EVIDENCE_FILES:
        source = PROJECT_ROOT / relative_path

        if not source.is_file():
            raise FileNotFoundError(
                f"Missing regression selection evidence: {source}"
            )

        fingerprints[relative_path] = hashlib.sha256(
            source.read_bytes()
        ).hexdigest()

    return fingerprints


def _matches_frozen_text_digest(path: Path, expected: str) -> bool:
    """Accept the original SHA-256 under LF/CRLF-only conversion.

    The original manifest remains authoritative. No JSON/CSV parsing,
    whitespace trimming, key sorting or content rewriting occurs.
    """
    import hashlib

    if not isinstance(expected, str):
        return False

    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")

    return any(
        hashlib.sha256(candidate).hexdigest() == expected
        for candidate in (raw, lf, crlf)
    )


def _regression_manifest_path(config: dict) -> Path:
    """Return the configured regression evidence-manifest path."""
    return (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "regression"
        / "evidence_manifest.json"
    )


def freeze_regression_with_manifest(config: dict) -> dict:
    """Freeze regression selection and record evidence fingerprints.

    This is the authorized regression freezing entry point.
    An incomplete freeze fails closed: final fitting requires
    the evidence manifest as well as selection.json.
    """
    import hashlib

    from src.evaluation.comparison import freeze_selection

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError(
            "Final-test lock must remain enabled."
        )

    manifest_path = _regression_manifest_path(config)

    selection_path = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "regression"
        / "selection.json"
    )

    if manifest_path.exists() or selection_path.exists():
        raise PermissionError(
            "Regression selection or manifest already exists."
        )

    fingerprints_before = _regression_evidence_fingerprints()

    # The existing shared selector remains the source of truth.
    selection = freeze_selection("regression", config)

    fingerprints_after = _regression_evidence_fingerprints()

    if fingerprints_after != fingerprints_before:
        raise ValueError(
            "Development evidence changed while freezing selection."
        )

    if not selection_path.is_file():
        raise FileNotFoundError(
            "Shared selector did not create selection.json."
        )

    saved_selection = json.loads(
        selection_path.read_text(encoding="utf-8")
    )

    if saved_selection != selection:
        raise ValueError(
            "Saved selection differs from the frozen winner."
        )

    manifest = {
        "schema_version": 1,
        "task": "regression",
        "selection_sha256": hashlib.sha256(
            selection_path.read_bytes()
        ).hexdigest(),
        "evidence_sha256": fingerprints_before,
    }

    # Never overwrite an existing manifest.
    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        file.write("\n")

    return selection


def verify_regression_evidence_manifest(config: dict) -> dict:
    """Verify the recorded evidence and frozen selection hashes."""
    import hashlib

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError(
            "Final-test lock must remain enabled."
        )

    manifest_path = _regression_manifest_path(config)

    selection_path = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / "regression"
        / "selection.json"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Regression evidence manifest is missing."
        )

    if not selection_path.is_file():
        raise FileNotFoundError(
            "Frozen regression selection is missing."
        )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or manifest.get("task") != "regression"
    ):
        raise ValueError("Invalid regression evidence manifest.")

    expected_keys = set(REGRESSION_EVIDENCE_FILES)

    fingerprints = manifest.get("evidence_sha256")

    if (
        not isinstance(fingerprints, dict)
        or set(fingerprints) != expected_keys
    ):
        raise ValueError(
            "Incomplete regression evidence manifest."
        )

    for relative_path in REGRESSION_EVIDENCE_FILES:
        source = PROJECT_ROOT / relative_path

        if not source.is_file():
            raise FileNotFoundError(
                f"Missing regression selection evidence: {source}"
            )

        if not _matches_frozen_text_digest(
            source, fingerprints[relative_path]
        ):
            raise ValueError(
                "Regression development evidence checksum mismatch."
            )

    if not _matches_frozen_text_digest(
        selection_path, manifest.get("selection_sha256")
    ):
        raise ValueError(
            "Frozen regression selection checksum mismatch."
        )

    return manifest
