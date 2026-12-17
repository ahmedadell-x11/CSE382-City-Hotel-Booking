"""Read-only regression model-selection readiness validation.

This tool checks development evidence and reconstructibility.
It never fits a model, evaluates the final test, or freezes selection.
"""

from __future__ import annotations

import json
import math

from sklearn.base import clone

from src.evaluation.comparison import (
    MODEL_IDS,
    REDUCTION_REPRESENTATIONS,
    _read_task_results,
    _validate_development_pairs,
    _verify_reduced_eligibility,
)
from src.features.experiments import build_experiment_pipeline
from src.regression.models import get_model
from src.preprocessing.pipelines import build_model_pipeline
from src.utils.config import PROJECT_ROOT, load_config_for_tasks


def check_readiness() -> dict:
    """Check whether regression development evidence is selection-ready."""

    config = load_config_for_tasks(
        ["regression", "dimensionality_reduction"]
    )

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError("Final-test lock must remain enabled.")

    output_root = (
        PROJECT_ROOT / config["paths"]["outputs"]
    ).resolve()

    selection_path = output_root / "regression" / "selection.json"

    if selection_path.exists():
        raise PermissionError(
            "Regression selection is already frozen."
        )

    ordinary = _read_task_results("regression", config)

    reduced = [
        row
        for row in _read_task_results(
            "dimensionality_reduction", config
        )
        if row["model"] == "ridge"
    ]

    pairs = _validate_development_pairs(ordinary + reduced)

    required = {
        ("regression", model, configuration, "original")
        for model in MODEL_IDS["regression"]
        for configuration in ("baseline", "tuned")
    }

    required.update(
        (
            "dimensionality_reduction",
            "ridge",
            "baseline",
            representation,
        )
        for representation in REDUCTION_REPRESENTATIONS["regression"]
    )

    missing = required - set(pairs)

    if missing:
        raise ValueError(
            f"Missing required configurations: {sorted(missing)}"
        )

    verified_reductions = _verify_reduced_eligibility(
        "regression", "ridge", pairs, config
    )

    eligible = []

    for key, pair in sorted(pairs.items()):
        owner, model_name, configuration, representation = key

        if owner == "dimensionality_reduction":
            if representation == "original":
                continue

            if (
                configuration != "tuned"
                or representation not in verified_reductions
            ):
                continue

        validation = pair["validation"]
        cv = pair["cv"]

        parameters = validation["parameters"]

        if parameters != cv["parameters"]:
            raise ValueError(
                f"CV/validation parameter mismatch: {key}"
            )

        if not isinstance(parameters, dict):
            raise TypeError(
                f"Parameters must be a dictionary: {key}"
            )

        if any(
            not isinstance(name, str)
            or name.startswith("model__")
            for name in parameters
        ):
            raise ValueError(
                f"Invalid estimator parameter name: {key}"
            )

        for record in (validation, cv):
            value = record["metrics"]["mae"]

            if not isinstance(value, (int, float)):
                raise ValueError(f"Non-numeric MAE: {key}")

            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid MAE: {key}")

        estimator = get_model(model_name, config)
        estimator.set_params(**parameters)

        if owner == "regression":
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
                representation,
                estimator,
                config,
            )

        cloned = clone(pipeline)

        if (
            cloned.named_steps["model"].get_params(deep=False)
            != estimator.get_params(deep=False)
        ):
            raise ValueError(
                f"Pipeline cloning changed parameters: {key}"
            )

        eligible.append({
            "model": model_name,
            "configuration": configuration,
            "representation": representation,
        })

    if not eligible:
        raise ValueError("No eligible regression configurations.")

    if selection_path.exists():
        raise PermissionError(
            "Selection appeared during readiness inspection."
        )

    return {
        "task": "regression",
        "ready": True,
        "final_test_locked": True,
        "selection_frozen": False,
        "verified_reductions": sorted(verified_reductions),
        "eligible_count": len(eligible),
        "eligible": eligible,
    }


def main() -> None:
    result = check_readiness()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
