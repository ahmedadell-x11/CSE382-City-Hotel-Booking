import json
import joblib

from src.regression.finalization import (
    verify_frozen_selection,
    verify_regression_evidence_manifest,
    regression_artifact_sha256,
)
from src.utils.config import PROJECT_ROOT
from src.data.splits import get_task_data, load_splits
from src.evaluation.metrics import regression_metrics
from src.regression.evaluate import _validate_pipeline
from src.regression.finalization import (
    verify_frozen_selection,
    verify_regression_evidence_manifest,
)


def evaluate_once(config):
    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError("Final-test lock must remain enabled.")

    selection = verify_frozen_selection(config)
    verify_regression_evidence_manifest(config)

    if selection["test_evaluated"] is not False:
        raise PermissionError("Final test already evaluated.")

    output = PROJECT_ROOT / config["paths"]["outputs"] / "regression"
    result_path = output / "final_test_evaluation.json"
    marker = output / ".final_test_evaluation_started"

    if result_path.exists() or marker.exists():
        raise FileExistsError("Final test already attempted.")

    model_path = (
        PROJECT_ROOT / config["paths"]["artifacts"]
        / "regression/final_pipeline.joblib"
    )

    if not model_path.is_file():
        raise FileNotFoundError("Finalized regression pipeline is missing.")

    checksum_path = model_path.with_suffix(".sha256")
    expected = checksum_path.read_text(encoding="utf-8").strip()

    if regression_artifact_sha256(model_path) != expected:
        raise ValueError("Regression artifact checksum mismatch.")

    pipeline = joblib.load(model_path)
    selected = selection["selected"]

    _validate_pipeline(
        pipeline, selected["model"], config,
        selected["configuration"], selected["representation"],
    )

    params = pipeline.named_steps["model"].get_params(deep=False)

    if any(params.get(k) != v for k, v in selected["params"].items()):
        raise ValueError("Model parameters differ from selection.")

    split_hash = load_splits(config)["manifest"]["split_hash"]

    with marker.open("x", encoding="utf-8") as file:
        file.write("Final test started.\n")

    test_config = {
        **config,
        "evaluation": {
            **config["evaluation"],
            "final_test_locked": False,
        },
    }

    X, y = get_task_data("regression", "test", test_config)

    if not X.index.equals(y.index):
        raise ValueError("Test features and targets are misaligned.")

    result = {
        "status": "completed",
        "task": "regression",
        "split": "test",
        "test_rows": len(y),
        **{k: selected[k] for k in
           ["model", "configuration", "representation"]},
        "test_evaluated": True,
        "split_hash": split_hash,
        "metrics": regression_metrics(y, pipeline.predict(X)),
        "artifact": model_path.relative_to(PROJECT_ROOT).as_posix(),
    }

    with result_path.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)

    return result