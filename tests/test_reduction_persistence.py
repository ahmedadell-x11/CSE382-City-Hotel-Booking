"""Integration tests for persistent reduction experiments."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_reduced_tuning import _publish_evidence

from src.features.persistence import (
    run_and_persist_baselines,
)

from src.tuning.experiment_logger import (
    write_results,
)


REPRESENTATIONS = {
    "regression": ("original", "pca"),
    "classification": ("original", "pca", "lda"),
}

MODELS = {
    "regression": "ridge",
    "classification": "logistic_regression",
}

SPLIT_HASH = "a" * 64


def records_for(task):
    """Construct synthetic standardized experimental records."""

    model = MODELS[task]

    metrics = (
        {
            "mae": 2.0,
            "mse": 9.0,
            "rmse": 3.0,
            "r2": 0.5,
        }
        if task == "regression"
        else {
            "accuracy": 0.8,
            "precision": 0.8,
            "recall": 0.8,
            "f1": 0.8,
            "roc_auc": 0.9,
            "pr_auc": 0.85,
            "confusion_matrix": [
                [4, 1],
                [1, 4],
            ],
        }
    )

    return [
        {
            "experiment_id": (
                f"dimensionality_reduction:{model}:baseline:"
                f"{representation}:{split}:supervised"
            ),
            "task": "dimensionality_reduction",
            "model": model,
            "configuration": "baseline",
            "representation": representation,
            "preprocessing": "schema_v1:scaled:dense",
            "parameters": {},
            "evaluation_split": split,
            "metrics": metrics,
            "training_time": 1.25,
            "split_hash": SPLIT_HASH,
            "seed": 42,
            "sample_id": "supervised",
        }
        for representation in REPRESENTATIONS[task]
        for split in ("cv", "validation")
    ]


class TestReductionPersistence(unittest.TestCase):

    def setUp(self):

        temporary = tempfile.TemporaryDirectory()

        self.addCleanup(temporary.cleanup)

        root = Path(temporary.name)

        split = root / "splits"

        split.mkdir()

        (split / "split_manifest.json").write_text(
            json.dumps(
                {"split_hash": SPLIT_HASH}
            ),
            encoding="utf-8",
        )

        self.config = {
            "split": {
                "directory": str(split),
            },
            "paths": {
                "outputs": str(root / "outputs"),
            },
            "evaluation": {
                "final_test_locked": True,
            },
            "task_settings": {
                "dimensionality_reduction": {
                    "regression_model": "ridge",
                    "classification_model": "logistic_regression",
                }
            },
        }

        self.path = (
            root
            / "outputs"
            / "dimensionality_reduction"
            / "results.csv"
        )

    def run_baselines(self, tasks, runner=None):

        return run_and_persist_baselines(
            tasks,
            self.config,
            runner=runner or (
                lambda task, config: records_for(task)
            ),
            representations=REPRESENTATIONS,
        )

    def forbidden_runner(self, *args):

        self.fail(
            "Training should have been blocked."
        )

    def test_run_all(self):

        records = self.run_baselines(
            ["regression", "classification"]
        )

        self.assertEqual(
            len(records),
            10,
        )

        self.assertEqual(
            len(self.path.read_text().splitlines()),
            11,
        )

    def test_preserve_other_task_and_runtime(self):

        write_results(
            "dimensionality_reduction",
            records_for("classification"),
            self.config,
        )

        previous = set(
            self.path.read_text().splitlines()
        )

        records = self.run_baselines(
            ["regression"]
        )

        self.assertEqual(len(records), 4)

        self.assertTrue(
            previous.issubset(
                set(self.path.read_text().splitlines())
            )
        )

        self.assertEqual(
            len(self.path.read_text().splitlines()),
            11,
        )

        self.assertIn(
            ",1.25,",
            self.path.read_text(),
        )

    def test_repeated_execution_blocked(self):

        self.run_baselines(
            ["regression"]
        )

        before = self.path.read_bytes()

        with self.assertRaisesRegex(
            ValueError,
            "Existing evidence",
        ):
            self.run_baselines(
                ["regression"],
                self.forbidden_runner,
            )

        self.assertEqual(
            self.path.read_bytes(),
            before,
        )

    def test_frozen_selection_blocked(self):

        selection = (
            self.path.parent.parent
            / "regression"
            / "selection.json"
        )

        selection.parent.mkdir(
            parents=True,
        )

        selection.write_text("{}")

        with self.assertRaises(PermissionError):

            self.run_baselines(
                ["regression"],
                self.forbidden_runner,
            )

        self.assertFalse(
            self.path.exists()
        )

    def test_unlocked_test_blocked(self):

        self.config["evaluation"]["final_test_locked"] = False

        with self.assertRaises(PermissionError):

            self.run_baselines(
                ["regression"],
                self.forbidden_runner,
            )

        self.assertFalse(
            self.path.exists()
        )

    def test_incomplete_results_leave_existing_file_unchanged(self):

        self.run_baselines(
            ["classification"]
        )

        before = self.path.read_bytes()

        with self.assertRaisesRegex(
            ValueError,
            "Incomplete",
        ):
            self.run_baselines(
                ["regression"],
                lambda task, config: records_for(task)[:-1],
            )

        self.assertEqual(
            self.path.read_bytes(),
            before,
        )

    def test_duplicate_existing_evidence_blocked(self):

        self.run_baselines(
            ["classification"]
        )

        with self.path.open("a") as file:

            file.write(
                self.path.read_text().splitlines()[1]
                + "\n"
            )

        before = self.path.read_bytes()

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate existing",
        ):
            self.run_baselines(
                ["regression"],
                self.forbidden_runner,
            )

        self.assertEqual(
            self.path.read_bytes(),
            before,
        )

    def test_failure_of_second_task_leaves_no_partial_csv(self):

        def runner(task, config):

            if task == "classification":
                raise RuntimeError("fit failed")

            return records_for(task)

        with self.assertRaisesRegex(
            RuntimeError,
            "fit failed",
        ):

            self.run_baselines(
                ["regression", "classification"],
                runner,
            )

        self.assertFalse(
            self.path.exists()
        )

        self.assertFalse(
            self.path.with_suffix(
                ".csv.lock"
            ).exists()
        )

    def test_csv_publish_failure_restores_existing_search_json(self):

        directory = self.path.parent
        directory.mkdir(parents=True, exist_ok=True)

        search_path = directory / "search_results.json"
        staged_search = directory / "staged_search.json"
        staged_results = directory / "staged_results.csv"

        previous = b'[{"existing": true}]\n'
        search_path.write_bytes(previous)
        staged_search.write_text('[{"new": true}]\n')
        staged_results.write_text("new results\n")

        real_replace = os.replace

        def fail_results(source, destination):
            if Path(destination) == self.path:
                raise OSError("CSV publish failed")
            real_replace(source, destination)

        with patch(
            "scripts.run_reduced_tuning.os.replace",
            side_effect=fail_results,
        ):
            with self.assertRaisesRegex(
                OSError,
                "CSV publish failed",
            ):
                _publish_evidence(
                    staged_search,
                    search_path,
                    staged_results,
                    self.path,
                    previous,
                )

        self.assertEqual(search_path.read_bytes(), previous)
        self.assertFalse(self.path.exists())

    def test_csv_publish_failure_removes_new_search_json(self):

        directory = self.path.parent
        directory.mkdir(parents=True, exist_ok=True)

        search_path = directory / "search_results.json"
        staged_search = directory / "staged_search.json"
        staged_results = directory / "staged_results.csv"

        staged_search.write_text('[{"new": true}]\n')
        staged_results.write_text("new results\n")

        real_replace = os.replace

        def fail_results(source, destination):
            if Path(destination) == self.path:
                raise OSError("CSV publish failed")
            real_replace(source, destination)

        with patch(
            "scripts.run_reduced_tuning.os.replace",
            side_effect=fail_results,
        ):
            with self.assertRaisesRegex(
                OSError,
                "CSV publish failed",
            ):
                _publish_evidence(
                    staged_search,
                    search_path,
                    staged_results,
                    self.path,
                    None,
                )

        self.assertFalse(search_path.exists())
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
