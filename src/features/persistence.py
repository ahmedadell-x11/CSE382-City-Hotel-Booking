"""Persist controlled reduction baseline results without replacing evidence."""

import csv
import io
import json
import os
from tempfile import TemporaryDirectory

from src.tuning.experiment_logger import (
    METRIC_KEYS,
    RESULT_COLUMNS,
    _canonical_split_hash,
    _check_split_identity,
    _normalize_json,
    _validate_result_record,
    write_results,
)
from src.utils.config import PROJECT_ROOT


NAMESPACE = "dimensionality_reduction"


def _check_protection(tasks, config):
    """Protect frozen selections and the final test partition."""

    if config["evaluation"]["final_test_locked"] is not True:
        raise PermissionError(
            "Development experiments require the final test lock."
        )

    root = PROJECT_ROOT / config["paths"]["outputs"]

    for task in tasks:
        if (root / task / "selection.json").exists():
            raise PermissionError(
                f"{task} model selection is already frozen."
            )


def _snapshot(path):
    """Read existing evidence without modifying it."""

    return path.read_bytes() if path.exists() else None


def _read_records(snapshot, split_hash):
    """Load and validate existing experimental records."""

    if snapshot is None:
        return []

    reader = csv.DictReader(
        io.StringIO(
            snapshot.decode("utf-8"),
            newline="",
        )
    )

    if reader.fieldnames != RESULT_COLUMNS:
        raise ValueError(
            "Invalid dimensionality reduction CSV schema."
        )

    records = []
    seen = set()

    for row in reader:

        if None in row or any(
            value is None for value in row.values()
        ):
            raise ValueError(
                "Malformed dimensionality reduction CSV row."
            )

        row["parameters"] = json.loads(row["parameters"])
        row["metrics"] = json.loads(row["metrics"])
        row["training_time"] = float(row["training_time"])
        row["seed"] = int(row["seed"])

        record = _normalize_json(row)

        _validate_result_record(NAMESPACE, record)
        _check_split_identity(record, split_hash)

        identifier = record["experiment_id"]

        if identifier in seen:
            raise ValueError(
                "Duplicate existing experiment_id."
            )

        seen.add(identifier)
        records.append(record)

    return records


def _expected_ids(model, representations):
    """Construct the required baseline experiment identifiers."""

    return {
        f"{NAMESPACE}:{model}:baseline:"
        f"{representation}:{split}:supervised"
        for representation in representations
        for split in ("cv", "validation")
    }


def run_and_persist_baselines(
    tasks,
    config,
    *,
    runner,
    representations,
):
    """Run requested tasks and atomically publish complete baseline pairs."""

    tasks = tuple(tasks)

    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError(
            "Supply distinct development tasks."
        )

    if any(
        task not in ("regression", "classification")
        for task in tasks
    ):
        raise ValueError(
            "Unsupported dimensionality reduction task."
        )

    _check_protection(tasks, config)

    settings = config["task_settings"][NAMESPACE]

    models = {
        task: settings[f"{task}_model"]
        for task in tasks
    }

    split_hash = _canonical_split_hash(config)

    directory = (
        PROJECT_ROOT
        / config["paths"]["outputs"]
        / NAMESPACE
    )

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "results.csv"
    lock = directory / "results.csv.lock"

    try:

        handle = lock.open(
            "x",
            encoding="utf-8",
        )

    except FileExistsError as exc:

        raise PermissionError(
            "Another results writer is active."
        ) from exc

    try:

        with handle:
            handle.write(str(os.getpid()))

        original = _snapshot(path)

        existing = _read_records(
            original,
            split_hash,
        )

        if any(
            record["model"] in models.values()
            for record in existing
        ):
            raise ValueError(
                "Existing evidence for a requested model; "
                "refusing to overwrite."
            )

        new_records = []

        for task in tasks:

            _check_protection(tasks, config)

            records = _normalize_json(
                runner(task, config)
            )

            if not isinstance(records, list):
                raise ValueError(
                    "Experiment runner must return a list."
                )

            expected = _expected_ids(
                models[task],
                representations[task],
            )

            identifiers = []

            for record in records:

                _validate_result_record(
                    NAMESPACE,
                    record,
                )

                _check_split_identity(
                    record,
                    split_hash,
                )

                if set(record["metrics"]) != METRIC_KEYS[task]:
                    raise ValueError(
                        "Incorrect task metric schema."
                    )

                identifiers.append(
                    record["experiment_id"]
                )

            if (
                len(identifiers) != len(expected)
                or set(identifiers) != expected
            ):
                raise ValueError(
                    "Incomplete or duplicated baseline "
                    "experiment records."
                )

            new_records.extend(records)

        # Use the actual shared experiment logger.
        # Stage the output before replacing the destination.
        with TemporaryDirectory(
            dir=directory,
        ) as temporary:

            staged_config = {
                **config,
                "paths": {
                    **config["paths"],
                    "outputs": temporary,
                },
            }

            write_results(
                NAMESPACE,
                existing + new_records,
                staged_config,
            )

            _check_protection(tasks, config)

            if _snapshot(path) != original:
                raise RuntimeError(
                    "Existing evidence changed during execution."
                )

            os.replace(
                os.path.join(
                    temporary,
                    NAMESPACE,
                    "results.csv",
                ),
                path,
            )

        return new_records

    finally:

        lock.unlink(missing_ok=True)