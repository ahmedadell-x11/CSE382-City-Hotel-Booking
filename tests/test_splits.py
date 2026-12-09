
"""Tests for reproducible splits and overwrite protection."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.utils.config import load_config_for_tasks

from src.data.splits import (
    create_splits,
    load_splits,
    _calculate_split_hash,
)


@pytest.fixture
def synthetic_split_data(tmp_path):
    """Create isolated synthetic records for split testing."""

    config = load_config_for_tasks([])

    dataset_path = tmp_path / "H2.csv"

    dataset_path.write_bytes(
        b"synthetic dataset for split tests"
    )

    split_directory = tmp_path / "splits"

    config["data"]["path"] = str(dataset_path)

    config["split"]["directory"] = str(split_directory)

    df = pd.DataFrame({
        "row_id": np.arange(200),
        "IsCanceled": np.tile([0, 1], 100),
    })

    df.attrs["dataset_sha256"] = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    df.attrs["cleaning_policy"] = (
        "deterministic_v1_drop_exact"
    )

    return df, config, split_directory


def test_initial_split_creation(synthetic_split_data):

    df, config, directory = synthetic_split_data

    splits = create_splits(df, config)

    assert len(splits["train"]) == 140

    assert len(splits["validation"]) == 30

    assert len(splits["test"]) == 30

    assert (directory / "split_manifest.json").is_file()

    assert set(
        splits["train"]["cv_fold"]
    ) == {0, 1, 2, 3, 4}


def test_identical_splits_are_reused(
    synthetic_split_data,
    monkeypatch,
):

    df, config, directory = synthetic_split_data

    first = create_splits(df, config)

    original_files = {
        path.name: path.read_bytes()
        for path in directory.iterdir()
    }

    def reject_write(*args, **kwargs):
        pytest.fail("Existing splits must not be rewritten.")

    monkeypatch.setattr(
        pd.DataFrame,
        "to_csv",
        reject_write,
    )

    second = create_splits(df, config)

    assert (
        first["manifest"]["split_hash"]
        == second["manifest"]["split_hash"]
    )

    for filename, contents in original_files.items():

        assert (
            directory / filename
        ).read_bytes() == contents


def test_incomplete_splits_rejected(synthetic_split_data):

    df, config, directory = synthetic_split_data

    create_splits(df, config)

    missing_path = directory / "validation_indices.csv"

    missing_path.unlink()

    original_train = (
        directory / "train_indices.csv"
    ).read_bytes()

    with pytest.raises(
        FileExistsError,
        match="incomplete",
    ):

        create_splits(df, config)

    assert not missing_path.exists()

    assert (
        directory / "train_indices.csv"
    ).read_bytes() == original_train


def test_corrupted_split_rejected(synthetic_split_data):

    df, config, directory = synthetic_split_data

    create_splits(df, config)

    path = directory / "train_indices.csv"

    corrupted = path.read_bytes() + b"\n"

    path.write_bytes(corrupted)

    with pytest.raises(
        ValueError,
        match="checksum",
    ):

        create_splits(df, config)

    assert path.read_bytes() == corrupted


def test_conflicting_valid_splits_rejected(synthetic_split_data):

    df, config, directory = synthetic_split_data

    create_splits(df, config)

    train_path = directory / "train_indices.csv"

    train = pd.read_csv(train_path)

    # Change one CV assignment deliberately.
    train.loc[0, "cv_fold"] = (
        train.loc[0, "cv_fold"] + 1
    ) % 5

    train.to_csv(
        train_path,
        index=False,
        lineterminator="\n",
    )

    # Update the checksum so the saved files remain
    # structurally valid but differ from the canonical split.
    manifest_path = directory / "split_manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    manifest["split_hash"] = _calculate_split_hash(
        directory
    )

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    # Existing files pass ordinary integrity validation.
    load_splits(config)

    original_files = {
        path.name: path.read_bytes()
        for path in directory.iterdir()
    }

    with pytest.raises(
        ValueError,
        match="Conflicting existing splits",
    ):

        create_splits(df, config)

    # Verify that no existing file was modified.
    for filename, contents in original_files.items():

        assert (
            directory / filename
        ).read_bytes() == contents


# Additional partition integrity and data access tests.

from src.data.splits import (
    SPLIT_FILES,
    _validate_partitions,
    get_task_data,
)

from src.preprocessing.feature_schema import (
    FEATURE_SCHEMA,
    get_feature_columns,
)


def test_partitions_cover_dataset_without_overlap(
    synthetic_split_data,
):

    df, config, _ = synthetic_split_data

    saved = create_splits(df, config)

    train_ids = set(saved["train"]["row_id"])

    validation_ids = set(
        saved["validation"]["row_id"]
    )

    test_ids = set(saved["test"]["row_id"])

    assert train_ids.isdisjoint(validation_ids)

    assert train_ids.isdisjoint(test_ids)

    assert validation_ids.isdisjoint(test_ids)

    assert (
        train_ids | validation_ids | test_ids
    ) == set(df["row_id"])


def test_overlapping_partitions_rejected(
    synthetic_split_data,
):

    df, config, _ = synthetic_split_data

    saved = create_splits(df, config)

    partitions = {
        name: saved[name].copy()
        for name in SPLIT_FILES
    }

    partitions["validation"].loc[0, "row_id"] = (
        partitions["train"].loc[0, "row_id"]
    )

    partitions["validation"] = (
        partitions["validation"]
        .sort_values("row_id")
        .reset_index(drop=True)
    )

    with pytest.raises(
        ValueError,
        match="overlapping split row IDs",
    ):
        _validate_partitions(partitions, 5)


def test_manifest_seed_mismatch_rejected(
    synthetic_split_data,
):

    df, config, _ = synthetic_split_data

    create_splits(df, config)

    config["project"]["random_state"] = 43

    with pytest.raises(
        ValueError,
        match="Split manifest mismatch",
    ):
        load_splits(config)


def test_manifest_row_count_mismatch_rejected(
    synthetic_split_data,
):

    df, config, directory = synthetic_split_data

    create_splits(df, config)

    path = directory / "split_manifest.json"

    manifest = json.loads(
        path.read_text(encoding="utf-8")
    )

    manifest["row_counts"]["train"] += 1

    path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Split row counts",
    ):
        load_splits(config)


@pytest.fixture
def task_data_fixture(
    synthetic_split_data,
    monkeypatch,
):
    """Provide synthetic cleaned records for task data access."""

    df, config, _ = synthetic_split_data

    config["task_settings"] = {
        task: {
            key: list(value)
            for key, value in schema.items()
        }
        for task, schema in FEATURE_SCHEMA.items()
    }

    # Supply all features used by the task schemas.
    for schema in FEATURE_SCHEMA.values():

        for column in schema["numeric_features"]:

            if column not in df.columns:
                df[column] = 1.0

        for column in schema["categorical_features"]:

            if column not in df.columns:
                df[column] = "example"

    df["ADR"] = (
        100.0 + df["row_id"] * 0.5
    )

    saved = create_splits(df, config)

    # Isolate task data access from the real CSV loader.
    monkeypatch.setattr(
        "src.data.splits.load_data",
        lambda config: df.copy(deep=True),
    )

    monkeypatch.setattr(
        "src.data.splits.clean_data",
        lambda data, config: data,
    )

    return df, config, saved


@pytest.mark.parametrize(
    "task, target",
    [
        ("regression", "ADR"),
        ("classification", "IsCanceled"),
    ],
)
def test_supervised_task_data_alignment(
    task_data_fixture,
    task,
    target,
):

    df, config, saved = task_data_fixture

    X, y = get_task_data(
        task,
        "train",
        config,
    )

    expected_ids = saved["train"]["row_id"].tolist()

    assert X.shape == (140, 18)

    assert X.index.tolist() == expected_ids

    assert X.index.equals(y.index)

    assert X.columns.tolist() == get_feature_columns(
        task,
        config,
    )

    assert "ADR" not in X.columns

    assert "IsCanceled" not in X.columns

    assert "row_id" not in X.columns

    expected_target = (
        df.set_index("row_id")
        .loc[expected_ids, target]
    )

    pd.testing.assert_series_equal(
        y,
        expected_target,
    )


def test_train_validation_combination(
    task_data_fixture,
):

    _, config, saved = task_data_fixture

    X, y = get_task_data(
        "regression",
        "train_validation",
        config,
    )

    expected_ids = sorted(
        saved["train"]["row_id"].tolist()
        + saved["validation"]["row_id"].tolist()
    )

    assert len(X) == 170

    assert X.index.tolist() == expected_ids

    assert X.index.equals(y.index)

    assert set(X.index).isdisjoint(
        set(saved["test"]["row_id"])
    )


def test_final_test_set_locked(
    task_data_fixture,
):

    _, config, _ = task_data_fixture

    with pytest.raises(
        PermissionError,
        match="final test set is locked",
    ):
        get_task_data(
            "regression",
            "test",
            config,
        )


def test_explicit_final_test_unlock(
    task_data_fixture,
):

    from copy import deepcopy

    _, config, saved = task_data_fixture

    evaluation_config = deepcopy(config)

    evaluation_config["evaluation"][
        "final_test_locked"
    ] = False

    X, y = get_task_data(
        "regression",
        "test",
        evaluation_config,
    )

    assert len(X) == 30

    assert X.index.tolist() == (
        saved["test"]["row_id"].tolist()
    )

    assert X.index.equals(y.index)

    # The original configuration remains locked.
    assert config["evaluation"]["final_test_locked"] is True


def test_clustering_data_has_no_targets(
    task_data_fixture,
):

    df, config, _ = task_data_fixture

    X, y = get_task_data(
        "clustering",
        "all",
        config,
    )

    assert X.shape == (200, 14)

    assert y is None

    assert set(X.index) == set(df["row_id"])

    assert X.columns.tolist() == get_feature_columns(
        "clustering",
        config,
    )

    assert "ADR" not in X.columns

    assert "IsCanceled" not in X.columns

    assert "row_id" not in X.columns


@pytest.mark.parametrize(
    "task, split",
    [
        ("clustering", "train"),
        ("regression", "all"),
    ],
)
def test_invalid_task_split_rejected(
    task_data_fixture,
    task,
    split,
):

    _, config, _ = task_data_fixture

    with pytest.raises(ValueError):
        get_task_data(
            task,
            split,
            config,
        )
