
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
