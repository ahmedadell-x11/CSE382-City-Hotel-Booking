
"""Reproducible dataset splitting and task-specific data access."""

import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
)

from src.utils.config import PROJECT_ROOT
from src.data.loader import load_data
from src.data.cleaning import clean_data


SPLIT_FILES = {
    "train": "train_indices.csv",
    "validation": "validation_indices.csv",
    "test": "test_indices.csv",
}

MANIFEST_FILE = "split_manifest.json"

CLEANING_POLICY = "deterministic_v1_drop_exact"


def _split_directory(config: dict):
    """Return the configured split directory."""

    return PROJECT_ROOT / config["split"]["directory"]


def _calculate_split_hash(directory) -> str:
    """Calculate SHA-256 from the three saved CSV files."""

    hasher = hashlib.sha256()

    for filename in SPLIT_FILES.values():
        file_path = directory / filename
        hasher.update(file_path.read_bytes())

    return hasher.hexdigest()


def _manifest_settings(
    config: dict,
    dataset_sha256: str,
) -> dict:
    """Return the shared metadata required by the manifest."""

    return {
        "dataset_sha256": dataset_sha256,
        "cleaning_policy": CLEANING_POLICY,
        "feature_schema_version": config["project"]["schema_version"],
        "strategy": config["split"]["strategy"],
        "seed": config["project"]["random_state"],
        "cv_folds": config["evaluation"]["cv_folds"],
        "ratios": {
            name: config["split"][name]
            for name in SPLIT_FILES
        },
    }


def _validate_partitions(
    partitions: dict,
    n_folds: int,
) -> None:
    """Verify split structure, row IDs and CV assignments."""

    used_ids = set()

    for name in SPLIT_FILES:
        frame = partitions[name]

        expected_columns = (
            ["row_id", "cv_fold"]
            if name == "train"
            else ["row_id"]
        )

        if frame.columns.tolist() != expected_columns:
            raise ValueError(
                f"Invalid columns in {name} split."
            )

        if frame.empty:
            raise ValueError(
                f"The {name} split is empty."
            )

        if not pd.api.types.is_integer_dtype(frame["row_id"]):
            raise ValueError(
                f"Invalid row ID type in {name} split."
            )

        if (frame["row_id"] < 0).any():
            raise ValueError("Negative row IDs detected.")

        if not frame["row_id"].is_unique:
            raise ValueError(
                f"Duplicate row IDs in {name} split."
            )

        if not frame["row_id"].is_monotonic_increasing:
            raise ValueError(
                f"Row IDs in {name} split are not sorted."
            )

        current_ids = set(frame["row_id"])

        if used_ids.intersection(current_ids):
            raise ValueError(
                "Data leakage: overlapping split row IDs."
            )

        used_ids.update(current_ids)

    folds = partitions["train"]["cv_fold"]

    if not pd.api.types.is_integer_dtype(folds):
        raise ValueError("CV fold IDs must be integers.")

    if set(folds) != set(range(n_folds)):
        raise ValueError("Invalid cross-validation fold IDs.")


def create_splits(
    df: pd.DataFrame,
    config: dict,
) -> dict:
    """Create, validate and save the dataset partitions."""

    seed = config["project"]["random_state"]

    n_folds = config["evaluation"]["cv_folds"]

    split_config = config["split"]

    if split_config["strategy"] != "stratified_random":
        raise ValueError("Unsupported split strategy.")

    if split_config["stratify"] != "IsCanceled":
        raise ValueError("Stratification must use IsCanceled.")

    ratios = (
        split_config["train"],
        split_config["validation"],
        split_config["test"],
    )

    if ratios != (0.70, 0.15, 0.15):
        raise ValueError(
            "Expected a 70/15/15 split."
        )

    if seed != 42 or n_folds != 5:
        raise ValueError(
            "Expected seed 42 and five CV folds."
        )

    if df.attrs.get("cleaning_policy") != CLEANING_POLICY:
        raise ValueError(
            "Dataset must be cleaned before splitting."
        )

    dataset_sha256 = df.attrs.get("dataset_sha256")

    if not dataset_sha256:
        raise ValueError("Dataset checksum is missing.")

    if not df["row_id"].is_unique:
        raise ValueError("Dataset row IDs must be unique.")

    indexed = df.set_index("row_id").sort_index()

    row_ids = indexed.index.to_numpy()

    labels = indexed["IsCanceled"]

    if not labels.isin([0, 1]).all():
        raise ValueError("Invalid classification labels.")

    # First split: 70% training and 30% remaining.
    train_ids, remaining_ids = train_test_split(
        row_ids,
        test_size=0.30,
        random_state=seed,
        stratify=labels.loc[row_ids],
    )

    # Second split: divide the remaining 30% equally.
    validation_ids, test_ids = train_test_split(
        remaining_ids,
        test_size=0.50,
        random_state=seed,
        stratify=labels.loc[remaining_ids],
    )

    train_ids = np.sort(train_ids)

    validation_ids = np.sort(validation_ids)

    test_ids = np.sort(test_ids)

    # Generate five folds using the training partition only.
    cv = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed,
    )

    cv_fold = np.full(
        len(train_ids),
        -1,
        dtype=np.int64,
    )

    train_labels = labels.loc[train_ids].to_numpy()

    for fold, (_, validation_positions) in enumerate(
        cv.split(train_ids, train_labels)
    ):
        cv_fold[validation_positions] = fold

    partitions = {
        "train": pd.DataFrame({
            "row_id": train_ids,
            "cv_fold": cv_fold,
        }),
        "validation": pd.DataFrame({
            "row_id": validation_ids,
        }),
        "test": pd.DataFrame({
            "row_id": test_ids,
        }),
    }

    _validate_partitions(partitions, n_folds)

    # Check that every cleaned row belongs to one partition.
    assigned_ids = set().union(
        *[
            set(frame["row_id"])
            for frame in partitions.values()
        ]
    )

    if assigned_ids != set(row_ids):
        raise ValueError(
            "Split assignments do not cover the cleaned dataset."
        )

    # Verify comparable cancellation proportions.
    overall_rate = float(labels.mean())

    for name, frame in partitions.items():
        partition_rate = float(
            labels.loc[frame["row_id"]].mean()
        )

        if abs(partition_rate - overall_rate) > 0.01:
            raise ValueError(
                f"Cancellation proportion differs in {name}."
            )
   
    # Locate the shared split files.
    directory = _split_directory(config)

    expected_paths = [
        directory / filename
        for filename in SPLIT_FILES.values()
    ]

    expected_paths.append(
        directory / MANIFEST_FILE
    )

    # Protect existing splits against accidental replacement.
    if any(path.exists() for path in expected_paths):

        if not all(path.is_file() for path in expected_paths):

            raise FileExistsError(
                "Existing split files are incomplete. "
                "Restore the canonical split files before continuing."
            )

        # Validate existing metadata, checksums and partitions.
        saved = load_splits(config)

        if (
            saved["manifest"]["dataset_sha256"]
            != dataset_sha256
        ):

            raise ValueError(
                "Existing splits belong to a different dataset."
            )

        # Compare proposed assignments against saved assignments.
        identical = all(
            np.array_equal(
                partitions[name].to_numpy(),
                saved[name].to_numpy(),
            )
            for name in SPLIT_FILES
        )

        if not identical:

            raise ValueError(
                "Conflicting existing splits detected. "
                "Refusing to overwrite the shared partitions."
            )

        # Existing splits are valid and identical.
        # Return them without rewriting any files.
        return saved

    # No existing split files: create the initial partitions.
    directory.mkdir(parents=True, exist_ok=True)


    for name, filename in SPLIT_FILES.items():
        partitions[name].to_csv(
            directory / filename,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )

    manifest = _manifest_settings(
        config,
        dataset_sha256,
    )

    manifest["row_counts"] = {
        name: len(frame)
        for name, frame in partitions.items()
    }

    manifest["split_hash"] = _calculate_split_hash(
        directory
    )

    manifest_path = directory / MANIFEST_FILE

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    partitions["manifest"] = manifest

    return partitions


def load_splits(config: dict) -> dict:
    """Load saved splits and verify their integrity."""

    directory = _split_directory(config)

    manifest_path = directory / MANIFEST_FILE

    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Split manifest not found. "
            "Run create_splits first."
        )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    # Verify that the original dataset has not changed.
    dataset_path = PROJECT_ROOT / config["data"]["path"]

    dataset_sha256 = hashlib.sha256(
        dataset_path.read_bytes()
    ).hexdigest()

    if dataset_sha256 != manifest["dataset_sha256"]:
        raise ValueError(
            "Dataset checksum does not match the saved splits."
        )

    expected_settings = _manifest_settings(
        config,
        dataset_sha256,
    )

    for key, value in expected_settings.items():
        if manifest.get(key) != value:
            raise ValueError(
                f"Split manifest mismatch: {key}."
            )

    # Detect any modifications to the saved split files.
    current_hash = _calculate_split_hash(directory)

    if current_hash != manifest["split_hash"]:
        raise ValueError("Split checksum mismatch.")

    partitions = {}

    for name, filename in SPLIT_FILES.items():
        partitions[name] = pd.read_csv(
            directory / filename
        )

    _validate_partitions(
        partitions,
        config["evaluation"]["cv_folds"],
    )

    actual_counts = {
        name: len(frame)
        for name, frame in partitions.items()
    }

    if actual_counts != manifest["row_counts"]:
        raise ValueError(
            "Split row counts do not match the manifest."
        )

    partitions["manifest"] = manifest

    return partitions


def get_task_data(
    task: str,
    split: str,
    config: dict,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Return task-specific features and aligned targets."""

    allowed_tasks = {
        "regression",
        "classification",
        "clustering",
    }

    if task not in allowed_tasks:
        raise ValueError(f"Unknown task: {task}.")

    if task == "clustering":
        if split != "all":
            raise ValueError(
                "Clustering only supports split='all'."
            )

    else:
        allowed_splits = {
            "train",
            "validation",
            "test",
            "train_validation",
        }

        if split not in allowed_splits:
            raise ValueError(f"Unknown split: {split}.")

        # Ordinary training and tuning cannot request test data.
        if (
            split == "test"
            and config["evaluation"]["final_test_locked"]
        ):
            raise PermissionError(
                "The final test set is locked."
            )

    # Import here so split generation can be tested before
    # the feature schema module is implemented.
    from src.preprocessing.feature_schema import (
        get_feature_columns,
    )

    raw = load_data(config)

    cleaned = clean_data(raw, config)

    indexed = cleaned.set_index("row_id").sort_index()

    feature_columns = get_feature_columns(task, config)

    # Clustering uses all eligible records without targets.
    if task == "clustering":
        X = indexed.loc[:, feature_columns].copy()

        return X, None

    partitions = load_splits(config)

    assigned_ids = set().union(
        *[
            set(partitions[name]["row_id"])
            for name in SPLIT_FILES
        ]
    )

    if assigned_ids != set(indexed.index):
        raise ValueError(
            "Saved splits do not match the cleaned dataset."
        )

    if split == "train_validation":
        selected_ids = sorted(
            partitions["train"]["row_id"].tolist()
            + partitions["validation"]["row_id"].tolist()
        )

    else:
        selected_ids = partitions[split]["row_id"].tolist()

    selected = indexed.loc[selected_ids]

    target = config["tasks"][task]["target"]

    X = selected.loc[:, feature_columns].copy()

    y = selected.loc[:, target].copy()

    return X, y
