import hashlib
import json
from pathlib import Path


def verify_artifact(model_path, metadata_path, task):
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    if not model_path.is_file():
        raise FileNotFoundError(f"Model missing: {model_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))

    if metadata.get("task") != task:
        raise ValueError("Artifact task mismatch.")

    expected = metadata.get("artifact_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Missing or invalid artifact checksum.")

    checksum = hashlib.sha256()

    with model_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)

    if checksum.hexdigest() != expected.lower():
        raise ValueError("Artifact checksum mismatch.")

    return metadata