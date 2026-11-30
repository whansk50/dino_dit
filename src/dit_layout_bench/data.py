"""PubLayNet layout and annotation validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .spec import PUBLAYNET_CATEGORIES


SPLITS = ("train", "val")


def annotation_fingerprints(root: str | Path) -> dict[str, str]:
    """Return stable SHA-256 identifiers for the two COCO annotation files."""
    root = Path(root)
    result = {}
    for split in SPLITS:
        path = root / "annotations" / f"{split}.json"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result[f"data.{split}_annotation_sha256"] = digest.hexdigest()
    return result


@dataclass(frozen=True)
class DatasetSummary:
    split: str
    images: int
    annotations: int


def validate_publaynet(root: str | Path) -> tuple[DatasetSummary, DatasetSummary]:
    root = Path(root)
    summaries: list[DatasetSummary] = []
    for split in SPLITS:
        image_dir = root / split
        annotation_path = root / "annotations" / f"{split}.json"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"PubLayNet image directory not found: {image_dir}")
        if not annotation_path.is_file():
            raise FileNotFoundError(f"PubLayNet annotation not found: {annotation_path}")
        try:
            document = json.loads(annotation_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {annotation_path}: {error}") from error
        if not isinstance(document, dict):
            raise ValueError(f"COCO annotation root must be an object: {annotation_path}")
        category_items = document.get("categories", [])
        categories = {int(item["id"]): item["name"] for item in category_items}
        if (
            len(category_items) != len(categories)
            or categories != PUBLAYNET_CATEGORIES
        ):
            raise ValueError(
                f"{annotation_path} category mapping must be exactly "
                f"{PUBLAYNET_CATEGORIES}, got {categories}"
            )
        images = document.get("images", [])
        image_ids = {int(item["id"]) for item in images}
        if len(image_ids) != len(images):
            raise ValueError(f"{annotation_path} contains duplicate image IDs")
        dangling = [
            item["id"]
            for item in document.get("annotations", [])
            if int(item["image_id"]) not in image_ids
            or int(item["category_id"]) not in PUBLAYNET_CATEGORIES
        ]
        if dangling:
            raise ValueError(f"{annotation_path} has invalid annotations: {dangling[:5]}")
        summaries.append(
            DatasetSummary(split, len(image_ids), len(document.get("annotations", [])))
        )
    return summaries[0], summaries[1]
