"""Backend-neutral prediction serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .spec import PUBLAYNET_CATEGORIES


IMAGE_EXTENSIONS = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)

_CATEGORY_COLORS = {
    1: "#1f77b4",
    2: "#ff7f0e",
    3: "#2ca02c",
    4: "#d62728",
    5: "#9467bd",
}


def prediction_record(
    box_xyxy: Any,
    score: float,
    category_id: int,
) -> dict[str, Any]:
    """One box predicted for one image, in original-image coordinates.

    The record does not name its image: the caller knows which image it asked
    for and assigns the result ``image_id`` itself (see ``coco_annotation``).
    """
    if category_id not in PUBLAYNET_CATEGORIES:
        raise ValueError(f"Invalid PubLayNet prediction category: {category_id}")
    return {
        "box_xyxy": box_xyxy.tolist(),
        "score": float(score),
        "category_id": category_id,
    }


def coco_image(image_id: int, image_path: str | Path) -> dict[str, Any]:
    """Describe one input image as a PubLayNet/COCO ``images`` entry.

    ``file_name`` keeps the input file name so a separately managed evaluation
    can match this image with the same file in a ground-truth annotation file.
    """
    from PIL import Image

    image_path = Path(image_path)
    with Image.open(image_path) as image:
        width, height = image.size
    return {
        "id": image_id,
        "file_name": image_path.name,
        "width": width,
        "height": height,
    }


def coco_annotation(
    annotation_id: int, image_id: int, prediction: dict[str, Any]
) -> dict[str, Any]:
    """Convert one backend prediction to a PubLayNet/COCO ``annotations`` entry.

    Detection only: no ``segmentation`` is produced. ``score`` is the one field
    a ground-truth annotation does not have.
    """
    x1, y1, x2, y2 = (float(value) for value in prediction["box_xyxy"])
    width, height = x2 - x1, y2 - y1
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": int(prediction["category_id"]),
        "bbox": [x1, y1, width, height],
        "area": width * height,
        "iscrowd": 0,
        "score": float(prediction["score"]),
    }


def coco_categories() -> list[dict[str, Any]]:
    """Return the PubLayNet ``categories`` entries."""
    return [
        {"id": category_id, "name": name}
        for category_id, name in PUBLAYNET_CATEGORIES.items()
    ]


def collect_image_paths(path: str | Path) -> list[Path]:
    """Return one image or the directly contained images in stable order.

    A path with an image extension names one image; any other path names a
    directory.
    """
    path = Path(path)
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Image directory not found: {path}")
    images = sorted(
        candidate
        for candidate in path.iterdir()
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No supported images found in directory: {path}")
    return images


def save_visualization(
    image_path: str | Path,
    predictions: Iterable[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Draw backend-neutral predictions in original-image coordinates."""
    from PIL import Image, ImageDraw

    image_path = Path(image_path)
    output_path = Path(output_path)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width = max(2, round(min(image.size) / 400))
    for prediction in predictions:
        category_id = int(prediction["category_id"])
        box = [float(value) for value in prediction["box_xyxy"]]
        color = _CATEGORY_COLORS[category_id]
        label = (
            f"{PUBLAYNET_CATEGORIES[category_id]} "
            f"{float(prediction['score']):.2f}"
        )
        draw.rectangle(box, outline=color, width=line_width)
        text_box = draw.textbbox((box[0], box[1]), label)
        text_height = text_box[3] - text_box[1]
        label_top = max(0.0, box[1] - text_height - 4)
        label_box = (box[0], label_top, box[0] + text_box[2] - text_box[0] + 4, box[1])
        draw.rectangle(label_box, fill=color)
        draw.text((box[0] + 2, label_top + 2), label, fill="white")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return output_path
