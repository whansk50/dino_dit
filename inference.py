"""Inference command."""

import json
import math
from pathlib import Path
import sys
import time

from dit_layout_bench.backends import get_backend
from dit_layout_bench.arguments import parser_for, validated_config
from dit_layout_bench.paths import RESULT_FILE_NAME
from dit_layout_bench.prediction import (
    coco_annotation,
    coco_categories,
    coco_image,
    collect_image_paths,
    save_visualization,
)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _latency_summary(latencies: list[float]) -> str:
    """Summarize per-image prediction times (seconds) for the console.

    Each sample covers one ``predictor(image_path)`` call: image decoding,
    preprocessing, the forward pass and postprocessing. The first sample
    includes one-time CUDA warm-up.
    """
    total = sum(latencies)
    throughput = len(latencies) / total if total else 0.0
    return (
        f"Latency per image: p50 {_percentile(latencies, 0.50) * 1000:.1f} ms, "
        f"p95 {_percentile(latencies, 0.95) * 1000:.1f} ms | "
        f"throughput {throughput:.2f} img/s | "
        f"total {total:.2f} s for {len(latencies)} images"
    )


def _synchronize_cuda(device: str) -> None:
    import torch

    selected = torch.device(device)
    if selected.type == "cuda":
        torch.cuda.synchronize(selected)


def _result_path(images: Path, json_output: Path | None) -> Path:
    """Use --json-output, otherwise result.json at the same level as --images.

    ``./images/`` gives ``./result.json``; ``./images/page.png`` gives
    ``./images/result.json``.
    """
    if json_output is not None:
        return json_output
    return images.parent / RESULT_FILE_NAME


def main(argv=None) -> None:
    parser = parser_for("inference")
    args = parser.parse_args(argv)
    config = validated_config(
        parser,
        args,
        require_data=False,
        require_cuda=True,
        inference=True,
    )
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    try:
        image_paths = collect_image_paths(args.images)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    # Drawn images keep the input file names, so writing them into the input
    # directory would overwrite the original images.
    input_dir = image_paths[0].parent
    if (
        args.draw_boxes_to is not None
        and args.draw_boxes_to.resolve() == input_dir.resolve()
    ):
        parser.error(
            f"--draw-boxes-to must not be the input image directory ({input_dir}): "
            "drawn images keep the input file names and would overwrite the "
            "original images. Choose a separate directory."
        )
    threshold = (
        args.score_threshold
        if args.score_threshold is not None
        else config.score_threshold()
    )
    backend = get_backend(config.detector)
    backend.preflight()
    predictor = backend.build_predictor(
        config, args.checkpoint, score_threshold=threshold
    )
    images = []
    annotations = []
    latencies = []
    # Image ids follow the sorted order from collect_image_paths; each
    # images entry keeps file_name so the id can be matched to ground truth.
    for image_id, image_path in enumerate(image_paths, start=1):
        print(
            f"[{image_id}/{len(image_paths)}] {image_path.name}",
            file=sys.stderr,
        )
        # CUDA work is asynchronous. Synchronize around the predictor so
        # the end-to-end sample does not under-report kernel execution.
        _synchronize_cuda(config.device)
        started_at = time.perf_counter()
        image_predictions = predictor(image_path)
        _synchronize_cuda(config.device)
        latencies.append(time.perf_counter() - started_at)
        # Every input image is listed, including images without detections.
        images.append(coco_image(image_id, image_path))
        annotations.extend(
            coco_annotation(len(annotations) + index, image_id, prediction)
            for index, prediction in enumerate(image_predictions, start=1)
        )
        if args.draw_boxes_to is not None:
            save_visualization(
                image_path,
                image_predictions,
                args.draw_boxes_to / image_path.name,
            )
    print(_latency_summary(latencies), file=sys.stderr)
    print(f"Predicted boxes: {len(annotations)}", file=sys.stderr)
    # Same layout as a PubLayNet annotation file, plus a score per annotation.
    result = {
        "images": images,
        "annotations": annotations,
        "categories": coco_categories(),
    }
    result_path = _result_path(args.images, args.json_output)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Predictions: {result_path}", file=sys.stderr)
    if args.draw_boxes_to is not None:
        print(f"Images with boxes: {args.draw_boxes_to}", file=sys.stderr)


if __name__ == "__main__":
    main()
