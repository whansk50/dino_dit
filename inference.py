"""Inference command."""

import json
import math
import sys
import time

from dit_layout_bench.backends import get_backend
from dit_layout_bench.arguments import parser_for, validated_config
from dit_layout_bench.prediction import collect_image_paths, save_visualization
from dit_layout_bench.tracking import MLflowTracker


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _synchronize_cuda(device: str) -> None:
    import torch

    selected = torch.device(device)
    if selected.type == "cuda":
        torch.cuda.synchronize(selected)


def main(argv=None) -> None:
    parser = parser_for("inference")
    args = parser.parse_args(argv)
    config = validated_config(
        parser,
        args,
        require_data=False,
        require_resume=True,
        require_cuda=True,
    )
    try:
        image_paths = collect_image_paths(args.image)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    threshold = (
        args.score_threshold
        if args.score_threshold is not None
        else config.score_threshold()
    )
    visualization_dir = args.visualization_dir or config.output_dir / "inference"
    backend = get_backend(config.detector)
    backend.preflight()
    with MLflowTracker(config, "inference") as tracker:
        predictor = backend.build_predictor(config, score_threshold=threshold)
        predictions = []
        latencies = []
        for index, image_path in enumerate(image_paths, start=1):
            print(
                f"[{index}/{len(image_paths)}] {image_path.name}",
                file=sys.stderr,
            )
            # CUDA work is asynchronous. Synchronize around the predictor so
            # the end-to-end sample does not under-report kernel execution.
            _synchronize_cuda(config.device)
            started_at = time.perf_counter()
            image_predictions = predictor(image_path)
            _synchronize_cuda(config.device)
            latencies.append(time.perf_counter() - started_at)
            predictions.extend(image_predictions)
            if args.visualize:
                save_visualization(
                    image_path,
                    image_predictions,
                    visualization_dir / f"{image_path.name}.prediction.png",
                )
        total_latency = sum(latencies)
        tracker.log_metrics(
            {
                "images": len(image_paths),
                "predictions": len(predictions),
                "runtime/end_to_end_latency_p50_ms": _percentile(latencies, 0.50)
                * 1000,
                "runtime/end_to_end_latency_p95_ms": _percentile(latencies, 0.95)
                * 1000,
                "runtime/end_to_end_throughput_img_s": (
                    len(image_paths) / total_latency if total_latency else 0.0
                ),
            }
        )
    payload = json.dumps(predictions, indent=2, ensure_ascii=False)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(payload + "\n", encoding="utf-8")
        print(f"Predictions: {args.json_output}", file=sys.stderr)
    else:
        print(payload)
    if args.visualize:
        print(f"Visualizations: {visualization_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
