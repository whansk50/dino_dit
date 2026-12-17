"""Train a PubLayNet layout detector from a YAML configuration."""

from __future__ import annotations

from dataclasses import replace
import sys

from dit_layout_bench.backends import get_backend
from dit_layout_bench.arguments import parser_for, validated_config
from dit_layout_bench.config import RunConfig, per_process_batch_size
from dit_layout_bench.launcher import (
    LocalLaunch,
    parse_cuda_devices,
    validate_cuda_devices,
)
from dit_layout_bench.runtime import distributed_session
from dit_layout_bench.settings_validation import validate_per_process_batch
from dit_layout_bench.tracking import MLflowTracker


def _train(config: RunConfig, *, rank: int, world_size: int, init_method=None) -> None:
    with distributed_session(
        config.device,
        rank=rank,
        world_size=world_size,
        init_method=init_method,
    ):
        backend = get_backend(config.detector)
        backend.preflight()
        with MLflowTracker(config, "train"):
            backend.train(config)


def _distributed_worker(
    rank: int, launch: LocalLaunch, config: RunConfig
) -> None:
    worker_config = replace(config, device=f"cuda:{launch.devices[rank]}")
    _train(
        worker_config,
        rank=rank,
        world_size=launch.world_size,
        init_method=launch.init_method,
    )


def _launch_distributed(devices: tuple[int, ...], config: RunConfig) -> None:
    LocalLaunch.create(devices).spawn(_distributed_worker, config)


def main(argv=None) -> None:
    """Validate the run, then train on one GPU or launch one DDP process per GPU.

    Every check that depends on the selected GPUs runs here, in the parent
    process, so a bad configuration fails before any worker is spawned.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = parser_for("train")
    args = parser.parse_args(argv)
    devices = None
    if args.devices is not None:
        try:
            devices = parse_cuda_devices(args.devices)
        except ValueError as error:
            parser.error(str(error))
    distributed = devices is not None and len(devices) > 1
    if devices is not None:
        try:
            validate_cuda_devices(devices)
        except RuntimeError as error:
            parser.error(str(error))
    if devices is not None and len(devices) == 1:
        args.device = f"cuda:{devices[0]}"
    config = validated_config(
        parser,
        args,
        require_data=True,
        require_pretrained=True,
        require_cuda=True,
    )
    if distributed and config.device != "cuda":
        parser.error("multi-GPU training requires run.device=cuda")
    # Batch geometry depends on the GPU count, so it is checked here, once,
    # before any training process starts. One GPU is world size 1.
    world_size = len(devices) if distributed else 1
    try:
        process_batch = per_process_batch_size(config.batch_size, world_size)
        validate_per_process_batch(
            config.detector, config.detector_settings, process_batch
        )
    except ValueError as error:
        parser.error(str(error))
    if distributed:
        _launch_distributed(devices, config)
        return
    _train(config, rank=0, world_size=1)


if __name__ == "__main__":
    main()
