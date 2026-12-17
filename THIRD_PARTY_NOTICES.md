# Third-party notices

| Component | Use | License / location |
|---|---|---|
| Microsoft UniLM / DiT | Architecture and checkpoint-compatible parameter names | MIT; preserve the upstream checkpoint/source notice |
| IDEA-Research DINO | Detector, training loop, deformable-attention CUDA extension | Apache-2.0; `src/dit_layout_bench/_vendor/dino/LICENSE` |
| Detectron2 | Cascade R-CNN detector | Apache-2.0 |
| PyTorch / torchvision | Tensor and image operations | BSD-style licenses |
| COCO API | Evaluation | BSD-2-Clause |
| MLflow | Experiment tracking | Apache-2.0 |

This notice is engineering documentation, not legal advice.

## DiT backbone and feature pyramid

`src/dit_layout_bench/models/dit.py` and `src/dit_layout_bench/models/pyramid.py`
were implemented with standard PyTorch operations from the published DiT/BEiT
architecture and the DiT checkpoint's parameter names and shapes. They do not
copy or import the MPViT-derived files in the upstream DiT detection code
(`unilm/dit/object_detection/ditod/`).

## Vendored DINO source

The IDEA-Research DINO source is kept in `src/dit_layout_bench/_vendor/dino/`
with its full Apache-2.0 license. The baseline for the list below is the
upstream snapshot added in this repository's initial commit (`fd8faaf`, path
`DINO/`). Files not listed here are unchanged except for line-ending
normalization.

### Removed from the upstream snapshot

Documentation, figures and launch helpers that this project does not use:
`README.md`, `.gitignore`, `figs/`, `requirements.txt`, `run_with_submitit.py`,
`tools/README.md`, and `models/dino/ops/make.sh` (the extension is built with
this project's `scripts/build_dino_ops.sh`).

### Modified files

| Purpose | Files | Changes |
|---|---|---|
| Project integration | `main.py`, `engine.py`, `models/dino/dino.py` | `main()` accepts an `integration` object that supplies the DiT backbone builder, PubLayNet dataset builder, optimizer parameter groups, and train-step, train-epoch and evaluation callbacks (used for MLflow). `build_dino()` accepts an external backbone builder. |
| Training loop | `main.py`, `engine.py` | Persistent AMP `GradScaler`, optional evaluation AMP, iteration-based warmup, optimizer-step budget (`max_steps`), configurable evaluation interval, optional fused AdamW, DDP `gradient_as_bucket_view` / `static_graph` options (`static_graph` is turned off when gradient accumulation is enabled: with it, PyTorch 2.14's reducer fails when the first iteration's backward runs inside `no_sync()`), non-blocking host-to-device copies. |
| Gradient accumulation | `engine.py`, `main.py`, `models/dino/dino.py`, `models/dino/dn_components.py` | Every training step runs through a single micro-batch path: the per-GPU batch is split into `gradient_accumulation_steps` equal micro-batches (one when the value is 1). Loss normalization (`box_loss_normalizer`, summed over all processes) and the denoising query layout (`max_target_boxes`, the largest per-image box count over all processes; upstream uses each process's own batch) are fixed for the global batch. The summed gradients therefore match one undivided global batch regardless of the GPU count or the number of micro-batches. Under DDP, all but the last micro-batch run inside `no_sync()`, so gradients are all-reduced once per optimizer step. |
| Checkpoint and resume | `main.py`, `util/misc.py`, `util/utils.py` | `recent.pth` is written only after a successful evaluation; optional `recent-step.pth` is written every `save_every_steps` steps counted from the start of each epoch and at every epoch end (after evaluation, with the same content as `recent.pth`), so it always holds the newest state. Both store the global step, so training can resume mid-epoch, and the best evaluation values (`BestMetricHolder.state_dict()` / `load_state_dict()`), which are restored on resume. The training sampler is always a seeded `DistributedSampler` (one replica on a single GPU, replacing upstream's `RandomSampler`) wrapped in a batch sampler that skips completed batches on resume. A mid-epoch resume requires the same seed, global batch size and steps per epoch; the GPU count, per-GPU batch size and accumulation may change. `best_regular.pth` / `best_ema.pth` store only the model weights, epoch and args (upstream also stored optimizer and LR scheduler states), because training never resumes from them. All checkpoint writes are atomic (temporary file, then replace). The upstream implicit resume from `output_dir/checkpoint.pth` and the per-epoch `checkpoint{epoch}.pth` copies were removed. Checkpoints are loaded with `safe_torch_load`. `MetricLogger.log_every` accepts start/stop batch indices. |
| Distributed runtime | `util/misc.py`, `datasets/data_util.py` | `init_distributed_mode` uses the rank and world size passed by this project's launcher instead of `torch.distributed.launch` / SLURM environment variables. Device selection uses `dit_layout_bench.runtime`. Rank-zero checks use the global rank. `NestedTensor` supports `pin_memory()` and non-blocking `to()`. |
| Device-agnostic tensors | `models/dino/dino.py`, `models/dino/dn_components.py` | Hard-coded `.cuda()` / `'cuda'` tensors were replaced with tensors on the targets' device. |
| PyTorch and dependency compatibility | `models/dino/deformable_transformer.py`, `models/dino/transformer_deformable.py`, `models/dino/utils.py`, `models/dino/swin_transformer.py`, `models/dino/ops/modules/ms_deform_attn.py`, `util/box_ops.py`, `util/slconfig.py`, `util/utils.py` | `torch.meshgrid(..., indexing="ij")`; escaped backslashes in docstrings; YAPF 0.43 removed `FormatCode(verify=...)`; list-valued `--options` values are parsed with `ast.literal_eval`; `to_device()` supports `non_blocking`. |
| Deformable-attention extension | `models/dino/ops/functions/ms_deform_attn_func.py`, `models/dino/ops/src/ms_deform_attn.h`, `models/dino/ops/src/cuda/ms_deform_attn_cuda.cu` | Imports the package-local extension first, with a fallback to a system-wide upstream build; passes a contiguous `grad_output` to the backward kernel; replaces the removed `tensor.type().is_cuda()` / `tensor.type()` APIs with `is_cuda()` / `scalar_type()`. |
