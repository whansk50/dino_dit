# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Train and eval functions used in main.py
"""
# Modified for DiTLayoutBench: explicit per-training-step metric callback.

import contextlib
import math
import os
import sys
import time
from typing import Iterable

from util.utils import slprint, to_device

import torch

import util.misc as utils
from datasets.coco_eval import CocoEvaluator
from datasets.panoptic_eval import PanopticEvaluator


def _forward_losses(model, criterion, samples, targets, device, args, *,
                    box_normalizer, dn_max_target_boxes):
    """Run one micro-batch forward and return its loss terms and weighted loss.

    ``box_normalizer`` and ``dn_max_target_boxes`` describe the global batch
    (see _accumulate_batch_gradients), so this micro-batch's loss is its exact
    share of the global batch loss. Denoising queries need the targets;
    without denoising the model sees images only, as in upstream DINO.
    """
    samples = samples.to(device, non_blocking=args.data_non_blocking)
    targets = [
        {key: value.to(device, non_blocking=args.data_non_blocking) for key, value in target.items()}
        for target in targets
    ]
    with torch.amp.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=bool(args.amp and device.type == "cuda"),
    ):
        if getattr(args, 'use_dn', False):
            outputs = model(samples, targets, dn_max_target_boxes=dn_max_target_boxes)
        else:
            outputs = model(samples)
        loss_dict = criterion(outputs, targets, box_normalizer=box_normalizer)
        weights = criterion.weight_dict
        loss = sum(value * weights[name] for name, value in loss_dict.items() if name in weights)
    return loss_dict, loss


def _backward(loss, loss_dict, scaler):
    """Stop on a non-finite loss, otherwise backpropagate it (AMP-scaled if enabled)."""
    loss_value = loss.detach().item()
    if not math.isfinite(loss_value):
        print(f"Loss is {loss_value}, stopping training")
        print(loss_dict)
        sys.exit(1)
    (scaler.scale(loss) if scaler is not None else loss).backward()


def _global_max_target_boxes(targets, device):
    """Return the largest per-image box count in the global batch.

    prepare_for_cdn derives the denoising layout from this count: the padded
    queries per image and the number of denoising groups. Padded queries
    attend inside their group, so the count changes the outputs. Taking the
    maximum over every DDP process gives all processes and micro-batches the
    layout of the global batch. The loss then stays the same however the
    global batch is split over GPUs and micro-batches.
    """
    count = torch.as_tensor(
        [max(len(target['labels']) for target in targets)], device=device,
    )
    if utils.is_dist_avail_and_initialized():
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX)
    return int(count.item())


def _gradient_sync_context(model, synchronize):
    """Return a context that lets DDP all-reduce gradients only when told to.

    DDP all-reduces gradients in every backward pass whose forward ran outside
    ``no_sync()``. Running all but the last micro-batch inside it keeps their
    gradients local and summed. The last backward then all-reduces the total
    once. Averaging over processes is linear, so the result equals reducing
    every micro-batch, with one all-reduce instead of one per micro-batch. A
    single-GPU run has no DDP wrapper and nothing to synchronize.
    """
    if synchronize or not isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return contextlib.nullcontext()
    return model.no_sync()


def _accumulate_batch_gradients(model, criterion, samples, targets, device, args, scaler):
    """Accumulate one optimizer step's gradients over equal micro-batches.

    This is the only training-step path: one micro-batch when
    ``gradient_accumulation_steps`` is 1. The loss denominator (boxes in the
    global batch) and the denoising layout are fixed for the global batch
    before the split. Every micro-batch loss is then a share of the global
    loss, and summing their gradients gives the gradient of one undivided
    global batch. Loss normalization and denoising layout therefore do not
    depend on how many GPUs or micro-batches the environment uses. Image
    padding does: each process pads to the largest image in its own batch.
    Returns the loss terms summed over micro-batches, with averaged
    diagnostics, for logging.
    """
    accumulation = getattr(args, 'gradient_accumulation_steps', 1)
    micro_batch_size = len(targets) // accumulation
    # Preserve the global batch's loss denominator, denoising layout and image masks.
    box_normalizer = criterion.box_loss_normalizer(targets, device)
    dn_max_target_boxes = (
        _global_max_target_boxes(targets, device)
        if getattr(args, 'use_dn', False) else None
    )
    totals = {}
    for start in range(0, len(targets), micro_batch_size):
        part = slice(start, start + micro_batch_size)
        is_last = start + micro_batch_size >= len(targets)
        mask = samples.mask[part] if samples.mask is not None else None
        # no_sync() must cover the forward as well: DDP decides at forward time.
        with _gradient_sync_context(model, synchronize=is_last):
            loss_dict, loss = _forward_losses(
                model, criterion, utils.NestedTensor(samples.tensors[part], mask),
                targets[part], device, args,
                box_normalizer=box_normalizer, dn_max_target_boxes=dn_max_target_boxes,
            )
            # Each loss already uses the global normalizer. Sum the gradients.
            _backward(loss, loss_dict, scaler)
        for name, value in loss_dict.items():
            totals[name] = totals.get(name, 0) + value.detach()
        del loss, loss_dict
    for name in totals:
        # These diagnostics are per-micro-batch averages, not additive losses.
        if name == 'class_error' or name.startswith('cardinality_error'):
            totals[name] /= accumulation
    return totals


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, 
                    wo_class_error=False, lr_scheduler=None, args=None, logger=None,
                    ema_m=None, scaler=None, step_callback=None, *,
                    start_batch=0, stop_batch=None, checkpoint_callback=None,
                    steps_per_epoch=None):
    if scaler is None:
        raise ValueError("train_one_epoch requires a persistent GradScaler")

    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    if steps_per_epoch is None:
        steps_per_epoch = len(data_loader)
    epoch_start_step = epoch * steps_per_epoch
    if stop_batch is None:
        stop_batch = steps_per_epoch
        if args.max_steps:
            stop_batch = max(start_batch, min(stop_batch, args.max_steps - epoch_start_step))
    processed_images = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    runtime_start = time.perf_counter()
    batches = metric_logger.log_every(
        data_loader, print_freq, header, logger=logger, start=start_batch, stop=stop_batch,
    )
    amp_scaler = scaler if args.amp else None
    for batch_index, (samples, targets) in enumerate(batches, start_batch):
        global_step = epoch_start_step + batch_index
        if epoch == 0 and args.warmup_iters > 0 and batch_index <= args.warmup_iters:
            alpha = batch_index / args.warmup_iters
            factor = args.warmup_factor * (1 - alpha) + alpha
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr'] * factor

        optimizer.zero_grad(set_to_none=True)
        processed_images += int(samples.tensors.shape[0])
        # Forward and backward of every micro-batch; gradients are ready below.
        loss_dict = _accumulate_batch_gradients(
            model, criterion, samples, targets, device, args, amp_scaler,
        )
        weight_dict = criterion.weight_dict

        should_sync_metrics = (
            batch_index % print_freq == 0
            or global_step % args.tracking_log_every_steps == 0
            or batch_index == stop_batch - 1
        )
        # Full loss synchronization is logging-only. Avoid putting this small,
        # latency-bound collective in front of every DDP backward pass.
        loss_dict_reduced = (
            utils.reduce_dict(loss_dict) if should_sync_metrics else loss_dict
        )
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if max_norm > 0:
            if amp_scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        if amp_scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if args.use_ema:
            if epoch >= args.ema_epoch:
                ema_m.update(model)

        if checkpoint_callback is not None:
            checkpoint_callback(epoch, global_step + 1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if step_callback is not None:
            step_metrics = {
                **{
                    key: float(value.item())
                    for key, value in loss_dict_reduced.items()
                },
                **{
                    f"{key}_scaled": float(value.item())
                    for key, value in loss_dict_reduced_scaled.items()
                },
                "loss": loss_value,
                "lr_detector": optimizer.param_groups[0]["lr"],
            }
            if len(optimizer.param_groups) > 1:
                step_metrics["lr_backbone"] = optimizer.param_groups[1]["lr"]
            step_callback(step_metrics, global_step)

        if args.debug and (batch_index - start_batch + 1) % 15 == 0:
            print("BREAK!"*5)
            break

    if stop_batch == steps_per_epoch and getattr(criterion, 'loss_weight_decay', False):
        criterion.loss_weight_decay(epoch=epoch)
    if stop_batch == steps_per_epoch and getattr(criterion, 'tuning_matching', False):
        criterion.tuning_matching(epoch)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    runtime_seconds = time.perf_counter() - runtime_start


    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    resstat = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}
    global_images = processed_images * utils.get_world_size()
    resstat.update({
        'runtime_seconds': runtime_seconds,
        'runtime_images': global_images,
        'throughput_img_s': global_images / runtime_seconds if runtime_seconds else 0.0,
        'peak_gpu_memory_mb': (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.type == "cuda" else 0.0
        ),
    })
    if getattr(criterion, 'loss_weight_decay', False):
        resstat.update({f'weight_{k}': v for k,v in criterion.weight_dict.items()})
    return resstat


@torch.no_grad()
def evaluate(model, criterion, postprocessors, data_loader, base_ds, device, output_dir, wo_class_error=False, args=None, logger=None):
    try:
        need_tgt_for_training = args.use_dn
    except:
        need_tgt_for_training = False

    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    useCats = True
    try:
        useCats = args.useCats
    except:
        useCats = True
    if not useCats:
        print("useCats: {} !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!".format(useCats))
    coco_evaluator = CocoEvaluator(base_ds, iou_types, useCats=useCats)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    panoptic_evaluator = None
    if 'panoptic' in postprocessors.keys():
        panoptic_evaluator = PanopticEvaluator(
            data_loader.dataset.ann_file,
            data_loader.dataset.ann_folder,
            output_dir=os.path.join(output_dir, "panoptic_eval"),
        )

    _cnt = 0
    output_state_dict = {} # for debug only
    for samples, targets in metric_logger.log_every(data_loader, 10, header, logger=logger):
        samples = samples.to(device, non_blocking=args.data_non_blocking)

        # targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        targets = [
            {
                key: to_device(value, device, args.data_non_blocking)
                for key, value in target.items()
            }
            for target in targets
        ]

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=bool(args.eval_amp and device.type == "cuda"),
        ):
            if need_tgt_for_training:
                outputs = model(samples, targets)
            else:
                outputs = model(samples)
            # outputs = model(samples)

            loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        # Exact global averages are synchronized once at epoch end; reduce
        # periodic display values only instead of every validation step.
        loss_dict_reduced = (
            utils.reduce_dict(loss_dict) if _cnt % 10 == 0 else loss_dict
        )
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
                             **loss_dict_reduced_scaled,
                             **loss_dict_reduced_unscaled)
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes)
        # [scores: [100], labels: [100], boxes: [100, 4]] x B
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)
        res = {target['image_id'].item(): output for target, output in zip(targets, results)}

        if coco_evaluator is not None:
            coco_evaluator.update(res)

        if panoptic_evaluator is not None:
            res_pano = postprocessors["panoptic"](outputs, target_sizes, orig_target_sizes)
            for i, target in enumerate(targets):
                image_id = target["image_id"].item()
                file_name = f"{image_id:012d}.png"
                res_pano[i]["image_id"] = image_id
                res_pano[i]["file_name"] = file_name

            panoptic_evaluator.update(res_pano)
        
        if args.save_results:
            # res_score = outputs['res_score']
            # res_label = outputs['res_label']
            # res_bbox = outputs['res_bbox']
            # res_idx = outputs['res_idx']


            for i, (tgt, res, outbbox) in enumerate(zip(targets, results, outputs['pred_boxes'])):
                """
                pred vars:
                    K: number of bbox pred
                    score: Tensor(K),
                    label: list(len: K),
                    bbox: Tensor(K, 4)
                    idx: list(len: K)
                tgt: dict.

                """
                # compare gt and res (after postprocess)
                gt_bbox = tgt['boxes']
                gt_label = tgt['labels']
                gt_info = torch.cat((gt_bbox, gt_label.unsqueeze(-1)), 1)
                
                # img_h, img_w = tgt['orig_size'].unbind()
                # scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=0)
                # _res_bbox = res['boxes'] / scale_fct
                _res_bbox = outbbox
                _res_prob = res['scores']
                _res_label = res['labels']
                res_info = torch.cat((_res_bbox, _res_prob.unsqueeze(-1), _res_label.unsqueeze(-1)), 1)
                # import ipdb;ipdb.set_trace()

                if 'gt_info' not in output_state_dict:
                    output_state_dict['gt_info'] = []
                output_state_dict['gt_info'].append(gt_info.cpu())

                if 'res_info' not in output_state_dict:
                    output_state_dict['res_info'] = []
                output_state_dict['res_info'].append(res_info.cpu())

            # # for debug only
            # import random
            # if random.random() > 0.7:
            #     print("Now let's break")
            #     break

        _cnt += 1
        if args.debug:
            if _cnt % 15 == 0:
                print("BREAK!"*5)
                break

    if args.save_results:
        import os.path as osp
        
        # output_state_dict['gt_info'] = torch.cat(output_state_dict['gt_info'])
        # output_state_dict['res_info'] = torch.cat(output_state_dict['res_info'])
        savepath = osp.join(args.output_dir, 'results-{}.pkl'.format(utils.get_rank()))
        print("Saving res to {}".format(savepath))
        torch.save(output_state_dict, savepath)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()
        
    panoptic_res = None
    if panoptic_evaluator is not None:
        panoptic_res = panoptic_evaluator.summarize()
    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}
    if coco_evaluator is not None:
        if 'bbox' in postprocessors.keys():
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in postprocessors.keys():
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()
    if panoptic_res is not None:
        stats['PQ_all'] = panoptic_res["All"]
        stats['PQ_th'] = panoptic_res["Things"]
        stats['PQ_st'] = panoptic_res["Stuff"]



    return stats, coco_evaluator


@torch.no_grad()
def test(model, criterion, postprocessors, data_loader, base_ds, device, output_dir, wo_class_error=False, args=None, logger=None):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    # if not wo_class_error:
    #     metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    # coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    panoptic_evaluator = None
    if 'panoptic' in postprocessors.keys():
        panoptic_evaluator = PanopticEvaluator(
            data_loader.dataset.ann_file,
            data_loader.dataset.ann_folder,
            output_dir=os.path.join(output_dir, "panoptic_eval"),
        )

    final_res = []
    for samples, targets in metric_logger.log_every(data_loader, 10, header, logger=logger):
        samples = samples.to(device)

        # targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        targets = [{k: to_device(v, device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        # loss_dict = criterion(outputs, targets)
        # weight_dict = criterion.weight_dict

        # # reduce losses over all GPUs for logging purposes
        # loss_dict_reduced = utils.reduce_dict(loss_dict)
        # loss_dict_reduced_scaled = {k: v * weight_dict[k]
        #                             for k, v in loss_dict_reduced.items() if k in weight_dict}
        # loss_dict_reduced_unscaled = {f'{k}_unscaled': v
        #                               for k, v in loss_dict_reduced.items()}
        # metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
        #                      **loss_dict_reduced_scaled,
        #                      **loss_dict_reduced_unscaled)
        # if 'class_error' in loss_dict_reduced:
        #     metric_logger.update(class_error=loss_dict_reduced['class_error'])

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes, not_to_xyxy=True)
        # [scores: [100], labels: [100], boxes: [100, 4]] x B
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)
        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        for image_id, outputs in res.items():
            _scores = outputs['scores'].tolist()
            _labels = outputs['labels'].tolist()
            _boxes = outputs['boxes'].tolist()
            for s, l, b in zip(_scores, _labels, _boxes):
                assert isinstance(l, int)
                itemdict = {
                        "image_id": int(image_id), 
                        "category_id": l, 
                        "bbox": b, 
                        "score": s,
                        }
                final_res.append(itemdict)

    if args.output_dir:
        import json
        with open(args.output_dir + f'/results{args.rank}.json', 'w') as f:
            json.dump(final_res, f)        

    return final_res
