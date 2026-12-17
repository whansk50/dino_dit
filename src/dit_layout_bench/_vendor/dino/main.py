# Copyright (c) 2022 IDEA. All Rights Reserved.
# ------------------------------------------------------------------------
import argparse
import datetime
import json
import random
import time
from itertools import islice
from pathlib import Path
import os, sys
import numpy as np

import torch
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

from util.get_param_dicts import get_param_dict
from util.logger import setup_logger
from util.slconfig import DictAction, SLConfig
from util.utils import ModelEma, BestMetricHolder
import util.misc as utils

import datasets
from datasets import build_dataset, get_coco_api_from_dataset
from engine import evaluate, train_one_epoch, test
from dit_layout_bench.checkpoint import (
    safe_torch_load,
    validate_reduced_pyramid_checkpoint,
)
from dit_layout_bench.paths import RECENT_CHECKPOINT_NAME, STEP_CHECKPOINT_NAME



def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--config_file', '-c', type=str, required=True)
    parser.add_argument('--options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file.')

    # dataset parameters
    parser.add_argument('--dataset_file', default='coco')
    parser.add_argument('--coco_path', type=str, default='/comp_robot/cv_public_dataset/COCO2017/')
    parser.add_argument('--coco_panoptic_path', type=str)
    parser.add_argument('--remove_difficult', action='store_true')
    parser.add_argument('--fix_size', action='store_true')

    # training parameters
    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--note', default='',
                        help='add some notes to the experiment')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--pretrain_model_path', help='load from other checkpoint')
    parser.add_argument('--finetune_ignore', type=str, nargs='+')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--find_unused_params', action='store_true')

    parser.add_argument('--save_results', action='store_true')
    parser.add_argument('--save_log', action='store_true')

    parser.add_argument('--amp', action='store_true',
                        help="Train with mixed precision")
    
    return parser


def build_model_main(args, *, backbone_builder=None):
    if args.modelname != 'dino':
        raise ValueError('Unsupported model: {}'.format(args.modelname))
    from models.dino.dino import build_dino

    return build_dino(args, backbone_builder=backbone_builder)


class _ResumableBatchSampler(BatchSampler):
    """Skip completed logical batches in the sampler, before loading images."""

    start_batch = 0

    def __iter__(self):
        return islice(super().__iter__(), self.start_batch, None)

    def __len__(self):
        return super().__len__() - self.start_batch


def _global_batch_size(args):
    """Images per optimizer step summed over every DDP process."""
    return args.batch_size * args.world_size


def _resume_position(checkpoint, args, steps_per_epoch):
    """Return the (epoch, batch) at which a resumed run continues.

    A checkpoint without ``resume_iteration`` was written at an epoch end and
    resumes at the next epoch. A mid-epoch checkpoint resumes at the batch
    after the last completed step, which is exact only if this run draws the
    same images for every step. The training sampler orders an epoch by
    ``seed + epoch`` alone, and ``DistributedSampler`` hands process ``r`` the
    indices ``r, r + W, r + 2W, ...``. The W processes' k-th batches therefore
    form one contiguous slice of G images, G = per-GPU batch x W. Hence the
    step contents are unchanged when the GPU count, the per-GPU batch or the
    gradient accumulation change, provided the seed, the global batch G and
    the steps per epoch (which DistributedSampler padding can alter) stay the
    same. These three are required; everything else may differ.
    """
    if 'resume_iteration' not in checkpoint:
        return checkpoint['epoch'] + 1, 0

    saved_steps = checkpoint['steps_per_epoch']
    epoch, batch = divmod(checkpoint['resume_iteration'], saved_steps)
    if not batch:
        return epoch, 0

    saved_args = checkpoint['args']
    if (saved_steps, _global_batch_size(saved_args)) != (
        steps_per_epoch, _global_batch_size(args),
    ):
        raise ValueError(
            'Mid-epoch DINO resume requires the same steps per epoch and global '
            'batch size (per-GPU batch x GPU count). Resume at an epoch boundary '
            'to change them.'
        )
    if saved_args.seed != args.seed:
        raise ValueError(
            'Mid-epoch DINO resume requires the original seed, which fixes the '
            'sample order of the interrupted epoch.'
        )
    return epoch, batch


def _distributed_data_parallel(model, args, device_ids):
    """Wrap the model in DDP with the configured options.

    Gradient accumulation runs every micro-batch but the last inside
    ``no_sync()`` (engine._gradient_sync_context). With ``static_graph=True``
    the reducer records the graph during the first iteration and asserts when
    that backward runs inside ``no_sync()``. This was observed with PyTorch 2.14
    ("expect_autograd_hooks_ INTERNAL ASSERT FAILED"). static_graph is
    therefore used only without accumulation. It is not needed for activation
    checkpointing here, because the DiT encoder uses non-reentrant
    checkpoints, which DDP supports without it. Without accumulation the
    configured value is kept.
    """
    accumulates = getattr(args, 'gradient_accumulation_steps', 1) > 1
    return torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=device_ids,
        find_unused_parameters=args.find_unused_params,
        gradient_as_bucket_view=args.ddp_gradient_as_bucket_view,
        static_graph=bool(args.ddp_static_graph and not accumulates),
    )


def _save_training_checkpoint(weights, path):
    temporary_path = path.with_suffix('.pth.tmp')
    try:
        torch.save(weights, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main(args, integration=None):
    utils.init_distributed_mode(args)
    # load cfg file and update the args
    print("Loading config file from {}".format(args.config_file))
    time.sleep(args.rank * 0.02)
    cfg = SLConfig.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    if args.rank == 0:
        save_cfg_path = os.path.join(args.output_dir, "config_cfg.py")
        cfg.dump(save_cfg_path)
        save_json_path = os.path.join(args.output_dir, "config_args_raw.json")
        with open(save_json_path, 'w') as f:
            json.dump(vars(args), f, indent=2)
    cfg_dict = cfg._cfg_dict.to_dict()
    args_vars = vars(args)
    for k,v in cfg_dict.items():
        if k not in args_vars:
            setattr(args, k, v)
        else:
            raise ValueError("Key {} can used by args only".format(k))

    # update some new args temporally
    if not getattr(args, 'use_ema', None):
        args.use_ema = False
    if not getattr(args, 'debug', None):
        args.debug = False

    # setup logger
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger(output=os.path.join(args.output_dir, 'info.txt'), distributed_rank=args.rank, color=False, name="detr")
    logger.info("git:\n  {}\n".format(utils.get_sha()))
    logger.info("Command: "+' '.join(sys.argv))
    if args.rank == 0:
        save_json_path = os.path.join(args.output_dir, "config_args_all.json")
        with open(save_json_path, 'w') as f:
            json.dump(vars(args), f, indent=2)
        logger.info("Full config saved to {}".format(save_json_path))
    logger.info('world size: {}'.format(args.world_size))
    logger.info('rank: {}'.format(args.rank))
    logger.info("args: " + str(args) + '\n')


    if args.frozen_weights is not None:
        assert args.masks, "Frozen training is meant for segmentation only"
    print(args)

    device = torch.device(args.device)
    accumulation = getattr(args, 'gradient_accumulation_steps', 1)
    if accumulation < 1 or args.batch_size % accumulation:
        raise ValueError(
            f'DINO per-GPU batch size ({args.batch_size}) must be divisible by '
            f'dino.gradient_accumulation_steps ({accumulation}).'
        )

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # build model
    model, criterion, postprocessors = build_model_main(
        args, backbone_builder=getattr(integration, 'build_backbone', None)
    )
    wo_class_error = False
    model.to(device)

    # ema
    if args.use_ema:
        ema_m = ModelEma(model, args.ema_decay)
    else:
        ema_m = None

    model_without_ddp = model
    if args.distributed:
        model = _distributed_data_parallel(model, args, device_ids=[args.gpu])
        logger.info('DDP static_graph: {}'.format(model.static_graph))
        model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('number of params:'+str(n_parameters))
    logger.info("params:\n"+json.dumps({n: p.numel() for n, p in model.named_parameters() if p.requires_grad}, indent=2))

    parameter_group_builder = getattr(
        integration, 'build_parameter_groups', get_param_dict
    )
    param_dicts = parameter_group_builder(args, model_without_ddp)

    optimizer_class = {
        'adam': torch.optim.Adam,
        'adamw': torch.optim.AdamW,
    }[args.optimizer]
    fused_optimizer = bool(args.fused_optimizer and device.type == 'cuda')
    optimizer = optimizer_class(
        param_dicts,
        lr=args.lr,
        betas=tuple(args.adam_betas),
        weight_decay=args.weight_decay,
        fused=fused_optimizer,
    )
    logger.info('fused optimizer: {}'.format(fused_optimizer))

    # AMP precision is deliberately fixed to FP16 until the deformable
    # attention CUDA operator has an explicitly validated BF16 path.
    scaler = torch.amp.GradScaler(
        'cuda', enabled=bool(args.amp and device.type == 'cuda')
    )
    

    dataset_builder = getattr(integration, 'build_dataset', build_dataset)
    dataset_train = dataset_builder(image_set='train', args=args)
    dataset_val = dataset_builder(image_set='val', args=args)

    # The training order is a function of seed + epoch on every topology, so a
    # mid-epoch resume can rebuild it and skip the completed batches (see
    # _resume_position). On one GPU a one-replica DistributedSampler gives the
    # same shuffled permutation as the multi-GPU sampler, without a process group.
    if args.distributed:
        sampler_train = DistributedSampler(dataset_train, seed=args.seed)
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
    else:
        sampler_train = DistributedSampler(
            dataset_train, num_replicas=1, rank=0, seed=args.seed,
        )
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    batch_sampler_train = _ResumableBatchSampler(
        sampler_train, args.batch_size, drop_last=True,
    )

    loader_options = {
        'collate_fn': utils.collate_fn,
        'num_workers': args.num_workers,
        'pin_memory': args.data_pin_memory,
    }
    if args.num_workers > 0:
        loader_options['prefetch_factor'] = args.data_prefetch_factor
    train_loader_options = dict(loader_options)
    if args.num_workers > 0:
        train_loader_options['persistent_workers'] = args.data_persistent_workers
    data_loader_train = DataLoader(
        dataset_train,
        batch_sampler=batch_sampler_train,
        **train_loader_options,
    )
    # Do not retain a second pool of workers beside the persistent training
    # pool: every process already holds the large COCO annotation object.
    data_loader_val = DataLoader(
        dataset_val,
        1,
        sampler=sampler_val,
        drop_last=False,
        **loader_options,
    )

    # Warmup is iteration-based and completes within the first epoch so the
    # epoch-based scheduler retains its expected state and resume semantics.
    steps_per_epoch = len(data_loader_train)
    args.warmup_iters = min(args.warmup_iters, max(0, steps_per_epoch - 1))
    # Refuse a silently truncated "exact" step budget. Epochs are the capacity;
    # max_steps is the actual stopping point when it is non-zero.
    epoch_step_capacity = args.epochs * steps_per_epoch
    step_budget = args.max_steps or epoch_step_capacity
    if args.max_steps > epoch_step_capacity:
        raise ValueError(
            f"max_steps={args.max_steps} exceeds the configured epoch capacity "
            f"of {epoch_step_capacity} optimizer steps"
        )

    if args.scheduler == 'multistep':
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_drop_list)
    else:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)


    if args.dataset_file == "coco_panoptic":
        # We also evaluate AP during panoptic training, on original coco DS
        coco_val = datasets.coco.build("val", args)
        base_ds = get_coco_api_from_dataset(coco_val)
    else:
        base_ds = get_coco_api_from_dataset(dataset_val)

    if args.frozen_weights is not None:
        checkpoint = safe_torch_load(args.frozen_weights)
        model_without_ddp.detr.load_state_dict(checkpoint['model'])

    output_dir = Path(args.output_dir)
    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    start_batch = 0
    resume_best_metric = None
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = safe_torch_load(args.resume)
        validate_reduced_pyramid_checkpoint(
            checkpoint, expected_channels=args.dit_pyramid_channels
        )
        model_without_ddp.load_state_dict(checkpoint['model'])
        if args.use_ema:
            if 'ema_model' in checkpoint:
                ema_m.module.load_state_dict(utils.clean_state_dict(checkpoint['ema_model']))
            else:
                del ema_m
                ema_m = ModelEma(model, args.ema_decay)                

        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            if 'scaler' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler'])
            args.start_epoch, start_batch = _resume_position(checkpoint, args, steps_per_epoch)
            # Checkpoints written before best-value tracking start from the initial value.
            resume_best_metric = checkpoint.get('best_metric')
            logger.info('Resuming at epoch %d, batch %d', args.start_epoch, start_batch)

    if (not args.resume) and args.pretrain_model_path:
        checkpoint = safe_torch_load(args.pretrain_model_path)['model']
        from collections import OrderedDict
        _ignorekeywordlist = args.finetune_ignore if args.finetune_ignore else []
        ignorelist = []

        def check_keep(keyname, ignorekeywordlist):
            for keyword in ignorekeywordlist:
                if keyword in keyname:
                    ignorelist.append(keyname)
                    return False
            return True

        logger.info("Ignore keys: {}".format(json.dumps(ignorelist, indent=2)))
        _tmp_st = OrderedDict({k:v for k, v in utils.clean_state_dict(checkpoint).items() if check_keep(k, _ignorekeywordlist)})

        _load_output = model_without_ddp.load_state_dict(_tmp_st, strict=False)
        logger.info(str(_load_output))

        if args.use_ema:
            if 'ema_model' in checkpoint:
                ema_m.module.load_state_dict(utils.clean_state_dict(checkpoint['ema_model']))
            else:
                del ema_m
                ema_m = ModelEma(model, args.ema_decay)        


    if args.eval:
        os.environ['EVAL_FLAG'] = 'TRUE'
        # Expose the checkpoint epoch to the scoped MLflow adapter. Checkpoint
        # epochs are zero-based while MLflow charts use human-facing epoch numbers.
        args._tracking_eval_epoch = checkpoint.get('epoch', -1) + 1 if args.resume else 0
        args._tracking_eval_prefix = 'eval'
        test_stats, coco_evaluator = evaluate(model, criterion, postprocessors,
                                              data_loader_val, base_ds, device, args.output_dir, wo_class_error=wo_class_error, args=args)
        evaluation_callback = getattr(integration, 'on_evaluation', None)
        if evaluation_callback is not None:
            evaluation_callback(test_stats, coco_evaluator, args)
        if args.output_dir:
            utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, output_dir / "eval.pth")

        log_stats = {**{f'test_{k}': v for k, v in test_stats.items()} }
        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

        return

    print("Start training")
    start_time = time.time()
    best_map_holder = BestMetricHolder(use_ema=args.use_ema)
    if resume_best_metric is not None:
        # A resumed run continues the same training, so best_*.pth is only
        # replaced by a result better than every earlier evaluation.
        best_map_holder.load_state_dict(resume_best_metric)

    def save_recent_checkpoint(name, epoch, next_iteration):
        """Write recent.pth or recent-step.pth, the only files training resumes from.

        Each holds everything the resume path above reads back: model (and
        EMA) weights, optimizer, LR scheduler and AMP scaler states, the
        completed epoch, the global step to continue from with the steps per
        epoch that locate it, the best evaluation values, and the args whose
        seed and batch geometry _resume_position checks.
        """
        weights = {
            'model': model_without_ddp.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'epoch': epoch,
            'resume_iteration': next_iteration,
            'steps_per_epoch': steps_per_epoch,
            'best_metric': best_map_holder.state_dict(),
            'args': args,
        }
        if args.use_ema:
            weights['ema_model'] = ema_m.module.state_dict()
        _save_training_checkpoint(weights, weights_dir / name)

    def save_best_checkpoint(name, model_state, epoch):
        """Write best_regular.pth or best_ema.pth, the weights of a best evaluation.

        Best files are read for their model weights only (prediction); a run
        never resumes from them. Optimizer, scheduler and scaler states are
        therefore left out: under AdamW they are twice the parameter count, so
        a best file is about a third of a training checkpoint. The epoch and
        args record which training produced the weights.
        """
        _save_training_checkpoint(
            {'model': model_state, 'epoch': epoch, 'args': args},
            weights_dir / name,
        )

    save_every_steps = getattr(args, 'save_every_steps', 0)

    def checkpoint_step(epoch, next_iteration):
        # The save interval restarts at every epoch; resume_iteration stays global.
        epoch_step = next_iteration - epoch * steps_per_epoch
        # The end-of-epoch state is saved below, after the scheduler step and evaluation.
        if epoch_step % save_every_steps == 0 and epoch_step < steps_per_epoch:
            save_recent_checkpoint(STEP_CHECKPOINT_NAME, epoch, next_iteration)

    save_periodically = save_every_steps > 0 and utils.is_main_process()
    checkpoint_callback = checkpoint_step if save_periodically else None
    for epoch in range(args.start_epoch, args.epochs):
        epoch_start_step = epoch * steps_per_epoch
        stop_batch = min(steps_per_epoch, step_budget - epoch_start_step)
        if stop_batch <= start_batch:
            break
        epoch_start_time = time.time()
        sampler_train.set_epoch(epoch)
        # Completed batches are skipped in the sampler, before images load.
        batch_sampler_train.start_batch = start_batch
        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, wo_class_error=wo_class_error,
            lr_scheduler=lr_scheduler, args=args,
            logger=(logger if args.save_log else None), ema_m=ema_m,
            scaler=scaler,
            step_callback=getattr(integration, 'on_train_step', None),
            start_batch=start_batch, stop_batch=stop_batch,
            checkpoint_callback=checkpoint_callback, steps_per_epoch=steps_per_epoch)
        completed_steps = epoch_start_step + stop_batch
        start_batch = 0
        reached_step_budget = bool(
            args.max_steps and completed_steps >= args.max_steps
        )
        train_epoch_callback = getattr(integration, 'on_train_epoch', None)
        if train_epoch_callback is not None:
            train_epoch_callback(train_stats, epoch + 1)
        if stop_batch == steps_per_epoch:
            lr_scheduler.step()
                
        should_evaluate = (
            (epoch + 1) % args.evaluate_every_epochs == 0
            or epoch + 1 == args.epochs
            or reached_step_budget
        )
        test_stats = {}
        coco_evaluator = None
        if should_evaluate:
            # The adapter reads this value and records evaluation curves by epoch.
            args._tracking_eval_epoch = epoch + 1
            args._tracking_eval_prefix = 'eval'
            test_stats, coco_evaluator = evaluate(
                model, criterion, postprocessors, data_loader_val, base_ds, device, args.output_dir,
                wo_class_error=wo_class_error, args=args, logger=(logger if args.save_log else None)
            )
            evaluation_callback = getattr(integration, 'on_evaluation', None)
            if evaluation_callback is not None:
                evaluation_callback(test_stats, coco_evaluator, args)
            map_regular = test_stats['coco_eval_bbox'][0]
            _isbest = best_map_holder.update(map_regular, epoch, is_ema=False)
            if _isbest and utils.is_main_process():
                save_best_checkpoint(
                    'best_regular.pth', model_without_ddp.state_dict(), epoch,
                )
        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            **{f'test_{k}': v for k, v in test_stats.items()},
        }

        # eval ema
        if args.use_ema and should_evaluate:
            args._tracking_eval_prefix = 'eval_ema'
            ema_test_stats, ema_coco_evaluator = evaluate(
                ema_m.module, criterion, postprocessors, data_loader_val, base_ds, device, args.output_dir,
                wo_class_error=wo_class_error, args=args, logger=(logger if args.save_log else None)
            )
            evaluation_callback = getattr(integration, 'on_evaluation', None)
            if evaluation_callback is not None:
                evaluation_callback(ema_test_stats, ema_coco_evaluator, args)
            log_stats.update({f'ema_test_{k}': v for k,v in ema_test_stats.items()})
            map_ema = ema_test_stats['coco_eval_bbox'][0]
            _isbest = best_map_holder.update(map_ema, epoch, is_ema=True)
            if _isbest and utils.is_main_process():
                save_best_checkpoint('best_ema.pth', ema_m.module.state_dict(), epoch)
        if should_evaluate and utils.is_main_process():
            save_recent_checkpoint(RECENT_CHECKPOINT_NAME, epoch, completed_steps)
        if save_periodically:
            # recent-step.pth always holds the newest training state, so it is
            # refreshed at every epoch end too. Saved after evaluation, it then
            # matches recent.pth, best evaluation values included.
            save_recent_checkpoint(STEP_CHECKPOINT_NAME, epoch, completed_steps)

        log_stats.update(best_map_holder.summary())

        ep_paras = {
                'epoch': epoch,
                'n_parameters': n_parameters
            }
        log_stats.update(ep_paras)
        try:
            log_stats.update({'now_time': str(datetime.datetime.now())})
        except:
            pass
        
        epoch_time = time.time() - epoch_start_time
        epoch_time_str = str(datetime.timedelta(seconds=int(epoch_time)))
        log_stats['epoch_time'] = epoch_time_str

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

            # for evaluation logs
            if coco_evaluator is not None:
                (output_dir / 'eval').mkdir(exist_ok=True)
                if "bbox" in coco_evaluator.coco_eval:
                    filenames = ['latest.pth']
                    if epoch % 50 == 0:
                        filenames.append(f'{epoch:03}.pth')
                    for name in filenames:
                        torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                   output_dir / "eval" / name)
        if reached_step_budget:
            break
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    # remove the copied files.
    copyfilelist = vars(args).get('copyfilelist')
    if copyfilelist and args.rank == 0:
        from datasets.data_util import remove
        for filename in copyfilelist:
            print("Removing: {}".format(filename))
            remove(filename)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('DETR training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
