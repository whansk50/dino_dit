from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from dit_layout_bench.arguments import build_config, parser_for
from dit_layout_bench.backends.dino import _load_dino_main, _runner_arguments
from dit_layout_bench.checkpoint import safe_torch_load


class TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.pyramid = nn.Module()
        self.pyramid.projections = nn.ModuleList([nn.Conv2d(1, 32, 1)])

    def forward(self, samples, targets=None):
        return self.pyramid.projections[0](samples.tensors)


class TinyCriterion(nn.Module):
    weight_dict = {"loss_mse": 1.0}

    def forward(self, outputs, targets):
        return {"loss_mse": outputs.square().mean()}


class DinoIterationResumeTests(unittest.TestCase):
    def test_interrupted_training_resumes_at_the_next_step_and_lr(self):
        runner = _load_dino_main()
        dataset = [(torch.ones(1, 2, 2), {}) for _ in range(5)]
        validation = ({"coco_eval_bbox": [0.0]}, SimpleNamespace(coco_eval={}))
        parser = parser_for("train")
        with TemporaryDirectory() as directory:
            weights = Path(directory) / "weights"
            flags = [
                "--device", "cpu", "--no-amp", "--batch-size", "1", "--epochs", "2",
                "--num-workers", "0", "--output-dir", directory, "--weights-dir", str(weights),
            ]
            options = [
                "--options", 'paths.pretrained=""', "dit.pyramid_channels=32",
                "dino.dn_number=0", "dino.lr_drop_epochs=[1]",
                "training.detector_lr=0.01", "training.warmup_iters=4",
                "training.warmup_factor=0.2", "training.save_every_steps=2",
                "training.pin_memory=false",
            ]

            def build_model(*args, **kwargs):
                return TinyDetector(), TinyCriterion(), {}

            def run_training(run_flags, on_step):
                config = build_config(parser.parse_args(run_flags + options), require_data=False)
                args = runner.get_args_parser().parse_args(_runner_arguments(config))
                integration = SimpleNamespace(
                    build_dataset=lambda **_: dataset,
                    build_parameter_groups=lambda args, model: model.parameters(),
                    on_train_step=on_step,
                )
                with (
                    patch.object(runner, "setup_logger", return_value=Mock()),
                    patch.object(runner, "build_model_main", side_effect=build_model),
                    patch.object(runner, "get_coco_api_from_dataset", return_value=None),
                    patch.object(runner, "evaluate", return_value=validation),
                ):
                    runner.main(args, integration)

            def interrupt_after_checkpoint(metrics, step):
                if step == 1:
                    raise RuntimeError("simulated interruption")

            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                run_training(flags, interrupt_after_checkpoint)
            self.assertFalse((weights / "recent.pth").exists())
            checkpoint = safe_torch_load(weights / "recent-step.pth")
            self.assertEqual(checkpoint["resume_iteration"], 2)

            resumed_steps = []
            run_training(
                flags + ["--resume-step", "--max-steps", "7"],
                lambda metrics, step: resumed_steps.append((step, metrics["lr_detector"])),
            )
            self.assertEqual([step for step, _ in resumed_steps], [2, 3, 4, 5, 6])
            expected_rates = [0.006, 0.008, 0.01, 0.001, 0.001]
            for (_, lr), expected_lr in zip(resumed_steps, expected_rates):
                self.assertAlmostEqual(lr, expected_lr)
            checkpoint = safe_torch_load(weights / "recent.pth")
            self.assertEqual(checkpoint["resume_iteration"], 7)
            optimizer_state = checkpoint["optimizer"]["state"]
            optimizer_steps = {int(state["step"].item()) for state in optimizer_state.values()}
            self.assertEqual(optimizer_steps, {7})

    def test_legacy_epoch_checkpoint_and_mid_epoch_geometry(self):
        runner = _load_dino_main()
        args = SimpleNamespace(batch_size=1, world_size=1)
        self.assertEqual(runner._resume_position({"epoch": 2}, args, 5), (3, 0))
        checkpoint = {"resume_iteration": 3, "steps_per_epoch": 5, "args": args}
        self.assertEqual(runner._resume_position(checkpoint, args, 5), (0, 3))
        with self.assertRaisesRegex(ValueError, "same steps per epoch"):
            runner._resume_position(checkpoint, args, 4)


if __name__ == "__main__":
    unittest.main()
