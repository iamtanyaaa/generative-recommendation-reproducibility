"""Prerequisite training produces a separate, fresh recommendation stage."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from test_temporal_training import fixture, tiny_profile

from benchmark.preparation import prepare_epic
from benchmark.trainer import seed_everything
from benchmark.training_data import TrainingData


class AdapterPreparationTests(unittest.TestCase):
    def test_epic_preparation_trains_backbone_and_freezes_it_for_adapter(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            fixture(data)
            (data / "manifest.json").write_text("{}")
            profile = tiny_profile("epic")
            profile["source_settings"] = yaml.safe_load(Path(profile["source_config"]).read_text())
            for stage in profile["stages"].values():
                stage.update(effective_passes=1, max_updates=1)
            training = TrainingData(data, 3, dense=False)
            seed_everything(17)
            codes = torch.randint(0, 256, (32, profile["parameters"]["sid_positions"]))
            runtime = {
                "micro_batch_cap": 1,
                "warmup_ratio": 0.05,
                "validation_every_updates": 1,
                "patience_validations": 2,
                "max_grad_norm": 1.0,
            }
            adapter = prepare_epic(
                profile, training, data, root / "run", runtime, 17, "cpu", codes, {}
            )
            report = json.loads((root / "run/backbone/metrics.json").read_text())
            self.assertEqual(report["updates"], 1)
            self.assertIsNone(report["test"])
            self.assertEqual(adapter.stage, "adapter")
            self.assertFalse(any(p.requires_grad for p in adapter.backbone.parameters()))
            self.assertTrue(any(p.requires_grad for p in adapter.model.parameters()))
            self.assertFalse((root / "run/final.pt").exists())
