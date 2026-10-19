"""Interrupted optimizer/sampler/RNG recovery agrees with an uninterrupted native run."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_temporal_training import fixture, tiny_profile

from benchmark.adapters.esasrec import ESASAdapter
from benchmark.trainer import fit, seed_everything
from benchmark.training_data import TrainingData


class TrainingResumeTests(unittest.TestCase):
    def test_resume_matches_dropout_negatives_and_epoch_order(self):
        self.check_resume()

    def test_resume_repeats_interrupted_validation(self):
        self.check_resume(validation=True)

    def check_resume(self, validation=False):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            fixture(data)
            profile = tiny_profile("esasrec")
            profile["parameters"]["dropout"] = 0.2
            profile["budget"] = {"effective_passes": 4, "max_updates": 30}
            runtime = dict(
                micro_batch_cap=1,
                warmup_ratio=0.1,
                validation_every_updates=5,
                validations_per_pass=1,
                min_passes_before_stopping=0,
                patience_validations=20,
                max_grad_norm=1.0,
            )

            def adapter():
                seed_everything(2024)
                return ESASAdapter(profile, TrainingData(data, 3, dense=True), "cpu")

            with patch.dict(os.environ, {"BENCHMARK_CHECKPOINT_SECONDS": "0"}):
                continuous = root / "continuous"
                expected = fit(adapter(), data, continuous, runtime, 2024)
                interrupted = root / "interrupted"
                a = adapter()
                objective = a.objective

                def fail(rows, update, total):
                    if update == 13:
                        raise RuntimeError("simulated eviction")
                    return objective(rows, update, total)

                if validation:
                    with patch(
                        "benchmark.trainer.score", side_effect=RuntimeError("simulated eviction")
                    ):
                        with self.assertRaisesRegex(RuntimeError, "simulated eviction"):
                            fit(a, data, interrupted, runtime, 2024)
                else:
                    a.objective = fail
                    with self.assertRaisesRegex(RuntimeError, "simulated eviction"):
                        fit(a, data, interrupted, runtime, 2024)
                state = torch.load(interrupted / "resume.pt", weights_only=True)
                self.assertEqual(state["update"], 5 if validation else 13)
                self.assertEqual(state["pending_validation"], validation)
                resumed = fit(adapter(), data, interrupted, runtime, 2024)
            for name in ("best_update", "updates", "validation", "stopping_reason"):
                self.assertEqual(resumed[name], expected[name])
            for name in ("model",):
                a = torch.load(continuous / "best.pt", weights_only=True)[name]
                b = torch.load(interrupted / "best.pt", weights_only=True)[name]
                for key in a:
                    torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            self.assertEqual(
                (continuous / "metrics.jsonl").read_text(),
                (interrupted / "metrics.jsonl").read_text(),
            )
            config = json.loads((interrupted / "config.json").read_text())
            self.assertGreater(config["planned_updates"], config["batches_per_pass"])
            self.assertFalse((interrupted / "resume.pt").exists())
