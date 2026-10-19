"""Public RQ2 settings and local reporting without a tracking service."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from reproduced.diffgrm.rq2 import experiment_grid, load_settings
from reproduced.diffgrm.rq2_measurement import estimate_dependency, load_dependency
from reproduced.diffgrm.rq2_reporting import report
from reproduced.diffgrm.rq2_temporal import verify_checkpoint_inputs
from sidrec.data.sources import checksum


class RQ2PublicTests(unittest.TestCase):
    def test_dependency_kl_direction_and_example_weighting(self):
        class ConditionalModel:
            n_digit = 2
            training = False

            def __call__(self, inputs, **kwargs):
                # Labels may condition offline validation probes, never the encoder.
                assert set(inputs) == {"history_sid", "history_mask"}
                return SimpleNamespace(hidden_states=inputs["history_sid"])

            def forward_decoder_only(self, inputs, **kwargs):
                ids, mask = inputs["decoder_input_ids"], inputs["mask_positions"]
                probabilities = torch.full((*ids.shape, 2), 0.5)
                for row in range(len(ids)):
                    if mask[row, 0] == 0:
                        p = 0.8 if ids[row, 0] == 1 else 0.6
                        probabilities[row, 1] = torch.tensor([p, 1 - p])
                    if mask[row, 1] == 0:
                        probabilities[row, 0] = torch.tensor([0.9, 0.1])
                return SimpleNamespace(logits=probabilities.log())

        batches = [
            {
                "history_sid": torch.zeros(len(labels), 1),
                "history_mask": torch.ones(len(labels), 1),
                "labels": torch.tensor(labels),
            }
            for labels in ([[1, 0], [0, 0]], [[1, 0]])
        ]
        result = estimate_dependency(ConditionalModel(), batches, split="val", device="cpu")

        def kl(p):
            return p * math.log(p / 0.5) + (1 - p) * math.log((1 - p) / 0.5)

        expected = (2 * kl(0.8) + kl(0.6)) / 3
        self.assertEqual(result["validation_examples"], 3)
        self.assertAlmostEqual(result["directed"][0][1], expected, places=6)
        self.assertAlmostEqual(result["directed"][1][0], kl(0.9), places=6)
        self.assertAlmostEqual(result["symmetric"][0][1], (expected + kl(0.9)) / 2, places=6)
        self.assertEqual([result["directed"][i][i] for i in range(2)], [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "only on validation"):
            estimate_dependency(ConditionalModel(), batches, split="test", device="cpu")
        result["identity"] = {"checkpoint": "a"}
        load_dependency(result, {"checkpoint": "a"})
        with self.assertRaisesRegex(ValueError, "identity"):
            load_dependency(result, {"checkpoint": "b"})

    def test_temporal_inputs_require_exact_split_catalog_and_manifest_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ("train.parquet", "validation.parquet", "test.parquet", "item_mapping.parquet")
            for name in names:
                (root / name).write_bytes(name.encode())
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"dataset": "fixture"}))
            config = {
                "data_sha256": {name: checksum(root / name) for name in names},
                "manifest_sha256": checksum(manifest),
                "profile": {"dataset": "fixture"},
            }
            self.assertEqual(verify_checkpoint_inputs(root, config), config["data_sha256"])
            for name in (*names, "manifest.json"):
                with self.subTest(changed=name):
                    path = root / name
                    original = path.read_bytes()
                    # Whitespace preserves valid manifest JSON but changes its identity.
                    path.write_bytes(original + b" ")
                    with self.assertRaisesRegex(ValueError, "identity differs"):
                        verify_checkpoint_inputs(root, config)
                    path.write_bytes(original)
            config["profile"]["dataset"] = "other"
            with self.assertRaisesRegex(ValueError, "identity differs"):
                verify_checkpoint_inputs(root, config)

    def test_local_checkpoint_binding_remains_strict(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "best.pt"
            checkpoint.write_bytes(b"local checkpoint fixture")
            config = root / "rq2.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "random_seeds": [1],
                        "setups": {
                            "local": {"protocol": "GTS", "checkpoint_sha256": checksum(checkpoint)}
                        },
                    }
                )
            )
            self.assertEqual(load_settings(config, "local", "GTS", checkpoint)["setup"], "local")
            checkpoint.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                load_settings(config, "local", "GTS", checkpoint)

    def test_grid_and_local_figures_without_tracking(self):
        from reproduced.diffgrm.rq2_decoding import SCHEDULES

        selected = {str(list(schedule)): 0.0 for schedule in SCHEDULES}
        grid = experiment_grid({"random_seeds": [2024, 2025]}, selected)
        self.assertEqual(sum(schedule == (4,) for schedule, *_ in grid), 1)
        rows = [
            {
                "dataset": "fixture",
                "schedule": [4],
                "strategy": "confidence",
                "seed": 0,
                "latency_batch_size": 1,
                "recall@10": 0.1,
                "ndcg@10": 0.05,
                "invalid_sid_rate": 0.0,
                "ndcg_retention": 0.5,
                "decoding_latency_mean_ms": None,
                "end_to_end_latency_mean_ms": None,
                "speedup": None,
            }
        ]
        dependencies = [
            {
                "identity": {"dataset": "fixture"},
                "directed": [[0.0, 1.0], [1.0, 0.0]],
                "symmetric": [[0.0, 1.0], [1.0, 0.0]],
            }
        ]
        rows.append({**rows[0], "seed": 1, "ndcg@10": 0.15})
        # Latency batch-size rows must not become additional quality observations.
        rows.extend([{**r, "latency_batch_size": 32, "ndcg@10": 0.9} for r in rows[:2]])
        with tempfile.TemporaryDirectory() as directory:
            report(rows, dependencies, Path(directory))
            figures = json.loads((Path(directory) / "figures.json").read_text())
            self.assertTrue(figures)
            summary = json.loads((Path(directory) / "seed_summary.json").read_text())
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]["seeds"], [0, 1])
            self.assertAlmostEqual(summary[0]["ndcg@10_mean"], 0.1)
            self.assertAlmostEqual(summary[0]["ndcg@10_seed_std"], math.sqrt(0.005))
