"""Canonical source fingerprints preserve strictly guarded old checkpoints."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from reproduced.tiger import trainer
from reproduced.tiger.data import implementation_hashes

ROOT = Path(__file__).resolve().parents[2]


class ReproducedLayoutTests(unittest.TestCase):
    def test_recorded_migration_fingerprint_matches_current_sources(self):
        migration = json.loads((ROOT / "reproduced/sources.json").read_text())["tiger"][
            "layout_migration"
        ]
        self.assertEqual(implementation_hashes(), migration["after"])

    def test_old_checkpoint_resume_preserves_weights_optimizer_and_rng(self):
        migration = json.loads((ROOT / "reproduced/sources.json").read_text())["tiger"][
            "layout_migration"
        ]
        current = {"implementation": migration["after"], "config": {"seed": 0}, "sid_sha": "sid"}
        old = {**current, "implementation": migration["before"]}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "old.pt"
            torch.manual_seed(17)
            original = torch.nn.Linear(3, 2)
            optimizer = torch.optim.AdamW(original.parameters(), lr=0.01)
            original(torch.ones(1, 3)).sum().backward()
            optimizer.step()
            expected_rng = torch.get_rng_state().clone()
            trainer.save_checkpoint(checkpoint, original, optimizer, 7, old)
            loaded = torch.nn.Linear(3, 2)
            restored_optimizer = torch.optim.AdamW(loaded.parameters(), lr=0.02)
            self.assertEqual(trainer.restore(checkpoint, loaded, restored_optimizer, current), 7)
            for key, value in original.state_dict().items():
                torch.testing.assert_close(value, loaded.state_dict()[key], rtol=0, atol=0)
            self.assertEqual(restored_optimizer.param_groups[0]["lr"], 0.01)
            for first, second in zip(optimizer.state.values(), restored_optimizer.state.values()):
                for key in first:
                    torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
            torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)

    def test_all_recorded_checkpoint_layouts_are_accepted(self):
        migration = json.loads((ROOT / "reproduced/sources.json").read_text())["tiger"][
            "layout_migration"
        ]
        current = {"implementation": migration["after"], "config": {"seed": 0}}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "old.pt"
            for implementation in migration["previous_layouts"]:
                with self.subTest(implementation=implementation):
                    old = {**current, "implementation": implementation}
                    original, restored = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
                    trainer.save_checkpoint(checkpoint, original, None, 7, old)
                    self.assertEqual(trainer.restore(checkpoint, restored, None, current), 7)
                    for key, value in original.state_dict().items():
                        torch.testing.assert_close(
                            value, restored.state_dict()[key], rtol=0, atol=0
                        )

    def test_migration_rejects_changed_inputs_config_and_unrecorded_sources(self):
        migration = json.loads((ROOT / "reproduced/sources.json").read_text())["tiger"][
            "layout_migration"
        ]
        current = {"implementation": migration["after"], "config": {"seed": 0}, "sid_sha": "sid"}
        old = {**current, "implementation": migration["before"]}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "old.pt"
            model = torch.nn.Linear(3, 2)
            for label in ("input", "configuration", "old_source", "current_source"):
                with self.subTest(change=label):
                    saved, requested = deepcopy(old), deepcopy(current)
                    if label == "input":
                        requested["sid_sha"] = "different sid"
                    elif label == "configuration":
                        requested["config"]["seed"] = 1
                    elif label == "old_source":
                        saved["implementation"]["model.py"] = "unknown old source"
                    else:
                        requested["implementation"]["model.py"] = "unknown new source"
                    trainer.save_checkpoint(checkpoint, model, None, 7, saved)
                    with self.assertRaisesRegex(ValueError, "input hashes or configuration"):
                        trainer.restore(checkpoint, model, None, requested)
            trainer.save_checkpoint(checkpoint, model, None, 7, old)
            with patch.object(trainer, "implementation_hashes", return_value={"changed": "source"}):
                with self.assertRaises(ValueError):
                    trainer.restore(checkpoint, model, None, current)


if __name__ == "__main__":
    unittest.main()
