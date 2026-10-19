"""Check author shard delivery without requiring TensorFlow for synthetic records."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from reproduced.maskgr.data import sequence_sha256
from reproduced.maskgr.prepare import main


class MaskGRPreparationTests(unittest.TestCase):
    def test_conversion_records_original_training_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "reproduction_profile": "fixture",
                        "model": {"num_positions": 2, "vocab_size": 4},
                    }
                )
            )
            sids = root / "sids.pt"
            torch.save(torch.tensor([[0, 1, 2], [1, 2, 3]]), sids)
            files = [root / name for name in ("train0", "train1", "validation", "test")]
            for path in files:
                path.write_bytes(b"synthetic framing")
            rows = {
                files[0]: [{"sequence_data": [0, 1]}, {"sequence_data": [0, 1]}],
                files[1]: [{"sequence_data": [2, 0, 1]}],
                files[2]: [{"sequence_data": [1, 2]}],
                files[3]: [{"sequence_data": [2, 1]}],
            }
            output = root / "prepared"
            command = [
                "prepare",
                "--config",
                str(config),
                "--sids",
                str(sids),
                "--train-files",
                str(files[0]),
                str(files[1]),
                "--validation-files",
                str(files[2]),
                "--test-files",
                str(files[3]),
                "--output-dir",
                str(output),
            ]
            with (
                patch.object(sys, "argv", command),
                patch(
                    "reproduced.maskgr.prepare.read_records",
                    side_effect=lambda paths: (row for path in paths for row in rows[path]),
                ),
            ):
                main()
            shards = json.loads((output / "train_shards.json").read_text())
            self.assertEqual(shards["shard_lengths"], [2, 1])
            self.assertEqual(shards["train_sha256"], sequence_sha256(output / "train.jsonl"))
            converted = [
                json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()
            ]
            self.assertEqual(converted[0], converted[1])
            self.assertEqual(converted[2]["history_item_ids"], ["2", "0"])
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertIn("train_shards.json", manifest["outputs"])
