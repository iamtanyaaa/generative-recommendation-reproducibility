"""Real CLI validation selection, fresh refit and reload on native-ms notebook inputs."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

from benchmark.profiles import load_profiles
from sidrec.data.sources import checksum


class VideoGamesTemporalTests(unittest.TestCase):
    def test_cli_refit_preserves_ms_val_alias_and_expands_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            boundary, test_start = 1628643414042, 1658002729837
            rows = {
                "train": [
                    (1, 1, boundary - 3),
                    (1, 2, boundary - 2),
                    (2, 2, boundary - 3),
                    (2, 1, boundary - 2),
                ],
                "val": [(1, 2, boundary + 1), (3, 3, boundary + 2)],
                "test": [(1, 3, test_start + 1), (3, 1, test_start + 2)],
            }
            for name, values in rows.items():
                pq.write_table(
                    pa.table(
                        {
                            key: [row[i] for row in values]
                            for i, key in enumerate(("uid", "item_id", "timestamp"))
                        }
                    ),
                    data / f"{name}.parquet",
                )
            pq.write_table(
                pa.table({"raw_item_id": ["A", "B", "C"], "item_id": [1, 2, 3]}),
                data / "item_mapping.parquet",
            )
            (data / "manifest.json").write_text(
                json.dumps(
                    {
                        "dataset": "amazon-2023-video-games",
                        "timestamp_unit": "ms",
                        "events": {name: len(values) for name, values in rows.items()},
                    }
                )
            )
            before = {path.name: checksum(path) for path in data.iterdir()}
            profile = load_profiles()["datasets"]["amazon-2023-video-games"]["resolved_profiles"][
                "esasrec"
            ]
            profile["max_history"] = 3
            profile["parameters"].update(
                dim=8, heads=2, negatives=1, global_batch_size=2, dropout=0.0
            )
            profile["budget"] = {"effective_passes": 1, "max_updates": 2}
            profile["runtime"].update(micro_batch_cap=1, validation_every_updates=1)
            configuration = root / "profile.yaml"
            configuration.write_text(yaml.safe_dump(profile))
            run = root / "run"
            common = [sys.executable, "-m", "benchmark.run"]
            result = subprocess.run(
                common
                + [
                    "train",
                    "--refit",
                    "--data",
                    str(data),
                    "--model",
                    "esasrec",
                    "--profile",
                    str(configuration),
                    "--device",
                    "cpu",
                    "--output",
                    str(run),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-5000:])
            selected = json.loads((run / "metrics.json").read_text())
            final = json.loads((run / "refit" / "metrics.json").read_text())
            self.assertIsNone(selected["test"])
            self.assertIsNone(final["validation"])
            self.assertIsNotNone(final["test"])
            saved = torch.load(run / "refit" / "final.pt", weights_only=True)
            self.assertEqual(saved["catalog"].tolist(), [1, 2, 3])
            self.assertEqual(saved["config"]["fit_splits"], ["train", "validation"])
            scored = root / "score.json"
            result = subprocess.run(
                common
                + [
                    "score-checkpoint",
                    "--data",
                    str(data),
                    "--checkpoint",
                    str(run / "refit" / "final.pt"),
                    "--split",
                    "test",
                    "--device",
                    "cpu",
                    "--output",
                    str(scored),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-5000:])
            self.assertEqual(json.loads(scored.read_text()), final["test"])
            self.assertEqual(before, {path.name: checksum(path) for path in data.iterdir()})
            self.assertFalse((data / "validation.parquet").exists())


if __name__ == "__main__":
    unittest.main()
