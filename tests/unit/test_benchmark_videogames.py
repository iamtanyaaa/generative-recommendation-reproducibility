"""Notebook Video Games timestamps, aliases, catalog scope and fixed profiles."""

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from benchmark.data import query_stream, read_events, split_path
from benchmark.profiles import load_profiles, make_plan, training_statistics
from benchmark.training_data import TrainingData
from sidrec.data.artifacts import validate_artifact


def videogames_fixture(root):
    root.mkdir()
    boundary, test_start = 1628643414042, 1658002729837
    parts = {
        "train": [
            (1, 1, boundary - 3),
            (1, 2, boundary - 2),
            (2, 2, boundary - 3),
            (2, 1, boundary - 2),
        ],
        "val": [(1, 2, boundary + 1), (3, 3, boundary + 2)],
        "test": [(1, 3, test_start + 1), (3, 1, test_start + 2)],
    }
    for name, rows in parts.items():
        pq.write_table(
            pa.table(
                {
                    key: [row[i] for row in rows]
                    for i, key in enumerate(("uid", "item_id", "timestamp"))
                }
            ),
            root / f"{name}.parquet",
        )
    pq.write_table(
        pa.table({"item_id": [1, 2, 3], "raw_item_id": ["A", "B", "C"]}),
        root / "item_mapping.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "raw_item_id": ["C", "A", "B"],
                "metadata_json": [
                    json.dumps(
                        {
                            "title": title,
                            "categories": ["Video Games"],
                            "description": ["Console game"],
                        }
                    )
                    for title in ("C", "A", "B")
                ],
            }
        ),
        root / "item_metadata.parquet",
    )
    manifest = {
        "dataset": "amazon-2023-video-games",
        "timestamp_unit": "ms",
        "preprocessing": "author earliest-pair dedup + iterative 5-core",
        "split": "author global temporal; unchanged",
        "ids": "shared sorted mappings from 1; 0 reserved",
        "additional_cold_filtering": False,
        "events": {name: len(rows) for name, rows in parts.items()},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


class VideoGamesTests(unittest.TestCase):
    def test_native_ms_alias_and_cold_queries_survive_selection_and_refit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            videogames_fixture(root)
            manifest = validate_artifact(root)
            self.assertEqual(manifest["timestamp_unit"], "ms")
            self.assertEqual(manifest["stats"]["validation"]["events"], 2)
            events = list(read_events(split_path(root, "train")))
            self.assertEqual(events[1].timestamp - events[0].timestamp, 1)
            self.assertGreater(events[0].timestamp, 10**12)
            validation = list(query_stream(root, "validation", 50))
            self.assertEqual(validation[1].history, ())
            self.assertEqual(validation[1].targets, (3,))
            train = TrainingData(root, 50, dense=True)
            refit = TrainingData(root, 50, dense=True, fit_splits=("train", "validation"))
            self.assertEqual(train.catalog.tolist(), [1, 2])
            self.assertEqual(refit.catalog.tolist(), [1, 2, 3])
            self.assertEqual(list(query_stream(root, "test", 50))[1].history, (3,))
            stats = training_statistics(events)
            settings = load_profiles()
            for name in settings["models"]:
                plan = make_plan("amazon-2023-video-games", name, stats, settings)
                self.assertEqual(plan["tuning"]["candidates"], {})
                self.assertEqual(plan["tuning"]["trials_per_model_dataset"], 1)
                self.assertEqual(plan["runtime"]["accumulation_loss_denominator_binding"], "native")
                self.assertFalse(any("integration pending" in s for s in plan["blockers"]))
            self.assertFalse((root / "validation.parquet").exists())

    def test_ambiguous_validation_alias_and_manifest_unit_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            manifest = videogames_fixture(root)
            (root / "validation.parquet").write_bytes((root / "val.parquet").read_bytes())
            self.assertEqual(split_path(root, "validation").name, "validation.parquet")
            (root / "validation.parquet").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                split_path(root, "validation")
            (root / "validation.parquet").unlink()
            manifest["timestamp_unit"] = "s"
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "timestamp unit"):
                validate_artifact(root)

    def test_saved_counts_and_temporal_boundaries_are_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "data"
            manifest = videogames_fixture(root)
            manifest["events"]["val"] = 99
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "event count"):
                validate_artifact(root)
            manifest["events"]["val"] = 2
            (root / "manifest.json").write_text(json.dumps(manifest))
            rows = pq.read_table(root / "test.parquet").to_pydict()
            rows["timestamp"][0] = 1628643414043
            pq.write_table(pa.table(rows), root / "test.parquet")
            with self.assertRaisesRegex(ValueError, "outside its period"):
                validate_artifact(root)


if __name__ == "__main__":
    unittest.main()
