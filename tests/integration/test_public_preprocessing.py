"""Public recipe contracts from tiny raw files through validated Parquet artifacts."""

import gzip
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from sidrec.data.artifacts import load_artifact, run_pipeline, validate_artifact
from sidrec.data.config import load_recipe
from sidrec.data.metadata import item_content

ROOT = Path(__file__).resolve().parents[2]


class PublicPreprocessingTests(unittest.TestCase):
    def recipe(self, name):
        recipe = load_recipe(ROOT / "configs/datasets" / f"{name}.toml")
        # Synthetic bytes/counts differ; every scientific policy stays canonical.
        return replace(
            recipe,
            expected_input_events=0,
            sources=[replace(source, sha256="") for source in recipe.sources],
        )

    def write_lines(self, path, records, *, literal=False):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "wt", encoding="utf-8") as stream:
            for row in records:
                stream.write((repr(row) if literal else json.dumps(row)) + "\n")

    def run_fixture(self, recipe, raw, output, expected_times, expected_ids):
        report = run_pipeline(recipe, raw_dir=raw, output=output)
        self.assertEqual(validate_artifact(output), report)
        parts, loaded = load_artifact(output)
        self.assertEqual(loaded, report)
        for split, times in expected_times.items():
            self.assertEqual(sorted(parts[split]["timestamp"].to_list()), sorted(times))
            self.assertTrue(parts[split].equals(pl.read_parquet(output / f"{split}.parquet")))
        mapping = pl.read_parquet(output / "item_mapping.parquet").sort("item_id")
        self.assertEqual(mapping["raw_item_id"].to_list(), expected_ids)
        self.assertEqual(mapping["item_id"].to_list(), list(range(1, len(expected_ids) + 1)))
        content = item_content(output).collect()
        self.assertEqual(content.height, len(expected_ids))
        self.assertFalse(content["metadata_missing"].any())
        self.assertEqual(content["raw_item_id"].to_list(), expected_ids)
        # Checksums cover metadata as well as events, without model dependencies.
        path = output / "item_metadata.parquet"
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            load_artifact(output)
        return report, parts, content

    def test_beauty_timestamp_ties_and_python_literal_metadata(self):
        recipe = self.recipe("amazon-2014-beauty")
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "raw"
            raw.mkdir()
            times = list(range(14)) + [14, 14, 16, 17, 18, 19]
            self.write_lines(
                raw / recipe.sources[0].path,
                [
                    {"reviewerID": f"u{i % 2}", "asin": "ba"[i % 2], "unixReviewTime": t}
                    for i, t in enumerate(times)
                ],
            )
            self.write_lines(
                raw / recipe.sources[1].path,
                [{"asin": x, "title": x, "description": ["kept"]} for x in ["b", "a", "extra"]],
                literal=True,
            )
            report, _, content = self.run_fixture(
                recipe,
                raw,
                Path(temporary) / "prepared",
                {"train": list(range(14)), "validation": [14, 14, 16], "test": [17, 18, 19]},
                ["a", "b"],
            )
            self.assertEqual(report["boundaries"], {"validation_start": 14, "test_start": 17})
            self.assertEqual(json.loads(content["metadata_json"][0])["description"], ["kept"])

    def test_yelp_utc_latest_pair_and_distinct_neighbor_core(self):
        recipe = self.recipe("yelp")
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "raw"
            raw.mkdir()
            rows = [
                {
                    "user_id": f"u{t % 5}",
                    "business_id": f"b{t // 5}",
                    "date": datetime.fromtimestamp(t, timezone.utc).isoformat(),
                }
                for t in range(25)
            ]
            # Same instant expressed with an offset must retain its UTC second.
            rows[1]["date"] = "1970-01-01T02:00:01+02:00"
            rows += [
                {"user_id": "u0", "business_id": "b0", "date": "1970-01-01 00:00:30"},
                {"user_id": "sparse", "business_id": "b0", "date": "1970-01-01 00:00:40"},
            ]
            self.write_lines(raw / recipe.sources[0].path, rows)
            self.write_lines(
                raw / recipe.sources[1].path,
                [{"business_id": f"b{i}", "name": f"Business {i}"} for i in range(5)],
            )
            report, _, _ = self.run_fixture(
                recipe,
                raw,
                Path(temporary) / "prepared",
                {
                    "train": list(range(1, 18)),
                    "validation": [18, 19, 20, 21],
                    "test": [22, 23, 24, 30],
                },
                [f"b{i}" for i in range(5)],
            )
            self.assertEqual(report["stages"]["after_deduplication"], 26)
            self.assertEqual(report["stages"]["after_core"], 25)
            self.assertEqual(report["boundaries"], {"validation_start": 18, "test_start": 22})

    def test_yambda_listen_threshold_repeats_gaps_and_audio_mapping(self):
        recipe = self.recipe("yambda-50m")
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "raw"
            raw.mkdir()
            rows = [
                {
                    "uid": 42,
                    "item_id": item,
                    "timestamp": t,
                    "event_type": "listen",
                    "played_ratio_pct": 50,
                }
                for item in range(10, 15)
                for t in [10, 20, 25_823_600, 25_825_400, 25_913_600]
            ]
            rows += [
                {
                    "uid": 42,
                    "item_id": 99,
                    "timestamp": 30,
                    "event_type": "like",
                    "played_ratio_pct": 100,
                },
                {
                    "uid": 42,
                    "item_id": 99,
                    "timestamp": 31,
                    "event_type": "listen",
                    "played_ratio_pct": 49,
                },
            ]
            pl.DataFrame(rows).write_parquet(raw / recipe.sources[0].path)
            pl.DataFrame(
                {
                    "item_id": [14, 13, 12, 11, 10],
                    "normalized_embed": [[float(i), 1.0] for i in [14, 13, 12, 11, 10]],
                }
            ).write_parquet(raw / recipe.sources[1].path)
            report, parts, content = self.run_fixture(
                recipe,
                raw,
                Path(temporary) / "prepared",
                {"train": [10, 20] * 5, "validation": [25_825_400] * 5, "test": [25_913_600] * 5},
                list(range(10, 15)),
            )
            self.assertEqual(
                report["boundaries"],
                {
                    "train_end": 25_823_600,
                    "validation_start": 25_825_400,
                    "validation_end": 25_911_800,
                    "test_start": 25_913_600,
                },
            )
            self.assertEqual(report["stages"]["gap_events_removed"], 5)
            self.assertEqual(report["stages"]["after_core"], 25)
            self.assertEqual(parts["train"]["uid"].unique().to_list(), [42])
            self.assertEqual(content["normalized_embed"][0].to_list(), [10.0, 1.0])

    def test_video_games_preserves_author_membership_and_milliseconds(self):
        recipe = self.recipe("amazon-2023-video-games")
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary) / "raw"
            raw.mkdir()
            times = {
                "train": [1628643414040, 1628643414041],
                "validation": [1628643414042],
                "test": [1658002729837],
            }
            for source in recipe.sources:
                if source.role == "metadata":
                    self.write_lines(
                        raw / source.path, [{"parent_asin": x, "title": x} for x in ["a", "b", "c"]]
                    )
                else:
                    with gzip.open(raw / source.path, "wt", encoding="utf-8") as stream:
                        stream.write("user_id,parent_asin,timestamp\n")
                        for t in times[source.role]:
                            user, item = ("u", "b") if source.role == "train" else ("cold", "a")
                            stream.write(f"{user},{item},{t}\n")
            _, parts, _ = self.run_fixture(
                recipe, raw, Path(temporary) / "prepared", times, ["a", "b"]
            )
            self.assertEqual(parts["train"]["uid"].unique().to_list(), [2])
            self.assertEqual(parts["test"]["uid"].to_list(), [1])
            self.assertEqual(parts["test"]["item_id"].to_list(), [1])


if __name__ == "__main__":
    unittest.main()
