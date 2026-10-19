"""Exercise real prepared files and reject damaged or incompatible RQ1 inputs."""

import gzip
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import polars as pl

from benchmark.recommendation_diagnostics import analyze
from benchmark.rq1 import PROTOCOL
from sidrec.data.sources import checksum


class RQ1PublicPipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # Reach is 1, 2, 3; only user 1 is evaluated. Item 3 enters their history
        # in validation, so train-only history would incorrectly label it novel.
        splits = {
            "train": [(1, 1, 1), (1, 2, 1), (2, 2, 1), (2, 3, 1), (3, 3, 1)],
            "validation": [(1, 3, 2)],
            "test": [(1, 1, 3), (1, 2, 4), (1, 3, 5)],
        }
        for name, rows in splits.items():
            pl.DataFrame(rows, schema=["uid", "item_id", "timestamp"], orient="row").write_parquet(
                self.root / f"{name}.parquet"
            )
        pl.DataFrame({"item_id": [1, 2, 3]}).write_parquet(self.root / "item_mapping.parquet")
        (self.root / "manifest.json").write_text(json.dumps({"dataset": "fixture"}))
        self.write_predictions([{"uid": 1, "item_ids": [1, 1, 99, 3]}])
        # Independent hand calculation: two hits at ranks 1 and 4, three targets.
        ndcg = (1 + 1 / math.log2(5)) / (1 + 1 / math.log2(3) + 1 / math.log2(4))
        self.report = {
            "protocol": PROTOCOL,
            "status": "complete",
            "dataset": "fixture",
            "model": "rpg",
            "split": "test",
            "topk": [10],
            "reference_check": {"status": "passed"},
            "manifest_sha256": checksum(self.root / "manifest.json"),
            "data_sha256": {
                f"{name}.parquet": checksum(self.root / f"{name}.parquet")
                for name in (*splits, "item_mapping")
            },
            "checkpoint_sha256": "fixture",
            "evaluation_source_sha256": "fixture",
            "catalog_sha256": hashlib.sha256(json.dumps([1, 2, 3]).encode()).hexdigest(),
            "predictions_sha256": checksum(self.root / "predictions.jsonl.gz"),
            "window": {
                "metrics": {"warm": {"recall@10": 2 / 3, "ndcg@10": ndcg, "fill@10": 0.2}},
                "counts": {"scored_users": {"warm": 1}},
            },
        }

    def write_predictions(self, rows):
        with gzip.open(self.root / "predictions.jsonl.gz", "wt") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")

    def run_analysis(self):
        path = self.root / "metrics.json"
        path.write_text(json.dumps(self.report))
        return analyze(self.root, [path])

    def test_popularity_full_history_and_rank_preservation(self):
        result, _ = self.run_analysis()
        self.assertEqual(result["popularity_groups"]["pretest_users"], 3)
        groups = result["popularity"]["models"]["rpg"]["groups"]
        self.assertAlmostEqual(sum(g["exposure"] for g in groups.values()), 0.2)
        self.assertAlmostEqual(sum(g["recall_contribution"] for g in groups.values()), 2 / 3)
        self.assertEqual(groups["medium"]["conditional_recall"], 0.0)
        means = result["models"]["rpg"]["means"]
        self.assertEqual(means["novel_ndcg_contribution"], 0.0)
        self.assertAlmostEqual(
            means["repeat_ndcg_contribution"], self.report["window"]["metrics"]["warm"]["ndcg@10"]
        )

    def test_changed_manifest_is_rejected(self):
        with (self.root / "manifest.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "Manifest checksum"):
            self.run_analysis()

    def test_missing_split_identity_is_rejected(self):
        del self.report["data_sha256"]["test.parquet"]
        with self.assertRaisesRegex(ValueError, "identity is incomplete"):
            self.run_analysis()

    def test_changed_predictions_and_each_data_file_are_rejected(self):
        for name in [*self.report["data_sha256"], "predictions.jsonl.gz"]:
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                with self.assertRaisesRegex(ValueError, "checksum differs"):
                    self.run_analysis()
                path.write_bytes(original)

    def test_wrong_cohort_rejected_even_with_updated_prediction_hash(self):
        for rows, message in [
            ([], "length differs"),
            ([{"uid": 2, "item_ids": [1]}], "order differs"),
            ([{"uid": 1, "item_ids": [1]}] * 2, "length differs"),
        ]:
            with self.subTest(rows=rows):
                self.write_predictions(rows)
                self.report["predictions_sha256"] = checksum(self.root / "predictions.jsonl.gz")
                with self.assertRaisesRegex(ValueError, message):
                    self.run_analysis()

    def test_changed_reference_metric_is_rejected(self):
        self.report["window"]["metrics"]["warm"]["ndcg@10"] = 1.0
        with self.assertRaisesRegex(ValueError, "differs from reference"):
            self.run_analysis()
