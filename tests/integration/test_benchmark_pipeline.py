"""Prepared Parquet -> fixed-window queries -> CLI metrics and identity checks."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmark.data import query_stream, read_events
from benchmark.evaluator import evaluate
from sidrec.data.artifacts import run_pipeline
from sidrec.data.config import Recipe, Source

ROOT = Path(__file__).resolve().parents[2]


class BenchmarkPipelineTests(unittest.TestCase):
    def test_prepared_data_and_cli_agree_without_resplitting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            (raw / "events.csv").write_text(
                "user,item,time\n" + "".join(f"u{t % 2},i{t % 3},{t}\n" for t in range(100))
            )
            recipe = Recipe(
                name="fixture",
                protocol="global_event_70_15_15",
                timestamp_unit="s",
                user_field="user",
                item_field="item",
                time_field="time",
                sources=[Source("events.csv", "csv")],
            )
            data = root / "prepared"
            manifest = run_pipeline(recipe, raw_dir=raw, output=data)
            train = list(read_events(data / "train.parquet"))
            validation = list(read_events(data / "validation.parquet"))
            queries = list(query_stream(data, "test", 200))
            for query in queries:
                expected = sorted(
                    [e for e in train + validation if e.uid == query.uid],
                    key=lambda e: e.timestamp,
                )
                self.assertEqual(query.history, tuple(e.item_id for e in expected))
            catalog = {e.item_id for e in train}
            predictions = [(q.uid, sorted(catalog)) for q in queries]
            path = root / "predictions.jsonl"
            path.write_text(
                "".join(json.dumps({"uid": u, "item_ids": ids}) + "\n" for u, ids in predictions)
            )
            output = root / "metrics.json"
            command = [
                sys.executable,
                "-m",
                "benchmark.run",
                "evaluate",
                "--data",
                str(data),
                "--split",
                "test",
                "--max-history",
                "200",
                "--predictions",
                str(path),
                "--output",
                str(output),
            ]
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
            report = json.loads(output.read_text())
            direct = evaluate(queries, predictions, catalog)
            self.assertEqual(report["metrics"], direct["metrics"])
            self.assertEqual(report["counts"], direct["counts"])
            self.assertEqual(report["dataset"], manifest["dataset"])
            self.assertEqual(len(report["dataset_manifest_sha256"]), 64)
            # Use the same prepared fixture to exercise the planning CLI, with no
            # native model import, re-split or dependence on held-out statistics.
            import yaml

            from benchmark.profiles import load_profiles

            tuning = load_profiles()
            tuning["datasets"]["fixture"] = tuning["datasets"]["yelp"]
            tuning["datasets"]["fixture"] = {
                **tuning["datasets"]["fixture"],
                "profiles": {},
                "resolved_profiles": {},
            }
            tuning_path = root / "tuning.yaml"
            tuning_path.write_text(yaml.safe_dump(tuning))
            plan_path = root / "plan.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmark.run",
                    "plan",
                    "--data",
                    str(data),
                    "--defaults",
                    str(tuning_path),
                    "--output",
                    str(plan_path),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            plans = json.loads(plan_path.read_text())
            self.assertEqual(len(plans["plans"]), 8)
            for plan in plans["plans"]:
                self.assertEqual(plan["train_statistics"]["events"], len(train))
                self.assertEqual(
                    plan["train_statistics"]["next_item_targets"],
                    len(train) - len({row.uid for row in train}),
                )
                self.assertFalse(plan["ready_for_training"])
                self.assertTrue(plan["blockers"])
            with (data / "test.parquet").open("ab") as stream:
                stream.write(b"changed")
            command[-1] = str(root / "bad-metrics.json")
            rejected = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Checksum mismatch", rejected.stderr)
            self.assertFalse((root / "bad-metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
