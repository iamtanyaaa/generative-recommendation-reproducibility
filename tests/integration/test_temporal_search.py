"""Real CPU search, prerequisite reuse, fresh refit and checkpoint reload."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import yaml
from test_temporal_training import tiny_profile

from benchmark.search import DEFAULT_SEARCH, load_search
from benchmark.text_features import build
from sidrec.data.artifacts import run_pipeline
from sidrec.data.config import Recipe, Source


class TemporalSearchTests(unittest.TestCase):
    def setUp(self):
        from benchmark.text_features import ENCODER, ENCODER_INVENTORY, REVISION
        from sidrec.data.sources import checksum

        verifier = patch(
            "benchmark.text_features.verify_encoder",
            return_value={
                "method": "public_revision_file_hashes_v1",
                "repository": ENCODER,
                "revision": REVISION,
                "files_sha256": {"config.json": "fixture"},
                "inventory_sha256": checksum(ENCODER_INVENTORY),
            },
        )
        verifier.start()
        self.addCleanup(verifier.stop)

    def test_real_five_candidate_search_refit_and_reload(self):
        self.check_search(5)

    def test_real_four_candidate_followup_refit_and_reload(self):
        self.check_search(4)

    def test_partitioned_search_reuses_candidates_and_refits(self):
        self.check_search(5, partitioned=True)

    def check_search(self, trials, partitioned=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            raw.mkdir()
            (raw / "events.csv").write_text(
                "user,item,time\n" + "".join(f"u,i{time % 32},{time}\n" for time in range(320))
            )
            (raw / "metadata.jsonl").write_text(
                "".join(
                    json.dumps({"asin": f"i{i}", "title": f"Product {i}"}) + "\n" for i in range(32)
                )
            )
            data = root / "data"
            run_pipeline(
                Recipe(
                    name="amazon-2014-beauty",
                    protocol="global_event_70_15_15",
                    timestamp_unit="s",
                    user_field="user",
                    item_field="item",
                    time_field="time",
                    sources=[
                        Source("events.csv", "csv"),
                        Source("metadata.jsonl", "jsonl", role="metadata", id_field="asin"),
                    ],
                ),
                raw_dir=raw,
                output=data,
            )
            encoder = root / "encoder"
            encoder.mkdir()
            (encoder / "config.json").write_text("{}")
            model = MagicMock()
            model.float.return_value = model
            vectors = np.random.default_rng(29).normal(size=(32, 768)).astype(np.float32)
            model.encode.return_value = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            features = root / "features"
            with patch.dict(
                "sys.modules",
                {
                    "sentence_transformers": SimpleNamespace(
                        SentenceTransformer=MagicMock(return_value=model)
                    )
                },
            ):
                build(data, features, encoder, "cpu")
            profile = tiny_profile("rpg", "amazon-2014-beauty")
            profile["parameters"].update(codebook_size=2, pca_dim=4, global_batch_size=32)
            profile["tokenizer"].update(max_train_items=32, opq_iterations=1, kmeans_iterations=2)
            profile["runtime"].update(micro_batch_cap=32, validations_per_pass=4)
            config = root / "profile.yaml"
            config.write_text(yaml.safe_dump(profile))
            specification = load_search(DEFAULT_SEARCH)
            method = specification["models"]["rpg"]
            method["fixed"] = {"parameters.pca_dim": 4}
            method["datasets"]["amazon-2014-beauty"] = {
                "values": [[0.001, 0.003], [2, 4]],
                "fixed": {"max_history": 3},
                "alternate_history": 2,
            }
            extra = []
            if trials == 4:
                grid = method["datasets"]["amazon-2014-beauty"].copy()
                grid.pop("alternate_history")
                specification["followups"] = {
                    "tiny": {
                        "model": "rpg",
                        "dataset": "amazon-2014-beauty",
                        "selection_trainings": trials,
                        "rationale": "Exercise four candidates without an alternate history.",
                        "grid": grid,
                    }
                }
                extra = ["--followup", "tiny"]
            search = root / "search.yaml"
            search.write_text(yaml.safe_dump(specification))
            output = root / "run"
            environment = {
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            if trials == 5 and not partitioned:
                from benchmark.search import main, run_process

                interrupted = root / "interrupted"

                def interrupt_second(arguments, label, reporter):
                    if label == "trial-02":
                        raise RuntimeError("Simulated failure after a completed candidate")
                    return run_process(arguments, label, reporter)

                with (
                    patch.dict(os.environ, environment),
                    patch("benchmark.search.run_process", side_effect=interrupt_second),
                ):
                    with self.assertRaisesRegex(RuntimeError, "Simulated failure"):
                        main(
                            [
                                "--model",
                                "rpg",
                                "--data",
                                str(data),
                                "--features",
                                str(features),
                                "--profile",
                                str(config),
                                "--search-config",
                                str(search),
                                "--output",
                                str(interrupted),
                                "--device",
                                "cpu",
                            ]
                        )
                original = torch.load(interrupted / "trial-01/best.pt", weights_only=True)
                profile["runtime"]["evaluation_batch_size"] = 1
                config.write_text(yaml.safe_dump(profile))
                extra += ["--reuse-completed", str(interrupted)]
            command = [
                sys.executable,
                "-m",
                "benchmark.run",
                "search",
                "--model",
                "rpg",
                "--data",
                str(data),
                "--features",
                str(features),
                "--profile",
                str(config),
                "--search-config",
                str(search),
                "--output",
                str(output),
                "--device",
                "cpu",
                *extra,
            ]
            previous = None
            for part in range(trials + 1 if partitioned else 1):
                if partitioned:
                    output = root / f"part-{part}"
                    command[command.index("--output") + 1] = str(output)
                continuation = ["--max-new-candidates", "1"] if partitioned else []
                if previous:
                    continuation += ["--reuse-completed", str(previous)]
                result = subprocess.run(
                    command + continuation,
                    capture_output=True,
                    text=True,
                    env=environment,
                    timeout=1800,
                )
                self.assertEqual(
                    result.returncode, 0, result.stdout[-6000:] + result.stderr[-6000:]
                )
                if partitioned and part < trials:
                    partial = json.loads((output / "search.json").read_text())
                    self.assertEqual(partial["status"], "partial")
                    self.assertEqual(len(partial["candidates"]), part + 1)
                    self.assertTrue(
                        all(row["metrics"]["test"] is None for row in partial["candidates"])
                    )
                    self.assertFalse((output / "refit").exists())
                previous = output
            record = json.loads((output / "search.json").read_text())
            self.assertEqual(record["status"], "completed")
            self.assertEqual(len(record["candidates"]), trials)
            self.assertEqual(record["selection"]["trials_per_model_dataset"], trials)
            if trials == 4:
                self.assertEqual(record["followup"]["name"], "tiny")
                self.assertFalse((output / "trial-05").exists())
            expected = max(record["candidates"], key=lambda row: (row["score"], -row["number"]))
            self.assertEqual(record["winner"], expected["number"])
            for row in record["candidates"]:
                self.assertIsNone(row["metrics"]["test"])
                points = [
                    json.loads(line)
                    for line in (output / row["directory"] / "metrics.jsonl")
                    .read_text()
                    .splitlines()
                ]
                self.assertGreaterEqual(sum("validation" in point for point in points), 2)
                self.assertEqual(row["config"]["fit_splits"], ["train"])
            if partitioned:
                self.assertEqual(record["reused_search"]["candidates"], list(range(1, trials + 1)))
                self.assertNotIn("-reload", result.stdout)
            else:
                self.assertEqual(
                    result.stdout.count('"preparation_cache": "sid"'),
                    trials - 2,
                )
                if trials == 5:
                    self.assertIn('"reused_candidate": 1', result.stdout)
                    self.assertEqual(record["reused_search"]["candidates"], [1])
                    self.assertEqual(
                        record["candidates"][0]["config"]["runtime"]["evaluation_batch_size"], 1
                    )
                    unchanged = torch.load(interrupted / "trial-01/best.pt", weights_only=True)
                    self.assertTrue(
                        all(
                            torch.equal(original["model"][k], v)
                            for k, v in unchanged["model"].items()
                        )
                    )
            self.assertFalse((output / "cache").exists())
            self.assertEqual(list(output.rglob("*.pt")), [output / "refit/final.pt"])
            final = torch.load(output / "refit/final.pt", weights_only=True)
            self.assertEqual(final["config"]["fit_splits"], ["train", "validation"])
            self.assertEqual(
                final["config"]["profile"]["budget"]["effective_passes"],
                expected["best_effective_passes"],
            )
            self.assertIsNone(record["refit"]["validation"])
            self.assertIsNotNone(record["refit"]["test"])
            self.assertIn(f"trial-{trials:02d}", (output / "report.html").read_text())
            self.assertIn(f"{trials} validation candidates", (output / "report.html").read_text())
            self.assertTrue(list((output / "events").iterdir()))
            scored = root / "scored.json"
            reload = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmark.run",
                    "score-checkpoint",
                    "--data",
                    str(data),
                    "--checkpoint",
                    str(output / "refit/final.pt"),
                    "--split",
                    "test",
                    "--device",
                    "cpu",
                    "--output",
                    str(scored),
                ],
                capture_output=True,
                text=True,
                env=environment,
                timeout=120,
            )
            self.assertEqual(reload.returncode, 0, reload.stderr[-4000:])
            self.assertEqual(json.loads(scored.read_text()), record["refit"]["test"])


if __name__ == "__main__":
    unittest.main()
