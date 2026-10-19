"""Search geometry, selection isolation and verified prerequisite reuse."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from benchmark.cache import PreparationCache
from benchmark.profiles import load_profiles, optimizer_budget
from benchmark.search import DEFAULT_SEARCH, candidate_profile, load_search, main, winner


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_search(DEFAULT_SEARCH)
        cls.defaults = load_profiles()

    def test_all_grids_and_every_possible_fifth_candidate(self):
        checked = 0
        for model, method in self.spec["models"].items():
            for dataset, grid in method["datasets"].items():
                base = self.defaults["datasets"][dataset]["resolved_profiles"][model]
                original = deepcopy(base)
                for number in range(1, 5):
                    with self.subTest(model=model, dataset=dataset, candidate=number):
                        profile = candidate_profile(base, self.spec, number)
                        alternate = candidate_profile(base, self.spec, 5, profile)
                        self.assertEqual(alternate["max_history"], grid["alternate_history"])
                        self.assertEqual(alternate["parameters"], profile["parameters"])
                        self.assertNotIn("resolved_native", profile)
                        self.assertNotIn("sha256", profile)
                        self.assertEqual(profile["recipe"], "validation_search_v1")
                        self.assertEqual(profile["rationale"], method["rationale"])
                        runtime = {**self.defaults["runtime"], **profile["runtime"]}
                        budget = optimizer_budget(profile["budget"], runtime, 100003)
                        self.assertEqual(
                            budget["max_updates"], 100003 * profile["budget"]["effective_passes"]
                        )
                        self.assertEqual(runtime["world_size"], 1)
                        if model == "rpg":
                            self.assertEqual(
                                profile["tokenizer"]["semantic_positions"],
                                profile["parameters"]["sid_positions"],
                            )
                            self.assertEqual(
                                profile["tokenizer"]["subvector_dim"]
                                * profile["parameters"]["sid_positions"],
                                128,
                            )
                        elif model == "setrec":
                            self.assertEqual(
                                profile["architecture"]["n_query"],
                                1 + profile["parameters"]["semantic_queries"],
                            )
                            self.assertEqual(alternate["cf_training"], profile["cf_training"])
                        elif model == "maskgr":
                            self.assertEqual(
                                alternate["architecture"]["max_tokens"],
                                (alternate["max_history"] + 1) * 5,
                            )
                        elif model == "epic":
                            self.assertEqual(
                                profile["stages"]["adapter"]["learning_rate"],
                                profile["parameters"]["learning_rate"],
                            )
                        checked += 2
                self.assertEqual(base, original)
        self.assertEqual(checked, 192)

    def test_winner_ignores_test_and_rejects_zero_or_failed_trials(self):
        rows = [
            {"number": 1, "status": "completed", "score": 0.03, "test": 0.1},
            {"number": 2, "status": "completed", "score": 0.03, "test": 0.9},
            {"number": 3, "status": "failed", "score": 0.9},
            {"number": 4, "status": "completed", "score": float("nan")},
        ]
        self.assertEqual(winner(rows)["number"], 1)
        with self.assertRaises(ValueError):
            winner([{"number": 1, "status": "completed", "score": 0.0}])

    def test_rpg_followup_preserves_control_and_resolves_longer_sids(self):
        spec = load_search(DEFAULT_SEARCH, followup="rpg_beauty")
        base = self.defaults["datasets"]["amazon-2014-beauty"]["resolved_profiles"]["rpg"]
        profiles = [candidate_profile(base, spec, number) for number in range(1, 5)]
        self.assertEqual(
            [
                (row["parameters"]["learning_rate"], row["parameters"]["sid_positions"])
                for row in profiles
            ],
            [(0.001, 32), (0.001, 64), (0.003, 32), (0.003, 64)],
        )
        previous = candidate_profile(base, self.spec, 5, candidate_profile(base, self.spec, 2))
        for key in ("parameters", "architecture", "tokenizer", "budget", "runtime", "features"):
            self.assertEqual(profiles[2][key], previous[key], key)
        for profile in profiles:
            self.assertEqual(profile["max_history"], 20)
            with self.assertRaises(ValueError):
                candidate_profile(base, spec, 5, profile)
            self.assertEqual(
                profile["tokenizer"]["subvector_dim"] * profile["parameters"]["sid_positions"],
                128,
            )
        self.assertEqual(spec["selection"]["trials_per_model_dataset"], 4)
        self.assertNotIn("fifth_candidate", spec["selection"])
        self.assertEqual(spec["followup"]["cumulative_selection_trainings"], 9)
        self.assertEqual(spec["followup"]["cumulative_refits"], 2)
        self.assertEqual(load_search(DEFAULT_SEARCH), self.spec)
        with self.assertRaisesRegex(ValueError, "Unknown follow-up"):
            load_search(DEFAULT_SEARCH, followup="missing")

    def test_beauty_followup_rejects_another_dataset_before_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch("sidrec.data.artifacts.validate_artifact", return_value={"dataset": "yelp"}),
                patch("benchmark.search.run_process") as process,
                patch("sys.stderr"),
                self.assertRaises(SystemExit) as error,
            ):
                main(
                    [
                        "--data",
                        str(root / "data"),
                        "--model",
                        "rpg",
                        "--output",
                        str(root / "run"),
                        "--followup",
                        "rpg_beauty",
                    ]
                )
            self.assertEqual(error.exception.code, 2)
            process.assert_not_called()
            self.assertFalse((root / "run").exists())

    def test_cache_checks_bytes_and_never_crosses_fitting_phases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "trial-1"
            output.mkdir()
            (output / "metrics.json").write_text('{"best_effective_passes": 2}')
            cache = PreparationCache(root / "cache", {"fit_splits": ["train"], "seed": 2024})
            recipe = {"positions": 4}
            cache.save("sid", recipe, {"codes": torch.tensor([[1, 2]])}, output, ["metrics.json"])
            loaded = cache.load("sid", recipe, root / "trial-2")
            torch.testing.assert_close(loaded["codes"], torch.tensor([[1, 2]]))
            self.assertEqual(
                (root / "trial-2/metrics.json").read_bytes(), (output / "metrics.json").read_bytes()
            )
            self.assertIsNone(cache.load("sid", {"positions": 2}, output))
            refit = PreparationCache(
                cache.root, {"fit_splits": ["train", "validation"], "seed": 2024}
            )
            self.assertIsNone(refit.load("sid", recipe, output))
            (cache.entry("sid", recipe) / "assets.pt").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                cache.load("sid", recipe, output)

    def test_remote_reporting_failure_keeps_local_results(self):
        from benchmark.reporting import SearchReporter

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = {
                "model": "rpg",
                "dataset": "yelp",
                "status": "partial",
                "candidates": [],
                "winner": None,
                "refit": None,
                "selection": self.spec["selection"],
            }
            task = MagicMock()
            task.get_logger.return_value.report_scalar.side_effect = RuntimeError("quota exceeded")
            task.upload_artifact.side_effect = RuntimeError("request exceeds 30 MB")
            task.close.side_effect = RuntimeError("backend unavailable")
            with patch("sidrec.experiments.local.start_task", return_value=task):
                reporter = SearchReporter(root, state, "test")
                reporter.observe("trial-01", {"update": 1, "loss": 1.0})
                reporter.remote_retry_at = 0
                reporter.save()
                reporter.close()
            result = json.loads((root / "search.json").read_text())
            self.assertEqual(result["status"], "partial")
            self.assertGreaterEqual(len(result["reporting_errors"]), 2)
            self.assertTrue((root / "report.html").is_file())

    def test_explicit_cache_migration_retains_verified_stages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / "old"
            old.mkdir()
            (old / "search.json").write_text(
                json.dumps(
                    {
                        "model": "epic",
                        "dataset": "yelp",
                        "manifest_sha256": "data",
                        "source_sha256": "old-source",
                    }
                )
            )
            identity = {
                "model": "epic",
                "dataset": "yelp",
                "manifest": "data",
                "fit_splits": ["train"],
                "seed": 2024,
                "source": "old-source",
            }
            recipe = {"history": 20, "layers": 6}
            cache = PreparationCache(old / "cache", identity)
            cache.save("backbone", recipe, {"model": torch.tensor([1.0])}, old, [])
            migrated = PreparationCache(
                root / "new/cache", {**identity, "source": "new-source"}, old
            )
            result = migrated.load("backbone", recipe, root / "new/trial")
            torch.testing.assert_close(result["model"], torch.tensor([1.0]))
            self.assertTrue((migrated.entry("backbone", recipe) / "complete.json").is_file())
            self.assertIsNone(migrated.load("backbone", {**recipe, "history": 50}, root))
            refit = PreparationCache(
                root / "refit", {**identity, "fit_splits": ["train", "validation"]}, old
            )
            self.assertIsNone(refit.load("backbone", recipe, root))

    def test_failed_candidate_records_error_without_refit_or_extra_trials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            manifest = {"dataset": "amazon-2014-beauty"}
            (data / "manifest.json").write_text(json.dumps(manifest))
            output = root / "search"
            with (
                patch("sidrec.data.artifacts.validate_artifact", return_value=manifest),
                patch(
                    "benchmark.search.run_process", side_effect=RuntimeError("Candidate failed")
                ) as process,
            ):
                with self.assertRaisesRegex(RuntimeError, "Candidate failed"):
                    main(
                        [
                            "--data",
                            str(data),
                            "--model",
                            "rpg",
                            "--features",
                            str(root / "features"),
                            "--output",
                            str(output),
                            "--device",
                            "cpu",
                        ]
                    )
            self.assertEqual(process.call_count, 1)
            self.assertEqual(process.call_args.args[0][0], "train")
            record = json.loads((output / "search.json").read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["candidates"][0]["status"], "failed")
            self.assertIsNone(record["refit"])
            self.assertTrue((output / "report.html").exists())


if __name__ == "__main__":
    unittest.main()
