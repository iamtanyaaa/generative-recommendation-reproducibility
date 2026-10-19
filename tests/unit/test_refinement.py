"""Independent candidates must change actual model settings, not only YAML labels."""

import unittest
from copy import deepcopy

import yaml

from benchmark.candidates import DEFAULT, profiles
from benchmark.native import native_config
from benchmark.profiles import learning_rate_multiplier, optimizer_budget


class RefinementTests(unittest.TestCase):
    def test_each_grid_changes_only_declared_axes_and_bound_fields(self):
        specification = yaml.safe_load(DEFAULT.read_text())
        for model, settings in specification["models"].items():
            candidates = profiles(specification, model)
            self.assertEqual(len(candidates), 4)
            normalized = []
            for profile in candidates:
                self.assertNotIn("resolved_native", profile)
                self.assertNotIn("phase", profile)
                if model in {"rpg", "diffgrm", "llada_rec"}:
                    native = native_config(profile)
                    self.assertEqual(native["dropout_rate"], profile["parameters"]["dropout"])
                    self.assertEqual(
                        native["learning_rate"], profile["parameters"]["learning_rate"]
                    )
                    if model == "rpg":
                        self.assertEqual(native["resid_pdrop"], 0)
                    if model == "diffgrm":
                        self.assertEqual(native["n_embd"], profile["architecture"]["n_embd"])
                if model == "epic":
                    self.assertEqual(
                        profile["stages"]["adapter"]["learning_rate"],
                        profile["parameters"]["learning_rate"],
                    )
                value = deepcopy(profile)
                value.pop("search")
                for path in settings["grid"]:
                    section, key = path.split(".")
                    value[section].pop(key)
                if model == "epic":
                    value["stages"]["adapter"].pop("learning_rate")
                normalized.append(value)
            self.assertTrue(all(value == normalized[0] for value in normalized))

    def test_small_and_explicit_candidates(self):
        specification = yaml.safe_load(DEFAULT.read_text())
        settings = specification["models"]["rpg"]
        settings["grid"] = {"parameters.learning_rate": [0.0005, 0.001]}
        candidates = profiles(specification, "rpg")
        self.assertEqual(len(candidates), 2)
        settings.pop("grid")
        settings["candidates"] = [
            {"parameters.learning_rate": 0.0005},
            {"parameters.learning_rate": 0.001, "parameters.dropout": 0.4},
        ]
        candidates = profiles(specification, "rpg")
        self.assertEqual(len(candidates), 2)
        self.assertEqual(candidates[1]["parameters"]["dropout"], 0.4)

    def test_invalid_and_duplicate_candidates_are_rejected(self):
        base = yaml.safe_load(DEFAULT.read_text())
        alternatives = [
            {"grid": {}},
            {"grid": {"parameters.learning_rate": []}},
            {"grid": {"parameters.learning_rate": [0.001, 0.001]}},
            {"candidates": []},
            {"candidates": [None]},
            {"candidates": [{}, {}]},
            {"candidates": [{}], "grid": {"parameters.learning_rate": [0.001]}},
        ]
        for alternative in alternatives:
            with self.subTest(alternative=alternative):
                specification = deepcopy(base)
                settings = specification["models"]["rpg"]
                settings.pop("grid")
                settings.update(alternative)
                with self.assertRaises(ValueError):
                    profiles(specification, "rpg")

    def test_cosine_and_refit_warmup_use_original_pass_horizon(self):
        budget = {"effective_passes": 150, "max_updates": 2**63 - 1}
        runtime = {"warmup_ratio": 0.1, "warmup_passes": 6, "validation_every_updates": 2**63 - 1}
        selection = optimizer_budget(budget, runtime, 401)
        refit = optimizer_budget(budget, runtime, 802)
        self.assertEqual(refit["warmup_updates"], 2 * selection["warmup_updates"])
        self.assertEqual(refit["max_updates"], 2 * selection["max_updates"])
        self.assertEqual(learning_rate_multiplier(10, 10, 110, "cosine"), 1)
        self.assertAlmostEqual(learning_rate_multiplier(60, 10, 110, "cosine"), 0.5)
        self.assertEqual(learning_rate_multiplier(110, 10, 110, "cosine"), 0)


if __name__ == "__main__":
    unittest.main()
