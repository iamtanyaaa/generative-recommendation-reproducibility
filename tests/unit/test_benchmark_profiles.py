"""Starting recipes must depend on train only and expose unfinished integrations."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from benchmark.data import Event
from benchmark.profiles import (
    _validate_profile,
    bind_profile,
    evaluation_batch_size,
    load_profiles,
    make_plan,
    optimizer_budget,
    training_statistics,
)


class BenchmarkTuningTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_profiles()
        self.stats = {
            "events": 138723,
            "users": 20000,
            "items": 12000,
            "next_item_targets": 118723,
            "history_p50": 4,
            "history_p90": 18,
            "history_p95": 28,
            "history_max": 100,
            "within_user_repeat_fraction": 0.0,
        }

    def test_evaluation_batch_does_not_change_training_batch(self):
        profile = self.settings["datasets"]["yambda-50m"]["resolved_profiles"]["diffgrm"]
        self.assertEqual(profile["parameters"]["global_batch_size"], 1024)
        self.assertEqual(profile["runtime"]["micro_batch_cap"], 64)
        self.assertEqual(evaluation_batch_size(profile, profile["runtime"]), 8)
        runtime = {"micro_batch_cap": 64}
        self.assertEqual(evaluation_batch_size(profile, runtime), 64)
        for invalid in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "Evaluation batch"):
                evaluation_batch_size(profile, {**runtime, "evaluation_batch_size": invalid})

    def test_unprojected_rpg_plan_preserves_full_feature_dimension(self):
        profile = self.settings["datasets"]["amazon-2014-beauty"]["resolved_profiles"]["rpg"]
        profile["parameters"]["pca_dim"] = 0
        profile["tokenizer"].update(
            input_projection="none",
            pca_dim=0,
            whiten=False,
            subvector_dim=768 // profile["parameters"]["sid_positions"],
        )
        _validate_profile(profile)
        plan = make_plan("amazon-2014-beauty", "rpg", self.stats, self.settings)
        self.assertEqual(plan["tokenizer_training"]["input_projection"], "none")
        self.assertEqual(
            plan["tokenizer_training"]["subvector_dim"] * profile["parameters"]["sid_positions"],
            768,
        )
        self.assertFalse(any("PCA" in reason for reason in plan["blockers"]))

    def test_refit_transfers_each_stage_budget_without_test_selection(self):
        from benchmark.refit import refit_profile

        profiles = self.settings["datasets"]["yambda-50m"]["resolved_profiles"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, passes in (("", 0.75), ("cf", 1.25), ("backbone", 2.5)):
                directory = root / name
                directory.mkdir(exist_ok=True)
                (directory / "metrics.json").write_text(
                    json.dumps(
                        {
                            "best_effective_passes": passes,
                            "validation": {"metrics": {"warm": {"ndcg@10": 0.1}}},
                        }
                    )
                )
                (directory / "config.json").write_text(
                    json.dumps(
                        {
                            "schedule_updates": 40,
                            "batches_per_pass": 10,
                        }
                    )
                )
            for name, profile in profiles.items():
                result = refit_profile(profile, root)
                self.assertEqual(result["budget"]["effective_passes"], 0.75)
                self.assertEqual(result["schedule_budget"]["effective_passes"], 4)
                self.assertNotIn("phase", profile)
                if name == "setrec":
                    self.assertEqual(result["cf_training"]["effective_passes"], 1.25)
                    self.assertEqual(
                        result["cf_training"]["schedule_budget"]["effective_passes"], 4
                    )
                if name == "epic":
                    self.assertEqual(result["stages"]["backbone"]["effective_passes"], 2.5)
                    self.assertEqual(result["stages"]["adapter"]["effective_passes"], 0.75)
                if name in {"tiger", "maskgr"}:
                    self.assertEqual(result["tokenizer"]["collision_suffix_size"], 16384)
                with self.assertRaisesRegex(ValueError, "refit checkpoint"):
                    refit_profile(result, root)
            (root / "metrics.json").write_text(
                json.dumps(
                    {
                        "best_effective_passes": 1,
                        "validation": {"metrics": {"warm": {"ndcg@10": 0}}},
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "zero/nonfinite"):
                refit_profile(profiles["esasrec"], root)

    def test_exposed_knobs_bind_to_actual_auxiliary_stages(self):
        profiles = self.settings["datasets"]["yambda-50m"]["resolved_profiles"]
        tiger = deepcopy(profiles["tiger"])
        tiger["parameters"].update(tokenizer_learning_rate=0.002, commitment_weight=0.7)
        bound = bind_profile(tiger)
        self.assertEqual(bound["tokenizer"]["learning_rate"], 0.002)
        self.assertEqual(bound["tokenizer"]["commitment_weight"], 0.7)
        epic = deepcopy(profiles["epic"])
        epic["parameters"].update(
            backbone_learning_rate=0.004, learning_rate=0.005, weight_decay=0.02
        )
        bound = bind_profile(epic)
        self.assertEqual(bound["stages"]["backbone"]["learning_rate"], 0.004)
        self.assertEqual(bound["stages"]["adapter"]["learning_rate"], 0.005)
        self.assertEqual(bound["stages"]["adapter"]["weight_decay"], 0.02)
        setrec = deepcopy(profiles["setrec"])
        setrec["parameters"].update(cf_dim=256, semantic_queries=2)
        bound = bind_profile(setrec)
        self.assertEqual(bound["cf_training"]["dim"], 256)
        self.assertEqual(bound["architecture"]["n_query"], 3)
        self.assertEqual(bound["batch_layout"]["history_tokens_per_item"], 3)
        _validate_profile(bound)
        self.assertNotEqual(setrec["cf_training"]["dim"], 256)

    def test_budget_counts_windows_and_prevents_premature_stopping(self):
        runtime = self.settings["runtime"]
        result = optimizer_budget({"effective_passes": 20, "max_updates": 150000}, runtime, 558)
        self.assertEqual(result["max_updates"], 11160)
        self.assertEqual(result["validate_every_updates"], 140)
        self.assertEqual(result["earliest_stopping_update"], 558)
        fractional = optimizer_budget({"effective_passes": 1.5, "max_updates": 100}, runtime, 3)
        self.assertEqual(fractional["max_updates"], 5)
        self.assertIsInstance(fractional["max_updates"], int)
        with self.assertRaisesRegex(ValueError, "Warmup"):
            optimizer_budget(
                {"effective_passes": 1, "max_updates": 10}, {**runtime, "warmup_ratio": 1}, 3
            )

    def test_statistics_preserve_repeats_and_count_only_train_prefix_targets(self):
        stats = training_statistics(
            [Event(1, 2, 1), Event(1, 2, 2), Event(1, 3, 3), Event(2, 7, 4)]
        )
        self.assertEqual((stats["events"], stats["users"], stats["items"]), (4, 2, 3))
        self.assertEqual(stats["next_item_targets"], 2)
        self.assertEqual(stats["history_p90"], 2)
        self.assertEqual(stats["within_user_repeat_fraction"], 0.25)

    def test_all_four_datasets_and_models_resolve_without_claiming_readiness(self):
        before = deepcopy(self.settings)
        for dataset in self.settings["datasets"]:
            for model in self.settings["models"]:
                plan = make_plan(dataset, model, self.stats, self.settings)
                self.assertFalse(plan["ready_for_training"])
                self.assertTrue(plan["blockers"])
                self.assertEqual(plan["selection"]["split"], "validation")
                self.assertEqual(
                    plan["tuning"]["trials_per_model_dataset"],
                    1,
                )
                if dataset not in {
                    "yambda-50m",
                    "amazon-2014-beauty",
                    "amazon-2023-video-games",
                    "yelp",
                } or model in {
                    "esasrec",
                    "maskgr",
                    "rpg",
                }:
                    self.assertTrue(plan["budget"]["requires_native_batch_binding"])
                else:
                    self.assertFalse(plan["budget"]["requires_native_batch_binding"])
        self.assertEqual(self.settings, before)

    def test_rpg_plan_counts_native_windows_instead_of_targets(self):
        lengths = [1, 2, 50, 51, 53]
        events = [
            Event(user, index % 300 + 1, index)
            for user, length in enumerate(lengths, 1)
            for index in range(length)
        ]
        stats = training_statistics(events)
        self.assertEqual(stats["rpg_native_windows"]["50"], 6)
        plan = make_plan("amazon-2014-beauty", "rpg", stats, self.settings)
        budget = plan["budget"]
        self.assertEqual(budget["training_examples"], 6)
        self.assertEqual(budget["supervised_targets_per_pass"], sum(lengths) - len(lengths))
        self.assertEqual(budget["max_updates"], 100)
        self.assertFalse(budget["requires_native_batch_binding"])

    def test_dataset_overrides_are_explicit_and_warmup_is_bounded(self):
        small = make_plan("amazon-2014-beauty", "esasrec", self.stats, self.settings)
        large = make_plan("yambda-50m", "esasrec", self.stats, self.settings)
        self.assertEqual(small["parameters"]["dim"], 64)
        self.assertEqual(large["parameters"]["dim"], 256)
        self.assertEqual(large["feature_policy"], "ids_only")
        self.assertLess(small["budget"]["warmup_updates"], small["budget"]["max_updates"])
        self.assertLess(small["budget"]["warmup_updates"], 10000)

    def test_batch_math_rejects_silent_global_batch_changes(self):
        automatic = make_plan("yelp", "rpg", self.stats, self.settings)
        self.assertLessEqual(automatic["runtime"]["microbatch_rows_if_one_target_per_row"], 64)
        self.assertEqual(
            automatic["runtime"]["microbatch_rows_if_one_target_per_row"]
            * automatic["runtime"]["gradient_accumulation"],
            automatic["parameters"]["global_batch_size"],
        )
        plan = make_plan("yelp", "rpg", self.stats, self.settings, world_size=4, accumulation=2)
        self.assertEqual(plan["runtime"]["microbatch_rows_if_one_target_per_row"], 8)
        configured = deepcopy(self.settings)
        configured["runtime"].update(world_size=4, gradient_accumulation=2)
        plan = make_plan("yelp", "rpg", self.stats, configured)
        self.assertEqual(plan["runtime"]["microbatch_rows_if_one_target_per_row"], 8)
        with self.assertRaisesRegex(ValueError, "divide exactly"):
            make_plan("yelp", "rpg", self.stats, self.settings, world_size=3)

    def test_tokenizer_support_and_pca_rank_use_only_training_catalog(self):
        settings = deepcopy(self.settings)
        settings["datasets"]["yelp"]["resolved_profiles"] = {}
        stats = {**self.stats, "items": 100, "next_item_targets": 500}
        plan = make_plan("yelp", "rpg", stats, settings)
        self.assertEqual(plan["parameters"]["codebook_size"], 2)
        self.assertEqual(plan["parameters"]["pca_dim"], 96)
        tiny = make_plan("yelp", "rpg", {**stats, "items": 3}, settings)
        self.assertEqual(tiny["parameters"]["pca_dim"], 0)
        self.assertTrue(any("too small" in reason for reason in tiny["blockers"]))

    def test_yelp_profiles_bind_business_text_and_fixed_native_geometry(self):
        profiles = self.settings["datasets"]["yelp"]["resolved_profiles"]
        self.assertEqual(
            set(profiles),
            {"rpg", "diffgrm", "tiger", "esasrec", "epic", "setrec", "llada_rec", "maskgr"},
        )
        for name, profile in profiles.items():
            self.assertEqual(
                profile["features"]["source"],
                "item_ids_only" if name == "esasrec" else "shared_business_text",
            )
            plan = make_plan("yelp", name, self.stats, self.settings)
            self.assertFalse(any("integration pending" in b for b in plan["blockers"]))
            self.assertEqual(plan["tuning"]["candidates"], {})
        invalid = deepcopy(profiles["rpg"])
        invalid["features"]["recipe"] = "product_title_brand_categories_description_v1"
        with self.assertRaisesRegex(ValueError, "feature policy"):
            _validate_profile(invalid)

    def test_yambda_profile_values_and_source_hash_are_consumed(self):
        plan = make_plan("yambda-50m", "rpg", self.stats, self.settings)
        self.assertEqual(plan["parameters"]["global_batch_size"], 1024)
        self.assertEqual(plan["parameters"]["max_history"], 100)
        self.assertRegex(plan["dataset_profile"]["sha256"], r"^[a-f0-9]{64}$")
        self.assertTrue(plan["architecture"])
        changed = deepcopy(self.settings)
        changed["datasets"]["yambda-50m"]["resolved_profiles"]["rpg"]["parameters"][
            "learning_rate"
        ] = 0.0007
        self.assertEqual(
            make_plan("yambda-50m", "rpg", self.stats, changed)["parameters"]["learning_rate"],
            0.0007,
        )

    def test_yambda_content_policy_is_never_silently_replaced(self):
        plan = make_plan("yambda-50m", "tiger", self.stats, self.settings)
        self.assertEqual(plan["feature_policy"], "fit_catalog_mean")
        self.assertTrue(any("audio" in reason for reason in plan["blockers"]))
        with self.assertRaisesRegex(ValueError, "two items"):
            make_plan("yelp", "tiger", {**self.stats, "items": 1}, self.settings)

    def test_expanded_sid_lengths_and_dense_candidate_memory_are_explicit(self):
        expected = {
            "rpg": 100,
            "esasrec": 200,
            "tiger": 201,
            "llada_rec": 204,
            "diffgrm": 100,
            "setrec": 250,
            "epic": 204,
            "maskgr": 255,
        }
        for model, length in expected.items():
            plan = make_plan("yambda-50m", model, self.stats, self.settings)
            self.assertEqual(plan["sequence_layout"]["encoder_tokens_excluding_prompt"], length)
        esas = make_plan("yambda-50m", "esasrec", self.stats, self.settings)
        self.assertEqual(esas["runtime"]["microbatch_rows_if_one_target_per_row"], 8)
        self.assertEqual(esas["parameters"]["negatives"], 512)
        self.assertEqual(
            esas["sequence_layout"]["sampled_candidate_embedding_bytes_fp32"],
            8 * 200 * 513 * 256 * 4,
        )
        self.assertEqual(esas["tuning"]["candidates"], {})
        self.assertEqual(esas["parameters"]["max_history"], 200)

    def test_model_and_tokenizer_geometry_stay_synchronized_after_train_caps(self):
        stats = {**self.stats, "items": 100, "next_item_targets": 500}
        for name in ("rpg", "diffgrm"):
            plan = make_plan("yambda-50m", name, stats, self.settings)
            tokenizer, params = plan["tokenizer_training"], plan["parameters"]
            self.assertEqual(tokenizer["codebook_size"], params["codebook_size"])
            self.assertEqual(tokenizer["pca_dim"], params["pca_dim"])
            self.assertEqual(
                tokenizer["subvector_dim"] * params["sid_positions"], params["pca_dim"]
            )
        tiger = make_plan("yambda-50m", "tiger", stats, self.settings)
        self.assertTrue(any("3x256" in blocker for blocker in tiger["blockers"]))

    def test_profiles_reject_incompatible_heads_and_truncated_maskgr_target(self):
        profiles = self.settings["datasets"]["yambda-50m"]["resolved_profiles"]
        invalid = deepcopy(profiles["esasrec"])
        invalid["parameters"]["heads"] = 3
        with self.assertRaisesRegex(ValueError, "attention dimensions"):
            _validate_profile(invalid)
        invalid = deepcopy(profiles["maskgr"])
        invalid["architecture"]["max_tokens"] = 250
        with self.assertRaisesRegex(ValueError, "masked target"):
            _validate_profile(invalid)
        # Native T5 d_model=128 / num_heads=6 is legal because d_kv is independent.
        _validate_profile(profiles["tiger"])

    def test_audio_dimension_and_stage_budgets_are_not_silently_inherited(self):
        with self.assertRaisesRegex(ValueError, "audio dimension"):
            make_plan(
                "yambda-50m",
                "rpg",
                self.stats,
                self.settings,
                feature_statistics={"dimension": 768},
            )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            make_plan(
                "yambda-50m",
                "rpg",
                self.stats,
                self.settings,
                feature_statistics={"dimension": 128, "finite": False},
            )
        epic = make_plan("yambda-50m", "epic", self.stats, self.settings)
        stages = epic["stages"]
        self.assertGreater(
            stages["backbone"]["budget"]["max_updates"], stages["adapter"]["budget"]["max_updates"]
        )
        self.assertTrue(stages["adapter"]["backbone_frozen"])
        setrec = make_plan("yambda-50m", "setrec", self.stats, self.settings)
        self.assertIsNone(setrec["tokenizer_training"])
        self.assertEqual(setrec["cf_training"]["fit_scope"], "train_only")
        self.assertNotIn("beta_selection_split", setrec["cf_training"])
        self.assertEqual(setrec["parameters"]["beta"], 0.5)

    def test_grid_budget_allows_initialization_and_updates_on_small_catalogs(self):
        plan = make_plan("yambda-50m", "maskgr", self.stats, self.settings)
        tokenizer = plan["tokenizer_training"]
        batches = (self.stats["items"] + tokenizer["batch_size"] - 1) // tokenizer["batch_size"]
        self.assertGreaterEqual(tokenizer["max_epochs"] * batches, tokenizer["max_updates"] + 8)
        self.assertEqual(plan["architecture"]["loss_reduction"], "weight_mean")
        self.assertEqual(plan["architecture"]["unmasking_type"], "top-prob")

    def test_expanded_suffix_is_yambda_only_and_planning_still_rejects_overflow(self):
        for dataset, settings in self.settings["datasets"].items():
            for name in ("tiger", "maskgr"):
                profile = settings["resolved_profiles"][name]
                size = profile["tokenizer"].get("collision_suffix_size", 256)
                self.assertEqual(size, 16384 if dataset == "yambda-50m" else 256)
                self.assertEqual(profile["parameters"]["codebook_size"], 256)
        for name in ("tiger", "maskgr"):
            for missing, blocked in ((11462, False), (16383, False), (16384, True)):
                plan = make_plan(
                    "yambda-50m",
                    name,
                    self.stats,
                    self.settings,
                    feature_statistics={"dimension": 128, "missing_train_items": missing},
                )
                self.assertEqual(
                    any("collision suffix capacity" in value for value in plan["blockers"]), blocked
                )
            invalid = deepcopy(self.settings["datasets"]["yambda-50m"]["resolved_profiles"][name])
            invalid["dataset"] = "yelp"
            with self.assertRaisesRegex(ValueError, "Yambda variant"):
                _validate_profile(invalid)


if __name__ == "__main__":
    unittest.main()
