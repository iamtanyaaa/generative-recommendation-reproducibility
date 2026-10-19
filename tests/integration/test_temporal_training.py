"""Real native objectives, temporal selection and checkpoint reload on CPU fixtures."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from benchmark.adapters.epic import EPICAdapter
from benchmark.adapters.esasrec import ESASAdapter
from benchmark.adapters.factory import create_sid_adapter
from benchmark.adapters.maskgr import MaskAdapter
from benchmark.adapters.setrec import SETAdapter
from benchmark.native import native_config
from benchmark.profiles import load_profiles
from benchmark.trainer import fit, popularity_validation, score, seed_everything
from benchmark.training_data import RPGTrainingData, TrainingData, right_pad


def fixture(root):
    root.mkdir()
    rows = [(1, item * 10, item) for item in range(1, 33)] + [(1, 10, 33)]
    rows += [(2, 10, 1), (2, 20, 2), (2, 10, 3)]
    for split, values in (
        ("train", rows),
        ("validation", [(1, 20, 100), (1, 20, 101), (2, 30, 100)]),
        ("test", [(1, 30, 200), (2, 999, 200), (2, 20, 201)]),
    ):
        pq.write_table(
            pa.table(
                {
                    key: pa.array([row[index] for row in values], type=pa.int64())
                    for index, key in enumerate(("uid", "item_id", "timestamp"))
                }
            ),
            root / f"{split}.parquet",
        )


def tiny_profile(name, dataset="yambda-50m"):
    profile = deepcopy(load_profiles()["datasets"][dataset]["resolved_profiles"][name])
    params, architecture = profile["parameters"], profile["architecture"]
    profile["max_history"] = 3
    profile["budget"] = {"effective_passes": 1, "max_updates": 2}
    params.update(global_batch_size=2, learning_rate=0.001)
    if name == "esasrec":
        params.update(dim=8, layers=1, heads=2, negatives=3, dropout=0.0)
    elif name in {"llada_rec", "epic"}:
        architecture.update(d_model=8, n_layers=1, n_heads=2, n_kv_heads=2, mlp_ratio=2)
        params.update(beam_size=25)
        if name == "llada_rec":
            params.update(sid_positions=2, generation_steps=2, dropout=0.0)
        else:
            params.update(candidate_budget=8)
            architecture.update(adapter_hidden_dim=8, gate_hidden_dim=4)
    elif name == "tiger":
        architecture.update(
            d_model=8,
            d_kv=4,
            d_ff=16,
            num_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            n_positions=13,
        )
        params.update(beam_size=25, dropout=0.0)
    elif name in {"rpg", "diffgrm"}:
        architecture.update(n_embd=8, n_head=2, n_inner=16)
        params.update(sid_positions=2, dropout=0.0)
        if name == "diffgrm":
            architecture.update(encoder_n_layer=1, decoder_n_layer=1)
            params.update(beam_size=25)
        else:
            architecture.update(n_layer=1)
            architecture.update(num_beams=20, n_edges=25, propagation_steps=1)
    elif name == "maskgr":
        architecture.update(
            embedding_dim=8, n_heads=2, feedforward_dim=16, n_layers=1, max_tokens=20
        )
        params.update(beam_size=25, dropout=0.0)
    elif name == "setrec":
        params.update(cf_dim=8)
        architecture.update(projection_layers=[8])
    return profile


def tiny_t5(folder):
    import sentencepiece as spm
    from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

    folder.mkdir()
    corpus = folder / "corpus.txt"
    corpus.write_text("What would user be likely to purchase next after buying items ?;\n" * 20)
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(folder / "spiece"),
        vocab_size=40,
        hard_vocab_limit=False,
        pad_id=0,
        unk_id=2,
        bos_id=-1,
        eos_id=1,
        minloglevel=2,
    )
    tokenizer = T5Tokenizer.from_pretrained(folder, local_files_only=True, extra_ids=0)
    tokenizer.save_pretrained(folder)
    model = T5ForConditionalGeneration(
        T5Config(
            vocab_size=len(tokenizer),
            d_model=8,
            d_kv=4,
            d_ff=16,
            num_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            dropout_rate=0.0,
        )
    )
    # A plain local HF snapshot avoids importing an unrelated optional
    # DeepSpeed CPU extension through Accelerate's save_pretrained unwrap.
    model.config.save_pretrained(folder)
    torch.save(model.state_dict(), folder / "pytorch_model.bin")


class TemporalTrainingTests(unittest.TestCase):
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

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        # CLI children do not inherit torch.set_num_threads from the parent.
        cls.cpu_environment = patch.dict(
            "os.environ",
            {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )
        cls.cpu_environment.start()

    @classmethod
    def tearDownClass(cls):
        cls.cpu_environment.stop()
        torch.set_num_threads(cls.threads)

    def test_rpg_preserves_residual_dropout_and_matches_native_catalog_ranking(self):
        profiles = load_profiles()["datasets"]
        for dataset in ("amazon-2014-beauty", "amazon-2023-video-games", "yambda-50m"):
            with self.subTest(dataset=dataset):
                profile = profiles[dataset]["resolved_profiles"]["rpg"]
                config = native_config(profile)
                self.assertEqual(config["resid_pdrop"], 0.0)
                for key in ("embd_pdrop", "attn_pdrop"):
                    self.assertEqual(config[key], profile["parameters"]["dropout"])
                explicit = deepcopy(profile)
                explicit["architecture"]["resid_pdrop"] = 0.2
                self.assertEqual(native_config(explicit)["resid_pdrop"], 0.2)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            seed_everything(17)
            profile = tiny_profile("rpg", "amazon-2014-beauty")
            profile["parameters"]["dropout"] = 0.5
            training = RPGTrainingData(root, 3)
            adapter = create_sid_adapter(profile, training, "cpu", torch.randint(0, 256, (32, 2)))
            self.assertEqual(adapter.model.gpt2.h[0].mlp.dropout.p, 0.0)
            self.assertEqual(adapter.model.gpt2.h[0].attn.resid_dropout.p, 0.0)
            self.assertEqual(adapter.model.gpt2.h[0].attn.attn_dropout.p, 0.5)
            self.assertEqual(adapter.model.gpt2.drop.p, 0.5)
            histories = torch.tensor([[0, 1, 2], [0, 0, 3]])
            adapter.model.eval()
            right, lengths = right_pad(histories)
            with torch.no_grad():
                native = adapter.model.generate(
                    {
                        "input_ids": right,
                        "attention_mask": right.ne(0).long(),
                        "seq_lens": lengths,
                    },
                    n_return_sequences=5,
                ).squeeze(-1)
                expected = [[int(training.catalog[item - 1]) for item in row] for row in native]
                self.assertEqual(adapter._predict(histories, 5), expected)

    def test_diffgrm_filters_full_beam_before_topk_without_resolving_collisions(self):
        profile = tiny_profile("diffgrm", "amazon-2014-beauty")
        profile["parameters"].update(codebook_size=4, beam_size=8)
        codes = torch.tensor([[1, 0], [2, 0], [0, 1], [0, 1]])
        data = SimpleNamespace(catalog=np.array([10, 20, 30, 40]), history=3)
        adapter = create_sid_adapter(profile, data, "cpu", codes)
        self.assertEqual(adapter.model.config["dedup_strategy"], "simple")
        adapter.model.eval()

        def decoder(batch, **kwargs):
            # Raw leading beams both yield [0,0], which is outside the catalog.
            # [0,1] is ambiguous; singleton rows [1,0] and [2,0] rank lower.
            logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]] * 2)
            return SimpleNamespace(
                logits=logits.expand(len(batch["decoder_input_ids"]), -1, -1),
                past_key_values=None,
            )

        histories = torch.tensor([[0, 1, 2], [0, 0, 1]])
        with patch.object(adapter.model, "forward_decoder_only", side_effect=decoder):
            with torch.no_grad():
                self.assertEqual(adapter._predict(histories, 2), [[10, 20], [10, 20]])
                adapter.model.config["dedup_strategy"] = "none"
                self.assertEqual(adapter._predict(histories, 2), [[-1, -1], [-1, -1]])

    def test_diffgrm_evaluation_batch_preserves_native_rankings(self):
        profile = tiny_profile("diffgrm")
        profile["parameters"].update(sid_positions=4, codebook_size=8, beam_size=25)
        codes = torch.cartesian_prod(*[torch.arange(8) for _ in range(4)])
        data = SimpleNamespace(catalog=np.arange(1, len(codes) + 1), history=3)
        seed_everything(2024)
        adapter = create_sid_adapter(profile, data, "cpu", codes)
        adapter.model.eval()
        histories = torch.tensor([[1, 2, 3], [0, 4, 5], [0, 0, 6]])
        with torch.inference_mode():
            together = adapter._predict(histories, 20)
            separate = sum((adapter._predict(row[None], 20) for row in histories), [])
        self.assertEqual(together, separate)
        self.assertTrue(all(any(item > 0 for item in row) for row in together))

    def test_refit_merges_train_and_validation_without_test_targets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root / "data")
            data = root / "data"
            pq.write_table(
                pa.table(
                    {
                        "uid": [1, 2],
                        "item_id": [777, 30],
                        "timestamp": [100, 100],
                    }
                ),
                data / "validation.parquet",
            )
            original = TrainingData(data, 3, dense=False)
            final = TrainingData(data, 3, dense=False, fit_splits=("train", "validation"))
            self.assertNotIn(777, original.catalog)
            self.assertIn(777, final.catalog)
            self.assertNotIn(999, final.catalog)
            self.assertEqual(final.transitions, original.transitions + 2)
            targets = [int(final.catalog[final[index][-1] - 1]) for index in range(len(final))]
            self.assertIn(777, targets)
            with self.assertRaisesRegex(ValueError, "never test"):
                TrainingData(data, 3, dense=False, fit_splits=("train", "test"))

    def test_dense_windows_supervise_each_transition_once_and_keep_cold_slots(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            dense = TrainingData(root, 3, dense=True)
            transitions = []
            for row in dense:
                transitions.extend((int(a), int(b)) for a, b in zip(row[:-1], row[1:]) if a)
            expected = [(i, i + 1) for i in range(1, 32)] + [(32, 1), (1, 2), (2, 1)]
            self.assertCountEqual(transitions, expected)
            prefixes = TrainingData(root, 3, dense=False)
            self.assertEqual(len(prefixes), len(expected))
            self.assertEqual(dense.histories([(10, 999, 20)], "cpu").tolist(), [[1, 0, 2]])
            tokens = TrainingData(root, 3, dense=True, all_tokens=True)
            self.assertEqual(sum(int(row.ne(0).sum()) for row in tokens), 36)

    def test_popularity_uses_train_counts_and_decoder_cannot_drop_users(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            data = TrainingData(root, 3, dense=True)
            report = popularity_validation(data, root)
            self.assertEqual(report["metrics"]["warm"]["recall@10"], 1.0)
            adapter = ESASAdapter(tiny_profile("esasrec"), data, "cpu")
            with patch.object(adapter, "recommend", return_value=[]):
                with self.assertRaisesRegex(ValueError, "different number of users"):
                    score(adapter, root, "validation", 2)
            pq.write_table(
                pa.table({"uid": [1], "item_id": [999], "timestamp": [100]}),
                root / "validation.parquet",
            )
            with self.assertRaisesRegex(ValueError, "no users with history and targets"):
                fit(
                    adapter,
                    root,
                    root.parent / "no-warm",
                    dict(
                        micro_batch_cap=1,
                        warmup_ratio=0.05,
                        validation_every_updates=1,
                        patience_validations=2,
                        max_grad_norm=1.0,
                    ),
                    17,
                )

    def test_esas_accumulation_preserves_padding_denominator_and_shared_catalog_dropout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            profile = tiny_profile("esasrec")
            training = TrainingData(root, 3, dense=True)
            adapter = ESASAdapter(profile, training, "cpu")
            adapter.model.item_dropout.p = 0.3
            rows = torch.stack([training[0], training[len(training) - 1]])

            def gradients(micro):
                adapter.model.zero_grad(set_to_none=True)
                torch.manual_seed(23)
                adapter.begin_batch()
                count, total = 0, 0.0
                chunks = rows.split(micro)
                for index, chunk in enumerate(chunks):
                    numerator, denominator = adapter.objective(chunk, 0, 1)
                    numerator.backward(retain_graph=index + 1 < len(chunks))
                    count += denominator
                    total += float(numerator.detach())
                adapter.end_batch()
                return total / count, {
                    name: p.grad.clone() / count
                    for name, p in adapter.model.named_parameters()
                    if p.grad is not None
                }

            expected, expected_grad = gradients(1)
            adapter.model.zero_grad(set_to_none=True)
            torch.manual_seed(23)
            result = adapter.backward_batch(rows, 1, 0, 1)
            self.assertAlmostEqual(expected, result.loss_sum / result.weight, places=7)
            self.assertIsNone(adapter.shared_items)
            for name, parameter in adapter.model.named_parameters():
                if name in expected_grad:
                    torch.testing.assert_close(parameter.grad, expected_grad[name], rtol=0, atol=0)

            full, full_grad = gradients(2)
            accumulated, accumulated_grad = gradients(1)
            self.assertAlmostEqual(full, accumulated, places=6)
            for name in full_grad:
                torch.testing.assert_close(
                    full_grad[name], accumulated_grad[name], rtol=1e-5, atol=1e-6
                )

    def test_all_eight_native_models_train_select_reload_and_score(self):
        device = os.environ.get("SIDREC_TEST_DEVICE", "cpu")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            fixture(data)
            tiny_t5(root / "t5")
            for name in (
                "esasrec",
                "llada_rec",
                "tiger",
                "rpg",
                "diffgrm",
                "maskgr",
                "setrec",
                "epic",
            ):
                with self.subTest(model=name):
                    seed_everything(17)
                    profile = tiny_profile(name)
                    training = (
                        RPGTrainingData(data, 3)
                        if name == "rpg"
                        else TrainingData(
                            data,
                            3,
                            dense=name in {"esasrec", "maskgr"},
                            all_tokens=name == "maskgr",
                        )
                    )
                    positions = (
                        5 if name == "maskgr" else profile["parameters"].get("sid_positions", 2)
                    )
                    codes = torch.randint(0, 256, (32, positions))
                    if name == "tiger":
                        codes = torch.cat([codes, torch.ones(32, 1, dtype=torch.long)], dim=1)
                    if name == "esasrec":
                        adapter = ESASAdapter(profile, training, device)
                    elif name == "maskgr":
                        adapter = MaskAdapter(profile, training, device, codes)
                    elif name == "setrec":
                        adapter = SETAdapter(
                            profile,
                            training,
                            device,
                            torch.randn(32, 8),
                            torch.randn(32, profile["features"]["input_dim"]),
                            root / "t5",
                        )
                    elif name == "epic":
                        backbone = EPICAdapter(profile, training, device, codes, stage="backbone")
                        fit(
                            backbone,
                            data,
                            root / "epic-backbone",
                            {
                                "micro_batch_cap": 1,
                                "warmup_ratio": 0.05,
                                "validation_every_updates": 1,
                                "patience_validations": 2,
                                "max_grad_norm": 1.0,
                            },
                            17,
                            test=False,
                        )
                        adapter = EPICAdapter(
                            profile, training, device, codes, backbone=backbone.backbone
                        )
                        self.assertFalse(
                            any(p.requires_grad for p in adapter.backbone.parameters())
                        )
                    else:
                        books = torch.randn(3, 256, 8) if name == "tiger" else None
                        adapter = create_sid_adapter(
                            profile, training, device, codes, codebooks=books
                        )
                    before = {
                        key: value.clone() for key, value in adapter.model.state_dict().items()
                    }
                    runtime = {
                        "micro_batch_cap": 1,
                        "warmup_ratio": 0.05,
                        "validation_every_updates": 1,
                        "patience_validations": 2,
                        "max_grad_norm": 1.0,
                    }
                    result = fit(adapter, data, root / name, runtime, 17, test=True)
                    self.assertEqual(result["updates"], 2)
                    self.assertTrue(
                        any(
                            not torch.equal(before[key], value)
                            for key, value in adapter.model.state_dict().items()
                        )
                    )
                    saved = torch.load(root / name / "best.pt", weights_only=True)
                    self.assertTrue(np.array_equal(saved["catalog"].numpy(), training.catalog))
                    self.assertEqual(score(adapter, data, "validation", 1), result["validation"])
                    self.assertEqual(score(adapter, data, "test", 1), result["test"])

                    import io

                    from benchmark.rq1 import TargetComparison

                    observer = TargetComparison(set(map(int, training.catalog)), io.StringIO())
                    self.assertEqual(
                        score(adapter, data, "test", 1, on_user=observer), result["test"]
                    )
                    self.assertEqual(observer.report()["counts"]["matched_users"], 1)

                    curves = [
                        json.loads(row)
                        for row in (root / name / "metrics.jsonl").read_text().splitlines()
                    ]
                    self.assertEqual(len([row for row in curves if "validation" in row]), 2)
                    adapter.model.load_state_dict(saved["model"])
                    self.assertEqual(score(adapter, data, "test", 1), result["test"])
                    # Each native objective also runs a fixed-budget final phase.
                    refit_data = (
                        RPGTrainingData(data, 3, fit_splits=("train", "validation"))
                        if name == "rpg"
                        else TrainingData(
                            data,
                            3,
                            dense=name in {"esasrec", "maskgr"},
                            all_tokens=name == "maskgr",
                            fit_splits=("train", "validation"),
                        )
                    )
                    self.assertEqual(refit_data.catalog.tolist(), training.catalog.tolist())
                    adapter.data = refit_data
                    from unittest.mock import patch

                    with patch(
                        "benchmark.trainer.score", side_effect=AssertionError("Heldout access")
                    ):
                        final = fit(
                            adapter, data, root / f"{name}-fixed", runtime, 17, select=False
                        )
                    self.assertEqual(final["updates"], 2)
                    self.assertIsNone(final["validation"])
                    self.assertIsNone(final["test"])
                    self.assertTrue((root / f"{name}-fixed" / "final.pt").exists())

    def test_beauty_profiles_train_select_reload_and_score(self):
        from unittest.mock import patch

        factory = tiny_profile
        with patch(
            __name__ + ".tiny_profile", side_effect=lambda name: factory(name, "amazon-2014-beauty")
        ):
            self.test_all_eight_native_models_train_select_reload_and_score()

    def test_videogames_profiles_train_select_reload_and_score(self):
        from unittest.mock import patch

        factory = tiny_profile
        with patch(
            __name__ + ".tiny_profile",
            side_effect=lambda name: factory(name, "amazon-2023-video-games"),
        ):
            self.test_all_eight_native_models_train_select_reload_and_score()

    def test_yelp_profiles_train_select_reload_and_score(self):
        factory = tiny_profile
        with patch(__name__ + ".tiny_profile", side_effect=lambda name: factory(name, "yelp")):
            self.test_all_eight_native_models_train_select_reload_and_score()

    def test_tiger_grounding_uses_native_four_token_beams_without_requiring_eos(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            data = TrainingData(root, 3, dense=False)
            codes = torch.arange(32)[:, None].repeat(1, 4)
            adapter = create_sid_adapter(
                tiny_profile("tiger"),
                data,
                "cpu",
                codes,
                codebooks=torch.randn(3, 256, 8),
            )
            tokens = codes[1] + torch.tensor([1, 257, 513, 769])
            with patch(
                "reproduced.tiger.decoding.preference_beam_search",
                return_value=tokens[None, None].expand(1, 25, 4),
            ) as search:
                ranked = adapter._predict(torch.tensor([[1, 2, 1]]), 20)
            self.assertEqual(ranked, [[20] * 20])
            self.assertEqual(search.call_args.args[-1], 25)

    def test_native_objectives_can_memorize_two_grounded_transitions(self):
        def learn(adapter, rows, steps):
            optimizer = adapter.configure_optimizer()
            for update in range(steps):
                adapter.model.train()
                optimizer.zero_grad(set_to_none=True)
                if adapter.backward_batch(rows, len(rows), update, steps) is None:
                    continue
                torch.nn.utils.clip_grad_norm_(
                    adapter.model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root / "data")
            tiny_t5(root / "t5")
            for name in (
                "esasrec",
                "rpg",
                "diffgrm",
                "tiger",
                "llada_rec",
                "maskgr",
                "setrec",
                "epic",
            ):
                with self.subTest(model=name):
                    seed_everything(41)
                    profile = tiny_profile(name)
                    profile["parameters"].update(learning_rate=0.01, dropout=0.0)
                    data = (
                        RPGTrainingData(root / "data", 3)
                        if name == "rpg"
                        else TrainingData(
                            root / "data",
                            3,
                            dense=name in {"esasrec", "maskgr"},
                            all_tokens=name == "maskgr",
                        )
                    )
                    positions = (
                        5 if name == "maskgr" else profile["parameters"].get("sid_positions", 2)
                    )
                    codes = torch.randint(0, 256, (32, positions))
                    if name == "tiger":
                        codes = torch.cat([codes, torch.ones(32, 1, dtype=torch.long)], dim=1)
                    rows = torch.tensor([[1, 2, 1, 2], [3, 4, 3, 4]]).repeat(4, 1)
                    histories = rows[:2, :-1]
                    if name == "rpg":
                        # Native sliding windows supervise only the last position.
                        labels = torch.full_like(rows[:, :-1], -100)
                        labels[:, -1] = rows[:, -1]
                        rows = torch.stack((rows[:, :-1], labels), dim=1)
                    if name == "esasrec":
                        adapter = ESASAdapter(profile, data, "cpu")
                    elif name == "maskgr":
                        adapter = MaskAdapter(profile, data, "cpu", codes)
                    elif name == "setrec":
                        adapter = SETAdapter(
                            profile,
                            data,
                            "cpu",
                            torch.randn(32, 8),
                            torch.randn(32, 128),
                            root / "t5",
                        )
                    elif name == "epic":
                        adapter = EPICAdapter(profile, data, "cpu", codes, stage="backbone")
                    else:
                        adapter = create_sid_adapter(
                            profile,
                            data,
                            "cpu",
                            codes,
                            codebooks=torch.randn(3, 256, 8) if name == "tiger" else None,
                        )
                    learn(adapter, rows, 200)
                    if name == "epic":
                        adapter = EPICAdapter(
                            profile, data, "cpu", codes, backbone=adapter.backbone
                        )
                        learn(adapter, rows, 100)
                    adapter.model.eval()
                    adapter.prepare_evaluation()
                    with torch.no_grad():
                        ranked = adapter._predict(histories, 20)
                    self.assertEqual([ranking[0] for ranking in ranked], [20, 40])

    def test_beauty_text_cache_cli_select_refit_and_reload(self):
        self._check_beauty_text_cache_cli_select_refit_and_reload("pca")

    def test_beauty_unprojected_opq_cli_select_refit_and_reload(self):
        self._check_beauty_text_cache_cli_select_refit_and_reload("none")

    def _check_beauty_text_cache_cli_select_refit_and_reload(self, projection):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        import yaml

        from benchmark.text_features import build
        from sidrec.data.artifacts import run_pipeline
        from sidrec.data.config import Recipe, Source

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            raw.mkdir()
            items = 1024 if projection == "none" else 32
            events = items * 4 if projection == "none" else 320
            (raw / "events.csv").write_text(
                "user,item,time\n"
                + "".join(f"u,i{time % items},{time}\n" for time in range(events))
            )
            (raw / "metadata.jsonl").write_text(
                "".join(
                    json.dumps({"asin": f"i{i}", "title": f"Product {i}"}) + "\n"
                    for i in range(items)
                )
            )
            recipe = Recipe(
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
            )
            data = root / "data"
            run_pipeline(recipe, raw_dir=raw, output=data)
            encoder = root / "encoder"
            encoder.mkdir()
            (encoder / "config.json").write_text("{}")
            model = MagicMock()
            model.float.return_value = model
            vectors = np.random.default_rng(29).normal(size=(items, 768)).astype(np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            model.encode.return_value = vectors
            cache = root / "features"
            with patch.dict(
                "sys.modules",
                {
                    "sentence_transformers": SimpleNamespace(
                        SentenceTransformer=MagicMock(return_value=model)
                    )
                },
            ):
                build(data, cache, encoder, "cpu")
            profile = tiny_profile("rpg", "amazon-2014-beauty")
            profile["parameters"].update(codebook_size=2, pca_dim=2)
            profile["tokenizer"].update(
                semantic_positions=2,
                codebook_size=2,
                pca_dim=2,
                subvector_dim=1,
                max_train_items=32,
                opq_iterations=1,
                kmeans_iterations=2,
            )
            profile["runtime"].update(micro_batch_cap=1, validation_every_updates=1)
            if projection == "none":
                profile["parameters"].update(pca_dim=0, sid_positions=64, codebook_size=256)
                profile["tokenizer"].update(
                    input_projection="none",
                    pca_dim=0,
                    whiten=False,
                    subvector_dim=12,
                    semantic_positions=64,
                    codebook_size=256,
                    max_train_items=items,
                )
            config = root / "rpg.yaml"
            config.write_text(yaml.safe_dump(profile))
            run = root / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmark.run",
                    "train",
                    "--refit",
                    "--data",
                    str(data),
                    "--model",
                    "rpg",
                    "--profile",
                    str(config),
                    "--features",
                    str(cache),
                    "--device",
                    "cpu",
                    "--output",
                    str(run),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-5000:])
            self.assertIsNone(json.loads((run / "metrics.json").read_text())["test"])
            if projection == "none":
                self.assertFalse((run / "projection.npz").exists())
                self.assertFalse((run / "refit" / "projection.npz").exists())
            final = json.loads((run / "refit" / "metrics.json").read_text())
            self.assertIsNone(final["validation"])
            self.assertIsNotNone(final["test"])
            audit = json.loads((run / "refit" / "feature_audit.json").read_text())
            self.assertEqual(audit["fit_splits"], ["train", "validation"])
            self.assertEqual(audit["source"], "shared_frozen_product_text")
            saved = torch.load(run / "refit" / "final.pt", weights_only=True)
            self.assertEqual(
                saved["config"]["profile"]["feature_cache_sha256"], audit["cache_manifest_sha256"]
            )
            scored = root / "score.json"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmark.run",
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

    def test_cli_selects_on_validation_without_automatic_test_access(self):
        import yaml

        from sidrec.data.artifacts import run_pipeline
        from sidrec.data.config import Recipe, Source
        from sidrec.data.sources import checksum

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            raw.mkdir()
            (raw / "events.csv").write_text(
                "user,item,time\n"
                + "".join(f"u{time % 2},i{time % 3},{time}\n" for time in range(100))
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
            data = root / "data"
            run_pipeline(recipe, raw_dir=raw, output=data)
            before = {path.name: checksum(path) for path in data.iterdir() if path.is_file()}
            profile = tiny_profile("esasrec")
            profile["dataset"] = "fixture"
            profile["runtime"].update(micro_batch_cap=1, validation_every_updates=1)
            configuration = root / "esasrec.yaml"
            configuration.write_text(yaml.safe_dump(profile))
            run = root / "run"
            common = [sys.executable, "-m", "benchmark.run"]
            subprocess.run(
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
                check=True,
                capture_output=True,
            )
            scored = root / "reloaded.json"
            subprocess.run(
                common
                + [
                    "score-checkpoint",
                    "--data",
                    str(data),
                    "--checkpoint",
                    str(run / "best.pt"),
                    "--device",
                    "cpu",
                    "--split",
                    "validation",
                    "--output",
                    str(scored),
                ],
                check=True,
                capture_output=True,
            )
            self.assertEqual(
                json.loads(scored.read_text()),
                json.loads((run / "metrics.json").read_text())["validation"],
            )
            self.assertIsNone(json.loads((run / "metrics.json").read_text())["test"])
            final = json.loads((run / "refit" / "metrics.json").read_text())
            self.assertIsNone(final["validation"])
            self.assertIsNotNone(final["test"])
            checkpoint = torch.load(run / "refit" / "final.pt", weights_only=True)
            self.assertEqual(checkpoint["config"]["fit_splits"], ["train", "validation"])
            self.assertEqual(checkpoint["config"]["phase"], "refit")
            rq1_output = root / "rq1"
            subprocess.run(
                common
                + [
                    "score-checkpoint",
                    "--rq1",
                    "--data",
                    str(data),
                    "--checkpoint",
                    str(run / "refit" / "final.pt"),
                    "--reference-metrics",
                    str(run / "refit" / "metrics.json"),
                    "--split",
                    "test",
                    "--device",
                    "cpu",
                    "--output",
                    str(rq1_output),
                ],
                check=True,
                capture_output=True,
            )
            comparison = json.loads((rq1_output / "metrics.json").read_text())
            self.assertEqual(comparison["window"], final["test"])
            self.assertEqual(comparison["reference_check"]["status"], "passed")
            self.assertEqual(comparison["status"], "complete")
            import gzip

            with gzip.open(rq1_output / "predictions.jsonl.gz", "rt") as stream:
                exported = [json.loads(line) for line in stream]
            self.assertEqual(len(exported), final["test"]["counts"]["users"])
            self.assertTrue(all(row["next_item"] is not None for row in exported))
            self.assertEqual(checksum(run / "refit" / "final.pt"), comparison["checkpoint_sha256"])
            self.assertEqual(
                before, {path.name: checksum(path) for path in data.iterdir() if path.is_file()}
            )


if __name__ == "__main__":
    unittest.main()
