"""Preference Discerning parity and end-to-end checks.

Set TIGER_PREFERENCE_SOURCE to the pinned upstream checkout for numerical source checks.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from reproduced.tiger.data import (
    PreferenceExamples,
    collate,
    digest,
    preference_texts,
    prepare_preference,
)
from reproduced.tiger.decoding import preference_beam_search
from reproduced.tiger.evaluator import evaluate_preference
from reproduced.tiger.model import create_preference_model
from reproduced.tiger.prepare import build_preference_sids
from reproduced.tiger.run import load_config
from reproduced.tiger.tokenizer import PreferenceRQVAE, preference_catalog_codes
from reproduced.tiger.trainer import train_preference

ROOT = Path(__file__).resolve().parents[2]
SOURCE = os.environ.get("TIGER_PREFERENCE_SOURCE")


def config():
    return load_config(
        ROOT / "configs/experiments/reproduction/tiger_preference_discerning.yaml", "beauty"
    )


def source_functions(relative: str, names: set[str], namespace: dict):
    tree = ast.parse((Path(SOURCE) / relative).read_text())
    tree.body = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    exec(compile(tree, relative, "exec"), namespace)
    return namespace


def upstream_rq():
    # A private package namespace avoids touching sys.path or importing the upstream launcher.
    root = Path(SOURCE) / "ID_generation/models"
    package = types.ModuleType("tiger_parity_source")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location("tiger_parity_source.RQ_VAE", root / "RQ_VAE.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RQVAE


class PreferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_profiles_match_dataset_specific_source(self):
        beauty = config()
        sports = load_config(
            ROOT / "configs/experiments/reproduction/tiger_preference_discerning.yaml", "sports"
        )
        toys = load_config(
            ROOT / "configs/experiments/reproduction/tiger_preference_discerning.yaml", "toys"
        )
        self.assertEqual(beauty["evaluation"]["beam_size"], 30)
        self.assertFalse(sports["model"]["initialize_codebooks"])
        self.assertEqual(sports["training"]["learning_rate"], 0.0001)
        self.assertEqual(toys["model"]["d_model"], 196)
        self.assertEqual(toys["evaluation"]["beam_size"], 10)

    def test_recent_sequence_split_includes_empty_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [
                {"reviewerID": "u", "asin": str(i % 5), "unixReviewTime": i, "overall": 5}
                for i in range(30)
            ]
            reviews, metadata = root / "reviews.jsonl", root / "metadata.jsonl"
            reviews.write_text("\n".join(json.dumps(row) for row in rows))
            metadata.write_text(
                "\n".join(json.dumps({"asin": str(i), "title": str(i)}) for i in range(5))
            )
            settings = {**config()["data"], "require_paper_counts": False}
            manifest = prepare_preference(reviews, metadata, root / "out", settings, {})
            train = [
                json.loads(line) for line in (root / "out/train.jsonl").read_text().splitlines()
            ]
            test = json.loads((root / "out/test.jsonl").read_text())
            self.assertEqual(manifest["examples"]["train"], 18)
            self.assertEqual(train[0]["history_item_ids"], [])
            self.assertEqual(train[0]["target_item_id"], "0")
            self.assertEqual(len(test["history_item_ids"]), 19)
            self.assertEqual(test["history_item_ids"], [str(i % 5) for i in range(10, 29)])

    def test_tokens_empty_history_and_eos(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "train.jsonl"
            p.write_text(json.dumps({"history_item_ids": [], "target_item_id": "a"}) + "\n")
            ds = PreferenceExamples(p, ["a"], torch.tensor([[0, 1, 2, 1]]), 258)
            batch = collate([ds[0]])
            self.assertEqual(batch["input_ids"][0, :2].tolist(), [1025, 0])
            self.assertEqual(batch["attention_mask"].sum().item(), 1)
            self.assertEqual(batch["labels"].tolist(), [[1, 258, 515, 770, 1025]])

    def test_codebook_initialization_and_tying(self):
        books = torch.randn(3, 256, 128)
        model = create_preference_model(config()["model"], books)
        torch.testing.assert_close(model.shared.weight[1:769], books.flatten(0, 1))
        self.assertIs(model.shared.weight, model.lm_head.weight)
        self.assertEqual(model.config.eos_token_id, 1025)
        self.assertEqual(len(model.encoder.block), 6)
        self.assertEqual(model.shared.weight[769, 0].item(), 0)
        self.assertEqual(model.shared.weight[769, 1].item(), 1)
        toys = {
            **config()["model"],
            "d_model": 196,
            "d_ff": 32,
            "num_layers": 1,
            "num_decoder_layers": 1,
        }
        projected = create_preference_model(toys, books)
        out = projected(
            input_ids=torch.tensor([[1, 257, 513, 770, 1025]]),
            labels=torch.tensor([[1, 257, 513, 770, 1025]]),
        )
        self.assertTrue(torch.isfinite(out.loss))
        self.assertEqual(projected.shared(torch.tensor([1])).shape, (1, 196))

    def test_collision_suffix_is_one_based_and_rejects_eos_overlap(self):
        model = PreferenceRQVAE(4, [8], 4, 3, 256, 0, 0.25)
        with patch.object(
            model, "quantize", return_value=(None, torch.zeros(3, 3, dtype=torch.long), None)
        ):
            codes = preference_catalog_codes(model, torch.randn(3, 4))
        self.assertEqual(codes[:, -1].tolist(), [1, 2, 3])
        with patch.object(
            model, "quantize", return_value=(None, torch.zeros(256, 3, dtype=torch.long), None)
        ):
            with self.assertRaisesRegex(ValueError, "overlaps EOS"):
                preference_catalog_codes(model, torch.randn(256, 4))

    def test_beam_matches_hf_four_token_generation(self):
        model = create_preference_model(
            {
                **config()["model"],
                "d_model": 8,
                "d_ff": 16,
                "num_layers": 1,
                "num_decoder_layers": 1,
                "initialize_codebooks": False,
            }
        )
        model.eval()
        inputs = torch.tensor([[1, 257, 513, 770, 1025]])
        expected = model.generate(
            input_ids=inputs,
            attention_mask=inputs.ne(0),
            num_beams=10,
            num_return_sequences=10,
            max_new_tokens=4,
        )[:, 1:5]
        expected = torch.nn.functional.pad(expected, (0, 4 - expected.shape[1]))
        actual = preference_beam_search(model, inputs, inputs.ne(0), 10)
        torch.testing.assert_close(actual[0], expected)

    def test_invalid_compaction_and_batch_mean_denominator(self):
        sids = torch.tensor([[0, 0, 0, 1], [1, 0, 0, 1]])
        model = torch.nn.Linear(1, 1)
        tokens = sids + torch.tensor([1, 257, 513, 769])
        examples = [(torch.tensor([1025]), torch.tensor([1]), 0)] * 3

        def generate(_model, inputs, _mask, width):
            out = torch.zeros(len(inputs), width, 4, dtype=torch.long)
            if len(inputs) == 2:
                out[:, 1] = tokens[0]  # Invalid top1 is removed, hit becomes rank1.
            return out

        with patch("reproduced.tiger.decoding.preference_beam_search", side_effect=generate):
            metrics = evaluate_preference(
                model,
                examples,
                sids,
                {"batch_size": 2, "beam_size": 10, "topk": [5, 10]},
                torch.device("cpu"),
                False,
                False,
            )
        self.assertEqual(metrics["recall@10"], 0.5)
        self.assertAlmostEqual(metrics["user_weighted_recall@10"], 2 / 3)
        self.assertEqual(metrics["ndcg@10"], 0.5)
        self.assertTrue(model.training)

    def test_rq_training_decoder_selection_and_reload(self):
        torch.manual_seed(0)
        cfg = config()
        cfg["data"]["require_paper_counts"] = False
        cfg["rqvae"].update(input_dim=4, hidden_dims=[8], latent_dim=4, dropout=0)
        cfg["rqvae_training"].update(epochs=1, batch_size=64, checkpoint_every=1)
        cfg["model"].update(d_model=4, d_ff=8, num_layers=1, num_decoder_layers=1)
        cfg["training"].update(batch_size=2, use_amp=False, warmup_steps=1)
        cfg["dataset"]["training_steps"] = 4
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ids = [str(i) for i in range(300)]
            np.savez(
                root / "embeddings.npz",
                item_ids=np.array(ids),
                embeddings=np.random.default_rng(0).normal(size=(300, 4)).astype(np.float32),
            )
            sid_path = build_preference_sids(
                root / "embeddings.npz", root, cfg, torch.device("cpu"), lambda *args: None
            )
            self.assertEqual(json.loads((root / "sids.json").read_text())["suffix_base"], 1)
            with np.load(sid_path) as artifact:
                self.assertEqual(artifact["standardizer_mean"].shape, (4,))
            data = root / "data"
            data.mkdir()
            (data / "catalog.json").write_text(json.dumps({"item_ids": ids}))
            (data / "manifest.json").write_text(
                json.dumps({"profile": cfg["profile"], "settings": cfg["data"]})
            )
            for split in ("train", "validation", "test"):
                (data / f"{split}.jsonl").write_text(
                    "\n".join(
                        json.dumps({"history_item_ids": [ids[i]], "target_item_id": ids[i + 1]})
                        for i in range(4)
                    )
                )
            out = root / "train"
            out.mkdir()
            records = []
            result = train_preference(
                sid_path,
                data,
                out,
                cfg,
                torch.device("cpu"),
                lambda *args: records.append(args),
                None,
                False,
            )
            self.assertEqual(result["completed_steps"], 4)
            self.assertTrue(any(series.startswith("validation/") for series, *_ in records))
            state = torch.load(out / "best.pt", weights_only=True)
            self.assertIn("scheduler", state["training_state"])
            self.assertIn("scaler", state["training_state"])
            metrics = json.loads((out / "selected_metrics.json").read_text())
            self.assertIn(digest(out / "best.pt"), json.dumps(metrics))
            reloaded = root / "evaluation"
            reloaded.mkdir()
            checked = train_preference(
                sid_path,
                data,
                reloaded,
                cfg,
                torch.device("cpu"),
                lambda *args: None,
                out / "best.pt",
                True,
            )
            self.assertEqual(result["metrics"], checked["metrics"])
            # A valid checkpoint cannot authorize a changed tokenizer bundle.
            sidecar = sid_path.with_suffix(".json")
            original_metadata = sidecar.read_text()
            metadata = json.loads(original_metadata)
            metadata["sid_sha256"] = "0" * 64
            sidecar.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "SID profile/hash mismatch"):
                train_preference(
                    sid_path,
                    data,
                    reloaded,
                    cfg,
                    torch.device("cpu"),
                    lambda *args: None,
                    out / "best.pt",
                    True,
                )
            sidecar.write_text(original_metadata)
            metadata = json.loads(original_metadata)
            metadata["rqvae_checkpoint_sha256"] = "0" * 64
            sidecar.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "RQ checkpoint does not match"):
                train_preference(
                    sid_path,
                    data,
                    reloaded,
                    cfg,
                    torch.device("cpu"),
                    lambda *args: None,
                    out / "best.pt",
                    True,
                )
            sidecar.write_text(original_metadata)

    @unittest.skipUnless(SOURCE, "Set TIGER_PREFERENCE_SOURCE for optional pinned-source checks")
    def test_rq_outputs_losses_and_all_parameter_gradients_match_source(self):
        original = upstream_rq()(8, [12, 10], 6, 3, 7, 0)
        local = PreferenceRQVAE(8, [12, 10], 6, 3, 7, 0, 0.25)
        for book in original.quantization_layer.codebooks:
            book.data.normal_()
        state = {
            key.replace("quantization_layer.", ""): value
            for key, value in original.state_dict().items()
        }
        local.load_state_dict(state)
        x0 = torch.randn(9, 8, requires_grad=True)
        x1 = x0.detach().clone().requires_grad_(True)
        reconstruction, residuals, codes, _, indices = original(x0)
        expected = (
            torch.nn.functional.mse_loss(reconstruction, x0)
            + torch.nn.functional.mse_loss(residuals.detach(), codes)
            + 0.25 * torch.nn.functional.mse_loss(residuals, codes.detach())
        )
        actual = local(x1)
        torch.testing.assert_close(actual["codes"], indices)
        torch.testing.assert_close(actual["loss"], expected)
        expected.backward()
        actual["loss"].backward()
        torch.testing.assert_close(x0.grad, x1.grad)
        for name, parameter in original.named_parameters():
            local_parameter = dict(local.named_parameters())[
                name.replace("quantization_layer.", "")
            ]
            torch.testing.assert_close(parameter.grad, local_parameter.grad)

    @unittest.skipUnless(SOURCE, "Set TIGER_PREFERENCE_SOURCE for optional pinned-source checks")
    def test_metadata_and_input_tokens_match_source(self):
        import tqdm

        ns = source_functions(
            "ID_generation/preprocessing/data_process.py",
            {"list_to_str", "clean_text", "feature_process", "meta_map"},
            {"html": __import__("html"), "re": __import__("re"), "tqdm": tqdm},
        )
        rows = [
            {
                "asin": "a",
                "title": " A &amp; <b>B</b>\nC ",
                "brand": "Brand",
                "price": 3.5,
                "categories": [["Beauty"]],
            },
            {"asin": "b", "title": "Next"},
        ]
        expected = ns["meta_map"](
            {row["asin"]: row for row in rows},
            {"a": "1", "b": "2"},
            config()["data"]["text_fields"],
            False,
        )
        texts = preference_texts(rows, {"a", "b"}, config()["data"]["text_fields"])
        self.assertEqual([texts["a"], texts["b"]], [expected["1"], expected["2"]])
        namespace = source_functions("utils.py", {"expand_id"}, {})
        namespace.update(np=np)
        source_functions(
            "GenRet/load_data.py",
            {"pad_sequence", "pad_sequence_attention", "generate_input_sequence"},
            namespace,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            path.write_text(json.dumps({"history_item_ids": ["a", "b"], "target_item_id": "a"}))
            sids = torch.tensor([[0, 1, 2, 1], [1, 3, 2, 1]])
            ds = PreferenceExamples(path, ["a", "b"], sids, 258)
            inputs, labels, _ = ds[0]
            expected_input, attention, expected_labels, _ = namespace["generate_input_sequence"](
                1025, [1, 2, 1], {1: sids[0].tolist(), 2: sids[1].tolist()}, 258, add_user_emb=False
            )
            np.testing.assert_array_equal(inputs.numpy(), expected_input)
            np.testing.assert_array_equal(inputs.ne(0).numpy(), np.array(attention).astype(bool))
            self.assertEqual(labels.tolist(), expected_labels)


if __name__ == "__main__":
    unittest.main()
