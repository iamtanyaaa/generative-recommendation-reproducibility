"""Author layer/source parity and complete native eSASRec pipeline checks."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from reproduced.esasrec.data import TrainingExamples, collate, histories, prepare
from reproduced.esasrec.evaluator import evaluate
from reproduced.esasrec.model import ESASRec, LiGRLayer, sampled_softmax
from reproduced.esasrec.trainer import fit

ROOT = Path(__file__).resolve().parents[2]
AUTHOR = (
    Path(os.environ["ESASREC_AUTHOR_SOURCE"]) if os.environ.get("ESASREC_AUTHOR_SOURCE") else None
)
RECTOOLS = (
    Path(os.environ["ESASREC_RECTOOLS_SOURCE"])
    if os.environ.get("ESASREC_RECTOOLS_SOURCE")
    else None
)


class ESASRecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = yaml.safe_load(
            (ROOT / "tests/fixtures/configs/esasrec_author_beauty.yaml").read_text()
        )

    @unittest.skipUnless(
        AUTHOR is not None
        and RECTOOLS is not None
        and (AUTHOR / "LICENSE").exists()
        and (RECTOOLS / "LICENSE").exists(),
        "Pinned author and RecTools checkouts required",
    )
    def test_pinned_source_manifest(self):
        manifest = json.loads((ROOT / "reproduced/sources.json").read_text())["esasrec"]
        for key, expected in manifest["files"].items():
            origin, filename = key.split(":", 1)
            source = (AUTHOR if origin == "author" else RECTOOLS) / filename
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), expected, key)

    def test_dense_next_item_alignment_and_uniform_accidental_hits(self):
        torch.manual_seed(17)
        batch = collate([[1, 2, 3], [3, 2]], length=4, items=3, negatives=256)
        self.assertEqual(batch["x"].tolist(), [[0, 0, 1, 2], [0, 0, 0, 3]])
        self.assertEqual(batch["y"].tolist(), [[0, 0, 2, 3], [0, 0, 0, 2]])
        self.assertTrue(batch["negatives"].eq(batch["y"].unsqueeze(-1)).any())
        self.assertGreaterEqual(int(batch["negatives"].min()), 1)
        self.assertLessEqual(int(batch["negatives"].max()), 3)

    def test_sampled_softmax_matches_rectools_column_swap_values_and_gradients(self):
        torch.manual_seed(3)
        logits = torch.randn(2, 5, 7, requires_grad=True)
        targets = torch.tensor([[0, 0, 3, 4, 5], [0, 2, 3, 4, 5]])
        reference = logits.clone()
        reference[:, :, [0, 1]] = reference[:, :, [1, 0]]
        labels = targets.ne(0).long()
        losses = nn.functional.cross_entropy(
            reference.transpose(1, 2), labels, ignore_index=0, reduction="none"
        )
        expected = losses.sum() / losses.gt(0).sum()
        actual = sampled_softmax(logits, targets)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, logits, retain_graph=True)[0],
            torch.autograd.grad(expected, logits)[0],
        )

    def test_sampled_softmax_excludes_active_fp32_zero_losses(self):
        logits = torch.tensor([[[100.0, -100.0, -100.0], [0.0, 0.0, 0.0]]], requires_grad=True)
        targets = torch.tensor([[1, 2]])
        actual = sampled_softmax(logits, targets)
        torch.testing.assert_close(actual, torch.tensor(3.0).log())
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_causality_padding_and_finite_gradients(self):
        torch.manual_seed(3)
        settings = {**self.config["model"], "dim": 8, "dropout": 0.0, "max_history": 5}
        model = ESASRec(20, settings).eval()
        first = torch.tensor([[0, 0, 1, 2, 3]])
        second = torch.tensor([[0, 0, 1, 9, 10]])
        torch.testing.assert_close(model(first)[:, :3], model(second)[:, :3])
        targets = torch.tensor([[0, 0, 2, 3, 4]])
        candidates = torch.cat([targets[..., None], torch.ones(1, 5, 3, dtype=torch.long)], -1)
        sampled_softmax(model(first, candidates), targets).backward()
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        )
        self.assertGreater(float(model.layers[0].gating_linear_1.weight.grad.abs().sum()), 0)

    def test_native_validation_pad_and_truncated_filter_vs_test_full_history(self):
        class FixedScores(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

            def catalog_scores(self, ids):
                scores = torch.tensor([10.0, 9.0, 0.0, 0.0, 8.0, 1.0])
                return scores[None].expand(ids.shape[0], -1).clone()

        settings = {"max_history": 2, "topk": [1, 3], "batch_size": 1}
        rows = [{"history": [1, 2, 3], "target": 4}]
        model = FixedScores()
        validation = evaluate(model, rows, settings, split="validation")
        test = evaluate(model, rows, settings, split="test")
        self.assertEqual(validation["recall@1"], 0)
        self.assertEqual(validation["ndcg@3"], 0.5)
        self.assertEqual(test["recall@1"], 1)
        self.assertEqual(test["ndcg@3"], 1)

    def test_outer_filters_and_model_catalog_truncation(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "seq.txt"
            source.write_text("1 1 2 3 4 5 6\n2 1 2 3 4 5 1\n3 6 7 8 9 10 11\n4 1 2 3 4 6 5\n")
            data = prepare(source, 2)
        self.assertEqual(data["stats"]["test_seen"], 1)
        self.assertEqual(data["stats"]["test_cold"], 1)
        self.assertNotIn("1", data["item_ids"])
        self.assertTrue(all(len(row) <= 3 for row in data["train"]))
        self.assertEqual(len(data["test"]), 2)

    @unittest.skipUnless(
        AUTHOR is not None
        and (AUTHOR / "src/models/transformers/transformer_layers/ligr.py").exists(),
        "Set ESASREC_AUTHOR_SOURCE to pinned upstream checkout",
    )
    def test_author_ligr_forward_and_all_parameter_gradients(self):
        # Execute ONLY two pure author classes from AST, without installing RecTools
        # or changing sys.path. This uses their actual operations, not a rewritten oracle.
        namespace = {"torch": torch, "nn": nn}
        swiglu = ast.parse(
            (AUTHOR / "src/models/transformers/transformer_layers/swiglu.py").read_text()
        )
        cls = next(node for node in swiglu.body if isinstance(node, ast.ClassDef))
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "author_swiglu", "exec"), namespace)
        namespace["init_feed_forward"] = lambda dim, mult, drop, activation, bias: namespace[
            "SwigluFeedForward"
        ](dim, dim * mult, drop, bias)
        import typing

        namespace["tp"] = typing
        tree = ast.parse(
            (AUTHOR / "src/models/transformers/transformer_layers/ligr.py").read_text()
        )
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "author_ligr", "exec"), namespace)
        torch.manual_seed(3)
        actual = LiGRLayer(8, 2, 0.0, 4)
        expected = namespace["LiGRLayer"](8, 2, 0.0, 4)
        expected.load_state_dict(actual.state_dict())
        x = torch.randn(2, 5, 8)
        mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
        out = actual(x, mask)
        ref = expected(x, mask, None)
        torch.testing.assert_close(out, ref)
        out.square().sum().backward()
        ref.square().sum().backward()
        for (_, a), (_, b) in zip(
            actual.named_parameters(), expected.named_parameters(), strict=True
        ):
            torch.testing.assert_close(a.grad, b.grad)

    @unittest.skipUnless(
        RECTOOLS is not None
        and (RECTOOLS / "rectools/models/nn/transformers/torch_backbone.py").exists(),
        "Pinned external RecTools source required",
    )
    def test_rectools_complete_backbone_forward_and_gradient_parity(self):
        import typing

        path = RECTOOLS / "rectools/models/nn/transformers/torch_backbone.py"
        namespace = {
            "torch": torch,
            "tp": typing,
            "ItemNetBase": nn.Module,
            "PositionalEncodingBase": nn.Module,
            "TransformerLayersBase": nn.Module,
            "SimilarityModuleBase": nn.Module,
        }
        tree = ast.parse(path.read_text())
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        exec(
            compile(ast.Module(body=classes, type_ignores=[]), "rectools_backbone", "exec"),
            namespace,
        )
        settings = {**self.config["model"], "dim": 8, "heads": 2, "dropout": 0.0, "max_history": 5}
        actual = ESASRec(20, settings)
        reference_parts = copy.deepcopy(actual)

        class ItemNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = reference_parts.item_embedding

            def get_all_embeddings(self):
                return self.embedding(torch.arange(21))

        class Position(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = reference_parts.position_embedding

            def forward(self, x):
                return x + self.embedding(torch.arange(x.shape[1] - 1, -1, -1))

        class Layers(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = reference_parts.layers

            def forward(self, x, timeline, attention, padding):
                for layer in self.layers:
                    x = layer(x, attention)
                return x

        class Similarity(nn.Module):
            def forward(self, x, items, candidates):
                return (items[candidates] @ x.unsqueeze(-1)).squeeze(-1)

        reference = namespace["TransformerTorchBackbone"](
            2, 0.0, ItemNet(), Position(), Layers(), Similarity(), use_key_padding_mask=True
        )
        ids = torch.tensor([[0, 0, 1, 2, 3], [0, 2, 1, 3, 4]])
        targets = torch.tensor([[0, 0, 2, 3, 4], [0, 1, 3, 4, 5]])
        candidates = torch.cat([targets[..., None], torch.full((2, 5, 3), 10)], -1)
        out = actual(ids, candidates)
        ref = reference({"x": ids}, candidates)
        torch.testing.assert_close(out, ref)
        sampled_softmax(out, targets).backward()
        sampled_softmax(ref, targets).backward()
        for parameter, expected in zip(
            actual.parameters(), reference_parts.parameters(), strict=True
        ):
            torch.testing.assert_close(parameter.grad, expected.grad)

    def test_training_selection_checkpoint_reload_and_full_catalog_evaluation(self):
        config = copy.deepcopy(self.config)
        config["model"].update(dim=8, dropout=0, max_history=5)
        config["evaluation"].update(max_history=5, topk=[5, 10])
        config["training"].update(epochs=3, patience=2, negatives=3)
        rows = [[1, 2, 3, 4], [2, 3, 4, 5], [5, 4, 3, 2]]
        data = {
            "item_ids": list(range(20)),
            "validation": [{"history": row, "target": 10} for row in rows],
        }
        from functools import partial

        loader = DataLoader(
            TrainingExamples(rows),
            batch_size=3,
            collate_fn=partial(collate, length=5, items=20, negatives=3),
        )
        model = ESASRec(20, config["model"])
        records = []
        with tempfile.TemporaryDirectory() as folder:
            summary = fit(
                model,
                loader,
                data,
                config,
                Path(folder),
                "fixture",
                lambda step, values: records.append((step, values)),
            )
            checkpoint = torch.load(Path(folder) / "best.pt", weights_only=True)
        self.assertGreaterEqual(summary["epochs"], 2)
        self.assertEqual(checkpoint["data_sha256"], "fixture")
        restored = ESASRec(20, config["model"])
        restored.load_state_dict(checkpoint["model_state"])
        measured = evaluate(restored, data["validation"], config["evaluation"], split="validation")
        self.assertEqual(measured, checkpoint["validation_metrics"])
        self.assertEqual(len(records), summary["epochs"])
        self.assertTrue(all("val/recall@10" in record[1] for record in records))
        self.assertEqual(histories([[1, 2]], 3).tolist(), [[0, 1, 2]])


if __name__ == "__main__":
    unittest.main()
