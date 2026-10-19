"""Compare with a pinned external source checkout; never download code in tests.

Set SIDREC_LLADA_SOURCE to the official checkout recorded in reproduced/sources.json.
Original model definitions use the local backbone after its source AST is checked.
"""

import ast
import hashlib
import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import Dataset

from reproduced.llada_rec import data, evaluator, model
from reproduced.llada_rec import vq as layers
from reproduced.llada_rec.quantizer import EmbeddingTokenizer

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.environ.get("SIDREC_LLADA_SOURCE"), "External author checkout required")
class LLaDARecReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(os.environ["SIDREC_LLADA_SOURCE"])
        baseline = ROOT / "reproduced/llada_rec"
        manifest = json.loads((ROOT / "reproduced/sources.json").read_text())["llada_rec"]
        for entry in manifest["files"].values():
            for origin in (entry, *entry.get("additional_sources", [])):
                content = (cls.source / origin["source_path"]).read_bytes()
                if hashlib.sha256(content).hexdigest() != origin["source_sha256"]:
                    raise ValueError(f"Author source differs: {origin['source_path']}")
        # The only backbone body differences are renamed diagnostic strings.
        for name in ("configuration_llada.py", "modeling_llada.py"):
            original = ast.parse((cls.source / "LLaDA" / name).read_text())
            local_text = (
                (baseline / "backbone" / name)
                .read_text()
                .replace("reproduced.llada_rec.backbone", "LLaDA")
            )
            local = ast.parse(local_text)
            for tree in (original, local):
                tree.body = [
                    node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                ]
            if ast.dump(original) != ast.dump(local):
                raise ValueError(f"Backbone definitions differ: {name}")

    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def definitions(self, relative, bindings):
        """Load original definitions with explicit dependencies and unchanged bodies."""
        path = self.source / relative
        tree = ast.parse(path.read_text())
        tree.body = [
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *[node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))],
        ]
        ast.fix_missing_locations(tree)
        namespace = dict(bindings)
        exec(compile(tree, str(path), "exec"), namespace)
        return namespace

    def test_weights_losses_gradients_and_beam(self):
        base = self.definitions("genrec/model.py", {"nn": torch.nn})["AbstractModel"]
        author = self.definitions(
            "genrec/models/LLaDARec/model.py",
            {**vars(model), "AbstractModel": base, "np": np, "F": F},
        )["LLaDARec"]
        config = yaml.safe_load(
            (ROOT / "tests/fixtures/configs/llada_rec_musical.yaml").read_text()
        )
        config.update(
            device=torch.device("cpu"),
            accelerator=SimpleNamespace(is_main_process=True),
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=2,
            max_item_seq_len=3,
            dropout_rate=0.0,
            num_beams=2,
        )
        catalog = SimpleNamespace(n_items=5, item2id={f"i{i}": i for i in range(1, 5)})
        tokenizer = SimpleNamespace(
            n_digit=4,
            vocab_size=19,
            padding_token=0,
            eos_token=17,
            mask_token=18,
            ignored_label=-100,
            item2tokens={f"i{i}": tuple(i + d * 4 for d in range(4)) for i in range(1, 5)},
        )
        torch.manual_seed(2024)
        expected = author(deepcopy(config), catalog, tokenizer)
        expected.llada.config.use_cache = False  # Transformers 5 compatibility, both models.
        torch.manual_seed(2024)
        actual = model.create_model(deepcopy(config), catalog, tokenizer)
        self.assertEqual(set(expected.state_dict()), set(actual.state_dict()))
        for key, value in expected.state_dict().items():
            torch.testing.assert_close(value, actual.state_dict()[key], atol=0, rtol=0)
        batch = {
            "input_ids": torch.tensor([[0, 1, 2], [2, 3, 1]]),
            "labels": torch.tensor([[3], [4]]),
        }
        torch.manual_seed(83)
        reference_loss = expected(batch)
        reference_loss.loss.backward()
        torch.manual_seed(83)
        local_loss = actual(batch)
        local_loss.loss.backward()
        for field in ("loss", "his_mask_loss", "target_mask_loss"):
            torch.testing.assert_close(
                getattr(reference_loss, field), getattr(local_loss, field), atol=0, rtol=0
            )
        for (name, p), (other_name, q) in zip(
            expected.named_parameters(), actual.named_parameters()
        ):
            self.assertEqual(name, other_name)
            if p.grad is None:
                self.assertIsNone(q.grad)
            else:
                torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
        expected.eval()
        actual.eval()
        tokens = actual.item_id2tokens[batch["input_ids"]].flatten(1)
        with torch.no_grad():
            a = expected.llada_forward(tokens, (tokens != 0).long()).logits
            b = actual.llada_forward(tokens, (tokens != 0).long()).logits
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        for steps in (1, 2, 4):
            expected.gen_steps = actual.gen_steps = steps
            with torch.no_grad():
                a = expected.generate({**batch, "split": "test"}, 2)
                b = actual.generate({**batch, "split": "test"}, 2)
            self.assertTrue(torch.equal(a, b))

    def test_vq_and_all_catalog_pca(self):
        author = self.definitions("genrec/tokenizers/MultiHeadVQVAE/layers.py", vars(layers))[
            "MultiHeadVQVAE"
        ]
        kwargs = dict(
            in_dim=8,
            num_emb_list=[4] * 4,
            e_dim=2,
            layers=[16],
            kmeans_init=False,
            sk_epsilons=[0, 0, 0, 0.003],
            sk_iters=10,
        )
        torch.manual_seed(42)
        expected = author(**kwargs)
        torch.manual_seed(42)
        actual = layers.MultiHeadVQVAE(**kwargs)
        x = torch.randn(9, 8)
        for a, b in zip(expected(x)[:3], actual(x)[:3]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        from sklearn.decomposition import PCA

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            embs = np.random.default_rng(5).normal(size=(20, 8)).astype(np.float32)
            ids = np.array([f"i{i}" for i in range(20)])
            np.save(folder / "embs.npy", embs)
            np.save(folder / "ids.npy", ids)
            tokenizer = object.__new__(EmbeddingTokenizer)
            tokenizer.config = dict(
                embeddings=str(folder / "embs.npy"),
                embedding_item_ids=str(folder / "ids.npy"),
                sent_emb_pca=4,
                sent_emb_dim=8,
            )
            catalog = SimpleNamespace(id_mapping={"id2item": ["[PAD]", *ids.tolist()]})
            np.random.seed(2024)
            expected = PCA(n_components=4, whiten=True).fit_transform(embs)
            np.random.seed(2024)
            actual = tokenizer.load_sent_emb(catalog)
            np.testing.assert_array_equal(expected, actual)

    def test_splits_metadata_and_sid_metrics(self):
        base = self.definitions("genrec/dataset.py", vars(data))["AbstractDataset"]
        author = self.definitions(
            "genrec/datasets/AmazonReviews2023/dataset.py",
            {**vars(data), "AbstractDataset": base},
        )["AmazonReviews2023"]
        config = dict(accelerator=SimpleNamespace(is_main_process=True), max_users=10)
        a = object.__new__(author)
        base.__init__(a, config)
        b = object.__new__(data.AmazonReviews2023)
        base.__init__(b, config)
        for catalog in (a, b):
            catalog.log = lambda *args, **kwargs: None  # Skip source-only logging imports.
            catalog.all_item_seqs = {"short": ["a", "b", "c"], "long": list("abc") * 12}
        for split in ("train", "val", "test"):
            self.assertEqual(
                a._leave_one_out()[split].to_dict(), b._leave_one_out()[split].to_dict()
            )
        metadata = dict(title="<b>Item</b>", features=["one", "two"], categories=[], description=[])
        self.assertEqual(a._clean_metadata(dict(metadata)), b._clean_metadata(dict(metadata)))
        self.assertIsInstance(a._leave_one_out()["test"], Dataset)
        reference = self.definitions("genrec/evaluator.py", {"torch": torch})["Evaluator"]
        config = dict(topk=[1, 5], val_topk=[1], metrics=["recall", "ndcg"])
        tok = SimpleNamespace(eos_token=None)
        preds = torch.tensor([[[1, 2], [1, 2], [3, 4], [4, 3], [2, 1]]])
        labels = torch.tensor([[3, 4]])
        a = reference(config, tok).calculate_metrics(preds, labels, "test")
        b = evaluator.Evaluator(config, tok).calculate_metrics(preds, labels, "test")
        for key in a:
            torch.testing.assert_close(a[key], b[key], atol=1e-7, rtol=1e-7)
