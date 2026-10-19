"""Compare RPG with the pinned external source, without downloads or path changes.

Set SIDREC_RPG_SOURCE to the checkout recorded in reproduced/sources.json.
"""

import ast
import hashlib
import json
import os
import tempfile
import unittest
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from transformers import GPT2Config, GPT2Model

from reproduced.rpg.data import AmazonReviews2014
from reproduced.rpg.evaluator import Evaluator
from reproduced.rpg.model import RPG
from reproduced.rpg.tokenizer import RPGTokenizer
from reproduced.rpg.utils import clean_text, get_config

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.environ.get("SIDREC_RPG_SOURCE"), "External author checkout required")
class RPGReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(os.environ["SIDREC_RPG_SOURCE"])
        manifest = json.loads((ROOT / "reproduced/sources.json").read_text())["rpg"]
        for entry in manifest["files"].values():
            for origin in (entry, *entry.get("additional_sources", [])):
                content = (cls.source / origin["source_path"]).read_bytes()
                if hashlib.sha256(content).hexdigest() != origin["source_sha256"]:
                    raise ValueError(f"Author source differs: {origin['source_path']}")

    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def definitions(self, relative, **bindings):
        path = self.source / relative
        tree = ast.parse(path.read_text())
        tree.body = [
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *[node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))],
        ]
        ast.fix_missing_locations(tree)
        namespace = {
            "torch": torch,
            "nn": nn,
            "F": F,
            "np": np,
            "Dataset": Dataset,
            "GPT2Config": GPT2Config,
            "GPT2Model": GPT2Model,
            **bindings,
        }
        exec(compile(tree, str(path), "exec"), namespace)
        return namespace

    def test_initialization_loss_gradients_and_both_retrievers(self):
        base = self.definitions("genrec/model.py")["AbstractModel"]
        author = self.definitions("genrec/models/RPG/model.py", AbstractModel=base)["RPG"]
        config = get_config(
            "RPG",
            "AmazonReviews2014",
            str(ROOT / "configs/experiments/reproduction/rpg_beauty.yaml"),
            None,
        )
        config.update(
            device="cpu",
            n_embd=12,
            n_head=3,
            n_inner=24,
            n_layer=1,
            n_codebook=2,
            codebook_size=4,
            num_beams=2,
            n_edges=3,
            propagation_steps=3,
            chunk_size=2,
        )
        dataset = SimpleNamespace(n_items=5, item2id={f"i{i}": i for i in range(1, 5)})
        tokenizer = SimpleNamespace(
            n_digit=2,
            codebook_size=4,
            vocab_size=10,
            max_token_seq_len=3,
            eos_token=9,
            ignored_label=-100,
            item2tokens={f"i{i}": (i, i + 4) for i in range(1, 5)},
            log=lambda message: None,
        )
        torch.manual_seed(2024)
        reference = author(deepcopy(config), dataset, tokenizer)
        torch.manual_seed(2024)
        local = RPG(deepcopy(config), dataset, tokenizer)
        self.assertEqual(set(reference.state_dict()), set(local.state_dict()))
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(value, local.state_dict()[name], rtol=0, atol=0)
        batch = dict(
            input_ids=torch.tensor([[1, 2, 3], [2, 3, 0]]),
            attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]),
            seq_lens=torch.tensor([3, 2]),
            labels=torch.tensor([[2, 3, 4], [3, 4, -100]]),
        )
        torch.manual_seed(42)
        expected = reference(batch).loss
        expected.backward()
        torch.manual_seed(42)
        actual = local(batch).loss
        actual.backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for name, param in local.named_parameters():
            torch.testing.assert_close(
                param.grad, dict(reference.named_parameters())[name].grad, rtol=0, atol=0
            )
        local.eval()
        reference.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                local(batch, return_loss=False).final_states,
                reference(batch, return_loss=False).final_states,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(local.generate(batch, 2), reference.generate(batch, 2))
            local.generate_w_decoding_graph = reference.generate_w_decoding_graph = True
            torch.manual_seed(2024)
            expected, visits = reference.generate(batch, 2)
            torch.manual_seed(2024)
            actual, actual_visits = local.generate(batch, 2)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual_visits.cpu(), visits, rtol=0, atol=0)
            torch.testing.assert_close(local.adjacency, reference.adjacency, rtol=0, atol=0)

    def test_chronology_metadata_splits_and_all_tokenization_windows(self):
        base = self.definitions("genrec/dataset.py")["AbstractDataset"]
        author_data = self.definitions(
            "genrec/datasets/AmazonReviews2014/dataset.py",
            AbstractDataset=base,
            defaultdict=defaultdict,
            tqdm=lambda iterable: iterable,
            clean_text=clean_text,
        )["AmazonReviews2014"]
        reference, local = (
            author_data.__new__(author_data),
            AmazonReviews2014.__new__(AmazonReviews2014),
        )
        reviews = [("u", "later", 2), ("u", "first", 1), ("u", "tie", 1)]
        self.assertEqual(local._get_item_seqs(reviews), reference._get_item_seqs(reviews))
        for obj in (reference, local):
            obj.log = lambda *args: None
            obj.all_item_seqs = {"short": list(range(1, 6)), "long": list(range(1, 61))}
        metadata = {
            "i": {
                "title": "A &amp; B.",
                "price": 2.5,
                "brand": "Brand",
                "categories": [["Beauty", "Care"]],
                "description": "Description.",
            }
        }
        self.assertEqual(
            local._extract_meta_sentences(metadata), reference._extract_meta_sentences(metadata)
        )
        expected, actual = reference._leave_one_out(), local._leave_one_out()
        base = self.definitions("genrec/tokenizer.py")["AbstractTokenizer"]
        author_tokens = self.definitions("genrec/models/RPG/tokenizer.py", AbstractTokenizer=base)[
            "RPGTokenizer"
        ]
        tokenizers = (author_tokens.__new__(author_tokens), RPGTokenizer.__new__(RPGTokenizer))
        for tokenizer in tokenizers:
            tokenizer.config = {"max_item_seq_len": 50}
            tokenizer.item2id = {item: item for item in range(1, 61)}
            tokenizer.ignored_label = -100
        for split in ("train", "val", "test"):
            self.assertEqual(actual[split].to_dict(), expected[split].to_dict())
            for sequence in actual[split]["item_seq"]:
                example = {"item_seq": [sequence]}
                self.assertEqual(
                    tokenizers[0].tokenize_function(example, split),
                    tokenizers[1].tokenize_function(example, split),
                )

    def test_item_first_hit_metrics_match_author(self):
        author = self.definitions("genrec/evaluator.py")["Evaluator"]
        config = {"topk": [5, 10], "metrics": ["recall", "ndcg"]}
        tokenizer = SimpleNamespace(eos_token=8193, item2tokens={"i": (1,)})
        labels = torch.tensor([[1], [2], [3]])
        preds = torch.zeros(3, 10, 1, dtype=torch.long)
        preds[0, 0] = preds[0, 1] = 1
        preds[1, 7] = 2
        expected = author(config, tokenizer).calculate_metrics(preds, labels)
        actual = Evaluator(config, tokenizer).calculate_metrics(preds, labels)
        for metric in expected:
            torch.testing.assert_close(actual[metric], expected[metric], rtol=0, atol=0)

    def test_pca_training_mask_and_sid_offsets_match_author(self):
        base = self.definitions("genrec/tokenizer.py")["AbstractTokenizer"]
        author = self.definitions(
            "genrec/models/RPG/tokenizer.py", AbstractTokenizer=base, os=os, json=json
        )["RPGTokenizer"]
        embeddings = np.random.default_rng(2024).normal(size=(12, 8)).astype(np.float32)
        captured = []
        outputs = []
        for tokenizer_type in (author, RPGTokenizer):
            with tempfile.TemporaryDirectory() as directory:
                processed = Path(directory) / "processed"
                processed.mkdir()
                embeddings.tofile(processed / "sentence-t5-base.sent_emb")
                dataset = SimpleNamespace(
                    cache_dir=directory,
                    n_items=13,
                    item2id={f"i{i}": i for i in range(1, 13)},
                    split_data={"train": {"item_seq": [[f"i{i}" for i in range(1, 10)]]}},
                )
                tokenizer = tokenizer_type.__new__(tokenizer_type)
                tokenizer.config = dict(
                    sent_emb_model="sentence-transformers/sentence-t5-base",
                    sent_emb_dim=8,
                    sent_emb_pca=4,
                    n_codebook=2,
                    codebook_size=256,
                )
                tokenizer.index_factory = "OPQ2,IVF1,PQ2x8"
                tokenizer.log = lambda *args: None

                def capture(values, path, mask):
                    captured.append((values.copy(), mask.copy()))
                    codes = {f"i{i}": [i % 4, i % 4] for i in range(1, 13)}
                    Path(path).write_text(json.dumps(codes))

                tokenizer._generate_semantic_id_opq = capture
                np.random.seed(2024)
                outputs.append(tokenizer._init_tokenizer(dataset))
        np.testing.assert_array_equal(captured[0][0], captured[1][0])
        np.testing.assert_array_equal(captured[0][1], captured[1][1])
        np.testing.assert_array_equal(captured[1][1], [True] * 9 + [False] * 3)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(len(outputs[1]), 12)


if __name__ == "__main__":
    unittest.main()
