"""Compare DiffGRM against an external checkout; never download source in tests.

Set SIDREC_DIFFGRM_SOURCE to the revision pinned in reproduced/sources.json.
The tests load author definitions in isolated namespaces without changing sys.path.
"""

import ast
import hashlib
import json
import os
import pickle
import tempfile
import unittest
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator, DataLoaderConfiguration
from datasets import Dataset
from sentence_transformers.models import Dense
from torch.utils.data import DataLoader
from transformers import get_scheduler

from reproduced.diffgrm.data import AmazonReviews2014, collate_fn_train
from reproduced.diffgrm.decoding import iterative_mask_decode
from reproduced.diffgrm.evaluator import DIFF_GRMEvaluator
from reproduced.diffgrm.model import DIFF_GRM
from reproduced.diffgrm.tokenizer import DIFF_GRMTokenizer
from reproduced.diffgrm.trainer import DIFF_GRMTrainer
from reproduced.diffgrm.utils import clean_text, config_for_log, get_config, get_total_steps

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(os.environ.get("SIDREC_DIFFGRM_SOURCE"), "External author checkout required")
class DiffGRMReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(os.environ["SIDREC_DIFFGRM_SOURCE"])
        cls.manifest = json.loads((ROOT / "reproduced/sources.json").read_text())["diffgrm"]
        # Fail before executing anything if this is a different/modified source checkout.
        for entry in cls.manifest["files"].values():
            for origin in (entry, *entry.get("additional_sources", [])):
                content = (cls.source / origin["source_path"]).read_bytes()
                if hashlib.sha256(content).hexdigest() != origin["source_sha256"]:
                    raise ValueError(f"Author source differs: {origin['source_path']}")

    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def definitions(self, relative, **bindings):
        """Execute only original definitions, supplying their explicit dependencies."""
        path = self.source / relative
        tree = ast.parse(path.read_text())
        tree.body = [
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *[node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))],
        ]
        ast.fix_missing_locations(tree)
        namespace = {"torch": torch, "nn": nn, "F": F, "np": np, "Dataset": Dataset, **bindings}
        exec(compile(tree, str(path), "exec"), namespace)
        return namespace

    def test_projected_ocn_probe_and_training_gradients(self):
        config = get_config(
            "DIFF_GRM",
            "AmazonReviews2014",
            str(ROOT / "tests/fixtures/configs/diffgrm_beauty.yaml"),
            None,
        )
        config.update(
            n_embd=12,
            n_head=3,
            n_inner=24,
            codebook_size=4,
            encoder_n_layer=1,
            decoder_n_layer=1,
            max_history_len=3,
            masking_strategy="guided",
            guided_probe_kv="projected",
        )
        tokenizer = SimpleNamespace(vocab_size=19, sid_offset=3, mask_token=-1)
        torch.manual_seed(2024)
        model = DIFF_GRM(config, SimpleNamespace(), tokenizer)
        labels = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
        batch = {
            "history_sid": labels[:, None].expand(-1, 3, -1).clone(),
            "history_mask": torch.ones(2, 3, dtype=torch.bool),
            "decoder_input_ids": labels,
            "decoder_labels": labels,
        }
        projected = []
        projection = model.decoder_blocks[0].cross_attn.qkv
        handle = projection.register_forward_hook(
            lambda module, args, output: (
                projected.append(output.detach()) if args[0].shape[1] == 3 else None
            )
        )
        self.addCleanup(handle.remove)
        with patch.object(model, "forward_decoder_only", wraps=model.forward_decoder_only) as probe:
            loss = model(batch).loss
        self.assertTrue(probe.call_args.kwargs["use_cache"])
        # One projection for the probe and one for the actual training views.
        self.assertEqual(len(projected), 2)
        torch.testing.assert_close(
            projected[0].repeat(model.augment_factor, 1, 1), projected[1], rtol=1e-6, atol=1e-6
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(projection.weight.grad)
        self.assertTrue(torch.isfinite(projection.weight.grad).all())
        self.assertGreater(projection.weight.grad.abs().sum().item(), 0)

    def test_author_loss_gradients_logits_and_confidence_beam(self):
        base = self.definitions("genrec/model.py")["AbstractModel"]
        author = self.definitions("genrec/models/DIFF_GRM/model.py", AbstractModel=base)["DIFF_GRM"]
        author_decode = self.definitions("genrec/models/DIFF_GRM/beam.py")["iterative_mask_decode"]
        config = get_config(
            "DIFF_GRM",
            "AmazonReviews2014",
            str(ROOT / "tests/fixtures/configs/diffgrm_beauty.yaml"),
            None,
        )
        config.update(
            n_embd=12,
            n_head=3,
            n_inner=24,
            codebook_size=4,
            encoder_n_layer=1,
            decoder_n_layer=1,
            max_history_len=3,
            vectorized_beam_search={
                "beam_act": 4,
                "beam_max": 4,
                "top_k_final": 2,
                "neg_inf_fp32": -1e9,
                "neg_inf_fp16": -65504.0,
            },
        )
        tokenizer = SimpleNamespace(
            vocab_size=19,
            sid_offset=3,
            mask_token=-1,
            codebooks_to_item_id=lambda row: tuple(row),
        )
        torch.manual_seed(2024)
        reference = author(deepcopy(config), SimpleNamespace(), tokenizer)
        torch.manual_seed(2024)
        local = DIFF_GRM(deepcopy(config), SimpleNamespace(), tokenizer)
        self.assertEqual(set(reference.state_dict()), set(local.state_dict()))
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(value, local.state_dict()[name], rtol=0, atol=0)
        labels = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0], [0, 0, 0, 0]])
        batch = {
            "history_sid": labels[:, None].expand(-1, 3, -1).clone(),
            "history_mask": torch.tensor([[True, True, False]] * 3),
            "decoder_input_ids": labels,
            "decoder_labels": labels,
        }
        batch["history_sid"][:, -1] = -1
        torch.manual_seed(42)
        expected = reference(batch).loss
        expected.backward()
        torch.manual_seed(42)
        actual = local(batch).loss
        actual.backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for (name, param), (_, expected_param) in zip(
            local.named_parameters(), reference.named_parameters()
        ):
            with self.subTest(parameter=name):
                if expected_param.grad is None:
                    self.assertIsNone(param.grad)
                else:
                    torch.testing.assert_close(param.grad, expected_param.grad, rtol=0, atol=0)
        local.eval()
        reference.eval()
        with torch.no_grad():
            hidden = local(batch, return_loss=False).hidden_states
            expected_hidden = reference(batch, return_loss=False).hidden_states
            torch.testing.assert_close(hidden, expected_hidden, rtol=0, atol=0)
            for use_cache in (False, True):
                decoder_batch = {
                    "encoder_hidden": hidden,
                    "decoder_input_ids": labels,
                    "mask_positions": torch.ones_like(labels),
                }
                torch.testing.assert_close(
                    local.forward_decoder_only(decoder_batch, use_cache=use_cache).logits,
                    reference.forward_decoder_only(decoder_batch, use_cache=use_cache).logits,
                    rtol=0,
                    atol=0,
                )
            torch.testing.assert_close(
                iterative_mask_decode(local, hidden, 2, tokenizer),
                author_decode(reference, expected_hidden, 2, tokenizer),
                rtol=0,
                atol=0,
            )

    def test_full_beauty_initialization_and_adamw_step_match_author(self):
        base = self.definitions("genrec/model.py")["AbstractModel"]
        author = self.definitions("genrec/models/DIFF_GRM/model.py", AbstractModel=base)["DIFF_GRM"]
        config = get_config(
            "DIFF_GRM",
            "AmazonReviews2014",
            str(ROOT / "tests/fixtures/configs/diffgrm_beauty.yaml"),
            None,
        )
        tokenizer = SimpleNamespace(vocab_size=1027, sid_offset=3, mask_token=-1)
        torch.manual_seed(2024)
        reference = author(deepcopy(config), SimpleNamespace(), tokenizer)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(2024)
        local = DIFF_GRM(deepcopy(config), SimpleNamespace(), tokenizer)
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in local.parameters()), 5_602_048)
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(value, local.state_dict()[name], rtol=0, atol=0)
        labels = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
        batch = {
            "history_sid": labels[:, None].expand(-1, 50, -1).clone(),
            "history_mask": torch.ones(2, 50, dtype=torch.bool),
            "decoder_input_ids": labels,
            "decoder_labels": labels,
        }
        losses = []
        for model in (reference, local):
            torch.manual_seed(37)
            loss = model(batch).loss
            loss.backward()
            losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            torch.optim.AdamW(
                model.parameters(),
                lr=config["lr"] / config["warmup_steps"],
                weight_decay=config["weight_decay"],
            ).step()
        torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(value, local.state_dict()[name], rtol=0, atol=0)

    def test_read_only_sid_cache_matches_author_mapping_and_samples(self):
        """Check the stage boundary with collisions, offsets and truncated histories."""
        author = self.definitions(
            "genrec/models/DIFF_GRM/tokenizer.py",
            AbstractTokenizer=object,
            os=os,
            json=json,
            pickle=pickle,
        )["DIFF_GRMTokenizer"]
        config = get_config(
            "DIFF_GRM",
            "AmazonReviews2014",
            str(ROOT / "tests/fixtures/configs/diffgrm_beauty.yaml"),
            None,
        )
        config.update(force_regenerate_opq=False, sent_emb_model="sentence-t5-base")
        with tempfile.TemporaryDirectory() as directory:
            processed = Path(directory) / "processed"
            processed.mkdir()
            tag = "sentence-t5-base_pca256_OPQ4,IVF1,PQ4x8"
            codes = {"a": [0, 1, 2, 3], "b": [0, 1, 2, 3], "c": [255, 0, 128, 4]}
            (processed / f"{tag}.sem_ids").write_text(json.dumps(codes))
            np.zeros((3, 256), dtype=np.float32).tofile(
                processed / "sentence-t5-base_pca256.sent_emb"
            )
            dataset = SimpleNamespace(
                cache_dir=directory,
                category="Beauty",
                n_items=4,
                item2id={"[PAD]": 0, "a": 1, "b": 2, "c": 3},
                id_mapping={"id2item": ["[PAD]", "a", "b", "c"]},
            )
            objects = []
            for tokenizer_type, allow_fit in ((author, True), (DIFF_GRMTokenizer, False)):
                obj = tokenizer_type.__new__(tokenizer_type)
                obj.config = {**config, "allow_sid_fit": allow_fit}
                obj.dataset = dataset
                obj.id2item = dataset.id_mapping["id2item"]
                obj.item2id = dataset.item2id
                obj.sid_quantizer = "opq_pq"
                obj.index_factory = "OPQ4,IVF1,PQ4x8"
                obj.sid_offset = 3
                obj.pad_token = 0
                obj.log = lambda *args, **kwargs: None
                obj.item2tokens = obj._init_tokenizer(dataset)
                obj.tokens2item = obj._create_reverse_mapping()
                objects.append(obj)
            reference, local = objects
            self.assertEqual(local.item2tokens, reference.item2tokens)
            self.assertEqual(local.tokens2item, reference.tokens2item)
            self.assertEqual(local.cb2items, reference.cb2items)
            self.assertEqual(local.codebooks_to_item_id(codes["a"]), 2)
            history = ["a", "b", "c"] * 20
            for split in ("train", "val", "test"):
                self.assertEqual(
                    local.tokenize_function({"item_seq": history}, split),
                    reference.tokenize_function({"item_seq": history}, split),
                )

    def test_sentence_t5_dense_loading_changes_recommender_initialization(self):
        """Isolate the real 768x768 projection's RNG effect, not full encoder parity."""
        config = get_config(
            "DIFF_GRM",
            "AmazonReviews2014",
            str(ROOT / "tests/fixtures/configs/diffgrm_beauty.yaml"),
            None,
        )
        tokenizer = SimpleNamespace(vocab_size=1027, sid_offset=3, mask_token=-1)
        with tempfile.TemporaryDirectory() as directory:
            projection = Dense(768, 768, bias=False, activation_function=nn.Identity())
            projection.save(directory)
            torch.manual_seed(2024)
            warm = DIFF_GRM(deepcopy(config), SimpleNamespace(), tokenizer)
            torch.manual_seed(2024)
            before = torch.get_rng_state()
            loaded = Dense.load(directory)
            self.assertFalse(torch.equal(before, torch.get_rng_state()))
            self.assertEqual(torch.initial_seed(), 2024)
            torch.testing.assert_close(
                loaded.linear.weight, projection.linear.weight, rtol=0, atol=0
            )
            cold = DIFF_GRM(deepcopy(config), SimpleNamespace(), tokenizer)
            name = next(iter(warm.state_dict()))
            self.assertFalse(torch.equal(warm.state_dict()[name], cold.state_dict()[name]))

    def test_training_loop_matches_author_across_shuffled_epochs(self):
        """Exercise real prepare/backward/clipping/scheduling/save/reload on one CPU.

        Validation uses the same fixed score in both trainers to isolate training;
        native decoding and metric parity are covered by separate checks.
        """
        base = self.definitions("genrec/model.py")["AbstractModel"]
        author_model = self.definitions("genrec/models/DIFF_GRM/model.py", AbstractModel=base)[
            "DIFF_GRM"
        ]
        author_trainer = self.definitions(
            "genrec/models/DIFF_GRM/trainer.py",
            os=os,
            Accelerator=Accelerator,
            AdamW=torch.optim.AdamW,
            clip_grad_norm_=torch.nn.utils.clip_grad_norm_,
            get_scheduler=get_scheduler,
            get_total_steps=get_total_steps,
            get_file_name=lambda config, suffix="": config["ckpt_dir"],
            config_for_log=config_for_log,
            tqdm=lambda iterable, **kwargs: iterable,
        )["DIFF_GRMTrainer"]
        config = get_config(
            "DIFF_GRM",
            "AmazonReviews2014",
            str(ROOT / "tests/fixtures/configs/diffgrm_beauty.yaml"),
            None,
        )
        config.update(
            n_embd=12,
            n_head=3,
            n_inner=24,
            codebook_size=4,
            encoder_n_layer=1,
            decoder_n_layer=1,
            max_history_len=3,
            epochs=3,
            steps=None,
            warmup_steps=2,
            eval_start_epoch=1,
            eval_interval=1,
            use_ddp=False,
        )
        tokenizer = SimpleNamespace(vocab_size=19, sid_offset=3, mask_token=-1)
        rows = []
        for index in range(7):
            sid = torch.tensor([(index + position) % 4 for position in range(4)])
            rows.append(
                {
                    "history_sid": sid[None].expand(3, -1).clone(),
                    "history_mask": torch.ones(3, dtype=torch.bool),
                    "decoder_input_ids": sid,
                    "decoder_labels": sid,
                }
            )
        results = []
        # No DeepSpeed wrapper exists on this single-CPU path; avoid probing an
        # optional GPU backend when Accelerate unwraps the ordinary module.
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("accelerate.utils.other.is_deepspeed_available", return_value=False),
        ):
            for name, model_type, trainer_type, split_batches in (
                ("author", author_model, author_trainer, False),
                ("local", DIFF_GRM, DIFF_GRMTrainer, True),
            ):
                current = deepcopy(config)
                current["ckpt_dir"] = str(Path(directory) / name)
                current["accelerator"] = Accelerator(
                    cpu=True,
                    mixed_precision="no",
                    dataloader_config=DataLoaderConfiguration(split_batches=split_batches),
                )
                torch.manual_seed(2024)
                # Follow each pipeline's construction order, then use its real trainer.
                loader = None
                if name == "local":
                    loader = DataLoader(
                        rows, batch_size=3, shuffle=True, collate_fn=collate_fn_train
                    )
                model = model_type(current, SimpleNamespace(), tokenizer)
                if loader is None:
                    loader = DataLoader(
                        rows, batch_size=3, shuffle=True, collate_fn=collate_fn_train
                    )
                trainer = trainer_type(current, model, tokenizer)
                trainer.log = lambda *args, **kwargs: None

                def evaluate(dataloader, split="val"):
                    # Iteration also consumes the validation loader's native RNG draw.
                    list(dataloader)
                    return {"weighted_score": 0.5}

                trainer.evaluate = evaluate
                trace = []

                def record(module, inputs, output):
                    trace.append(
                        (inputs[0]["decoder_labels"].clone(), output.loss.detach().clone())
                    )

                model.register_forward_hook(record)
                val = DataLoader(rows, batch_size=3, shuffle=False, collate_fn=collate_fn_train)
                with patch("reproduced.diffgrm.trainer.tqdm", lambda iterable, **kwargs: iterable):
                    selection = trainer.fit(loader, val)
                results.append(
                    (
                        trace,
                        deepcopy(current["accelerator"].unwrap_model(trainer.model).state_dict()),
                        torch.get_rng_state(),
                        selection,
                    )
                )
        expected, actual = results
        self.assertEqual(len(actual[0]), 9)
        self.assertEqual(actual[3], expected[3])
        for (labels, loss), (expected_labels, expected_loss) in zip(actual[0], expected[0]):
            torch.testing.assert_close(labels, expected_labels, rtol=0, atol=0)
            torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        for name, value in actual[1].items():
            torch.testing.assert_close(value, expected[1][name], rtol=0, atol=0)
        self.assertTrue(torch.equal(actual[2], expected[2]))

    def test_chronology_prefix_windows_metadata_and_holdouts(self):
        base = self.definitions("genrec/dataset.py")["AbstractDataset"]
        reference_type = self.definitions(
            "genrec/datasets/AmazonReviews2014/dataset.py",
            AbstractDataset=base,
            defaultdict=defaultdict,
            tqdm=lambda iterable: iterable,
            clean_text=clean_text,
        )["AmazonReviews2014"]
        reference, local = (
            reference_type.__new__(reference_type),
            AmazonReviews2014.__new__(AmazonReviews2014),
        )
        reviews = [("u", "later", 2), ("u", "first", 1), ("u", "tie", 1)]
        self.assertEqual(local._get_item_seqs(reviews), reference._get_item_seqs(reviews))
        metadata = {
            "i": {
                "title": "A &amp; B.",
                "price": 2.5,
                "brand": "Brand",
                "categories": [["Beauty", "Care"]],
                "feature": ["X."],
                "description": "Description.",
            }
        }
        for obj in (reference, local):
            obj.log = lambda *args: None
            obj.all_item_seqs = {"short": list(range(5)), "long": list(range(60))}
        self.assertEqual(
            local._extract_meta_sentences(metadata), reference._extract_meta_sentences(metadata)
        )
        for sliding in (False, True):
            name = "_sliding_train" if sliding else "_leave_one_out"
            expected, actual = getattr(reference, name)(), getattr(local, name)()
            for split in ("train", "val", "test"):
                self.assertEqual(actual[split].to_dict(), expected[split].to_dict())
        train = local._sliding_train()["train"]["item_seq"]
        self.assertEqual(len(train), 1 + 49)
        self.assertEqual(train[-1], list(range(51)))

    def test_sid_first_hit_metrics_match_author(self):
        reference = self.definitions("genrec/models/DIFF_GRM/evaluator.py")["DIFF_GRMEvaluator"]
        config = {"topk": [5, 10], "metrics": ["recall", "ndcg"]}
        tokenizer = SimpleNamespace(pad_token=0, cb2items={}, codebooks_to_item_id=lambda row: 1)
        local, author = DIFF_GRMEvaluator(config, tokenizer), reference(config, tokenizer)
        labels = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0], [3, 3, 3, 3]])
        preds = torch.zeros(3, 10, 4, dtype=torch.long)
        preds[0, 0] = labels[0]
        preds[0, 1] = labels[0]  # A duplicate target must not earn extra DCG.
        preds[1, 7] = labels[1]
        expected, actual = (
            author.calculate_metrics(preds, labels),
            local.calculate_metrics(preds, labels),
        )
        for metric in expected:
            torch.testing.assert_close(actual[metric], expected[metric], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
