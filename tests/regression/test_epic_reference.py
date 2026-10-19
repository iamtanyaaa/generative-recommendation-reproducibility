"""Numerical comparisons with content-pinned external EPIC author sources.

Set SIDREC_EPIC_SOURCE to the downloaded author source root. Tests never download
or alter sys.path. Original author definitions run with explicit dependencies.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import unittest
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from logging import getLogger
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from reproduced.epic.model import (
    AuthorBackbone,
    AuthorEPIC,
    AuthorRecipe,
    EPICConfig,
    create_backbone,
    fuse_catalog_scores,
    soft_embeddings,
)
from reproduced.llada_rec import model as native
from reproduced.llada_rec.backbone import modeling_llada as native_backbone

ROOT = Path(__file__).resolve().parents[2]


def definitions(path, bindings):
    tree = ast.parse(path.read_text())
    tree.body = [
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *[node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))],
    ]
    ast.fix_missing_locations(tree)
    namespace = dict(bindings)
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


@unittest.skipUnless(os.environ.get("SIDREC_EPIC_SOURCE"), "External EPIC author source required")
class EPICReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(os.environ["SIDREC_EPIC_SOURCE"])
        manifest = json.loads((ROOT / "reproduced/sources.json").read_text())["epic"]
        for path, checksum in manifest["source_files"].items():
            if hashlib.sha256((cls.source / path).read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Author source differs: {path}")
        base = definitions(cls.source / "genrec/model.py", {"nn": nn})["AbstractModel"]
        backbone_namespace = definitions(
            cls.source / "LLaDA/modeling_llada.py", dict(vars(native_backbone))
        )
        bindings = dict(vars(native))
        bindings.update(
            {
                name: backbone_namespace[name]
                for name in ("LLaDAModelLM", "ModuleType", "init_weights")
            }
        )
        bindings.update(
            nn=nn,
            F=F,
            np=np,
            math=math,
            dataclass=dataclass,
            combinations=combinations,
            getLogger=getLogger,
            AbstractModel=base,
            log=lambda *a, **k: None,
        )
        cls.author = definitions(cls.source / "genrec/models/LLaDARec/model.py", bindings)[
            "LLaDARec"
        ]

    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def models(self, adapter=True, dropout=0.0):
        config = yaml.safe_load((self.source / "genrec/default.yaml").read_text())
        config.update(
            yaml.safe_load((self.source / "genrec/models/LLaDARec/config.yaml").read_text())
        )
        config.update(
            yaml.safe_load(
                (
                    self.source / f"configs/{'epic' if adapter else 'lladarec'}/beauty.yaml"
                ).read_text()
            )
        )
        config.update(
            device=torch.device("cpu"),
            accelerator=SimpleNamespace(is_main_process=False),
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=2,
            max_item_seq_len=5,
            dropout_rate=dropout,
            num_beams=5,
            val_num_beams=5,
            item_arch_hidden_dim=8,
            item_arch_gate_hidden=4,
            item_arch_candidate_topk=6,
            item_arch_loss_max_bucket=6,
            item_arch_transition_recent_k=2,
        )
        items = [f"i{i}" for i in range(9)]
        codes = torch.tensor(
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [1, 1, 1, 1],
                [2, 2, 2, 2],
                [3, 3, 3, 3],
                [0, 1, 2, 3],
                [0, 1, 3, 2],
                [1, 2, 3, 0],
                [3, 0, 1, 2],
            ]
        )
        tokenizer = SimpleNamespace(
            n_digit=4,
            vocab_size=19,
            padding_token=0,
            eos_token=17,
            mask_token=18,
            ignored_label=-100,
            item2tokens=dict(zip(items, (codes + torch.arange(4) * 4 + 1).tolist())),
        )
        catalog = SimpleNamespace(n_items=10, item2id={item: i + 1 for i, item in enumerate(items)})
        torch.manual_seed(2024)
        expected = type(self).author(deepcopy(config), catalog, tokenizer)
        expected.llada.config.use_cache = False
        torch.manual_seed(2024)
        backbone = create_backbone(config, items, codes, 4, torch.device("cpu"))
        actual = (
            AuthorEPIC(
                backbone,
                EPICConfig(hidden_dim=8, candidate_budget=6, recent_k=2, gate_hidden_dim=4),
                4,
                AuthorRecipe(),
            )
            if adapter
            else AuthorBackbone(backbone, AuthorRecipe())
        )
        if adapter:
            pairs = {
                "head_embedding": "item_arch_digit_emb",
                "tuple_encoder": "item_arch_tuple_encoder",
                "query_encoder": "item_arch_query_encoder",
                "gate": "item_arch_gate",
                "pair_projection": "item_arch_pair_proj",
                "pair_output": "item_arch_pair_out",
                "pair_scale": "item_arch_pair_alpha",
                "history_gru": "item_arch_history_cell",
                "history_scale": "item_arch_history_alpha",
                "transition": "item_arch_transition_mlp",
                "transition_scale": "item_arch_transition_alpha",
                "recency_bias": "item_arch_transition_recency_bias",
                "residual_scale": "item_arch_residual_alpha",
            }
            state = actual.state_dict()
            for key in state:
                head, _, suffix = key.partition(".")
                if head in pairs:
                    torch.testing.assert_close(
                        state[key],
                        expected.state_dict()[pairs[head] + ("." + suffix if suffix else "")],
                        atol=0,
                        rtol=0,
                    )
            self.pairs = pairs
            for name, parameter in expected.named_parameters():
                parameter.requires_grad_(name.startswith("item_arch_"))
        for key, value in backbone.state_dict().items():
            torch.testing.assert_close(value, expected.state_dict()[key], atol=0, rtol=0)
        return expected, actual

    def test_tuple_corruption_and_pretraining_loss_gradients(self):
        expected, actual = self.models(False)
        ids = torch.tensor([[1, 6, 11, 16], [18, 18, 11, 18]])
        mask = ids.eq(18)
        probability = torch.full_like(ids, 0.75, dtype=torch.float32)
        torch.manual_seed(83)
        reference = expected._soft_diffusion_embeddings(ids, mask, probability)
        torch.manual_seed(83)
        local = soft_embeddings(
            actual.backbone, actual.tuples, ids, mask, probability, actual.recipe
        )
        torch.testing.assert_close(reference, local, atol=0, rtol=0)
        batch = dict(
            input_ids=torch.tensor([[0, 0, 1, 3, 6], [0, 4, 3, 7, 8]]),
            labels=torch.tensor([[7], [9]]),
        )
        torch.manual_seed(91)
        reference = expected(batch)
        reference.loss.backward()
        torch.manual_seed(91)
        local = actual(batch)
        local.loss.backward()
        for field in ("loss", "his_mask_loss", "target_mask_loss"):
            torch.testing.assert_close(
                getattr(reference, field), getattr(local, field), atol=1e-6, rtol=1e-6
            )
        for name, p in expected.named_parameters():
            q = actual.backbone.get_parameter(name)
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-6)

    def test_hybrid_weight_uses_only_reachable_guide_candidates(self):
        expected, actual = self.models(True)
        guide = torch.randn(2, 4, 19) * 3
        scores = torch.randn(2, len(actual.catalog.tokens))
        scores[:, :3] = -torch.inf
        reference = expected._subset_catalog_preselection_scores(scores, guide, None)
        local = fuse_catalog_scores(scores, guide, actual.catalog.tokens, actual.recipe)
        torch.testing.assert_close(reference, local, atol=0, rtol=0)

    def test_training_dropout_matches_the_frozen_author_backbone(self):
        expected, actual = self.models(True, dropout=0.1)
        expected.train()
        actual.train()
        self.assertTrue(actual.backbone.training)
        self.assertTrue(
            all(not parameter.requires_grad for parameter in actual.backbone.parameters())
        )
        batch = dict(
            input_ids=torch.tensor([[0, 0, 1, 3, 6], [0, 4, 3, 7, 8]]),
            labels=torch.tensor([[7], [9]]),
        )
        torch.manual_seed(123)
        reference = expected(batch)
        torch.manual_seed(123)
        local = actual(batch)
        for field in ("loss", "his_mask_loss", "target_mask_loss"):
            torch.testing.assert_close(
                getattr(reference, field), getattr(local, field), atol=1e-6, rtol=1e-6
            )

    def test_frontier_loss_global_feedback_and_empty_fallback(self):
        expected, actual = self.models(True)
        with torch.no_grad():
            expected.item_arch_gate[-1].bias.fill_(0.5)
            actual.gate[-1].bias.fill_(0.5)
            expected.item_arch_history_alpha.fill_(0.3)
            actual.history_scale.fill_(0.3)
        hidden = torch.randn(2, 4, 16)
        logits = torch.randn(2, 4, 19)
        target = torch.tensor([[1, 6, 18, 18], [1, 6, 18, 18]])
        history = torch.tensor([[0, 0, 1, 3, 6], [0, 4, 3, 7, 8]])
        labels = torch.tensor([6, 7])
        reference = expected._item_architecture_forward(
            hidden,
            logits,
            target,
            target.eq(18),
            target_index=expected.item_id2catalog_index[labels],
            history_ids=expected.item_id2tokens[history].flatten(1),
        )
        conditioned = actual.refine_logits(logits, hidden, target, history)
        loss, frontier = actual.item_loss(conditioned, labels, target.eq(18))
        self.assertEqual(int(frontier), 2)
        self.assertGreater(float(loss.detach()), 0)
        torch.testing.assert_close(reference.loss, loss, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(reference.logits, conditioned.logits, atol=1e-6, rtol=1e-6)
        reference.loss.backward()
        loss.backward()
        for name, parameter in actual.named_parameters():
            if name.startswith("backbone.") or parameter.grad is None:
                continue
            head, _, suffix = name.partition(".")
            reference_name = self.pairs[head] + ("." + suffix if suffix else "")
            torch.testing.assert_close(
                parameter.grad, expected.get_parameter(reference_name).grad, atol=1e-6, rtol=1e-6
            )
        # PAD is absent from tuple feasibility, but only MASK receives feedback.
        padded = torch.tensor([[0, 6, 18, 18], [1, 0, 18, 18]])
        with torch.no_grad():
            padded_reference = expected._item_architecture_forward(
                hidden,
                logits,
                padded,
                padded.eq(18),
                history_ids=expected.item_id2tokens[history].flatten(1),
                decode=True,
            )
            padded_local = actual.refine_logits(logits, hidden, padded, history)
        torch.testing.assert_close(
            padded_reference.logits, padded_local.logits, atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(
            padded_local.logits[padded.eq(0)], logits[padded.eq(0)], atol=0, rtol=0
        )
        dead = torch.tensor([[1, 7, 18, 18], [1, 6, 9, 13]])
        indices, valid, counts, _ = expected._item_arch_candidate_indices(logits, dead)
        support = actual.select_candidates(dead, logits)
        torch.testing.assert_close(indices, support.indices, atol=0, rtol=0)
        torch.testing.assert_close(valid, support.valid, atol=0, rtol=0)
        torch.testing.assert_close(counts, support.counts, atol=0, rtol=0)
        self.assertTrue(counts.eq(len(expected.valid_item_tuples)).all())
        # Two colliding items yield one tuple hypothesis, not a two-item frontier.
        collision = actual.select_candidates(torch.tensor([[1, 5, 9, 13]]), logits[:1])
        self.assertEqual(int(collision.counts[0]), 1)

    def test_author_trainer_update_budget_tail_and_validation_selection(self):
        import sys
        import tempfile
        import time
        from collections import OrderedDict, defaultdict

        from torch.utils.data import DataLoader
        from tqdm import tqdm
        from transformers.optimization import get_scheduler

        from reproduced.epic.trainer import train

        class TinyLoss(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(0.3))

            def forward(self, batch):
                loss = (
                    (self.weight * batch["input_ids"].float() - batch["labels"].float())
                    .square()
                    .mean()
                )
                return SimpleNamespace(loss=loss, his_mask_loss=loss, target_mask_loss=loss)

        batches = DataLoader(
            [dict(input_ids=torch.tensor([i]), labels=torch.tensor([i + 1])) for i in range(5)],
            batch_size=2,
            shuffle=False,
        )
        accelerator = SimpleNamespace(
            is_main_process=True,
            num_processes=1,
            prepare=lambda *values: values,
            init_trackers=lambda **kwargs: None,
            backward=lambda loss: loss.backward(),
            log=lambda *args, **kwargs: None,
        )
        utils = definitions(self.source / "genrec/utils.py", {})
        author_trainer = definitions(
            self.source / "genrec/trainer.py",
            dict(
                math=math,
                os=os,
                sys=sys,
                time=time,
                OrderedDict=OrderedDict,
                defaultdict=defaultdict,
                getLogger=getLogger,
                np=np,
                torch=torch,
                clip_grad_norm_=torch.nn.utils.clip_grad_norm_,
                AdamW=torch.optim.AdamW,
                tqdm=tqdm,
                get_scheduler=get_scheduler,
                get_total_steps=utils["get_total_steps"],
                config_for_log=lambda value: value,
                get_file_name=lambda *a, **k: "tiny",
                redact_path=str,
                log=lambda *a, **k: None,
                Evaluator=lambda *a: None,
            ),
        )["Trainer"]
        expected = TinyLoss()
        actual = TinyLoss()
        with tempfile.TemporaryDirectory() as temporary:
            config = dict(
                result_dir=temporary,
                ckpt_dir="ckpts",
                run_time="tiny",
                accelerator=accelerator,
                steps=3,
                epochs=999,
                gradient_accumulation_steps=2,
                warmup_ratio=0.1,
                lr=0.003,
                weight_decay=0.01,
                max_grad_norm=1.0,
                eval_interval=1,
                patience=16,
                val_metric="ndcg@5",
                val_topk=[5],
                use_ddp=False,
            )
            trainer = author_trainer(config, expected, None)
            reference_states = []
            trainer.evaluate = lambda *a, **k: {"ndcg@5": float(len(reference_states) + 1)}
            trainer.save_model = lambda: reference_states.append(expected.weight.detach().clone())
            trainer.fit(batches, batches)
            settings = dict(
                max_updates=3,
                max_epochs=1,
                gradient_accumulation=2,
                warmup_ratio=0.1,
                lr=0.003,
                weight_decay=0.01,
                max_grad_norm=1.0,
                eval_every_epochs=1,
                patience=16,
            )
            states = []
            result = train(
                actual,
                batches,
                settings,
                torch.device("cpu"),
                validate=lambda: {"ndcg@5": float(len(states) + 1)},
                save_best=lambda *a: states.append(actual.weight.detach().clone()),
                report=lambda *a: None,
            )
            self.assertEqual(result["updates"], 3)
            self.assertEqual(result["epochs"], 2)
            self.assertEqual(len(states), len(reference_states))
            torch.testing.assert_close(
                torch.stack(states), torch.stack(reference_states), atol=0, rtol=0
            )

    def test_unique_sid_item_metrics_and_first_hit_match_author(self):
        from collections import defaultdict

        from reproduced.epic.decoding import RecommendationBatch
        from reproduced.epic.evaluator import evaluate

        expected, actual = self.models(True)
        tokenizer = expected.tokenizer
        tokenizer.item2id = expected.dataset.item2id
        evaluator = definitions(
            self.source / "genrec/evaluator.py", dict(torch=torch, defaultdict=defaultdict)
        )["Evaluator"]
        reference = evaluator(
            dict(evaluation_target="item", topk=[1, 5], val_topk=[5], metrics=["recall", "ndcg"]),
            tokenizer,
        )
        # Colliding item, invalid tuple, a duplicated singleton, and an actual hit.
        predictions = expected.item_id2tokens[
            torch.tensor([[1, 3, 3, 7, 4], [5, 6, 7, 8, 9]])
        ].clone()
        predictions[1, 0] = 0
        labels = torch.tensor([[1], [7]])
        vectors = reference.calculate_metrics(predictions, labels, "test")
        items, _ = actual.resolution_catalog.resolve(predictions)
        result = evaluate(
            [dict(labels=labels)],
            lambda batch: RecommendationBatch(
                items, torch.zeros_like(items, dtype=torch.float32), predictions, {}
            ),
            [1, 5],
            torch.device("cpu"),
        )
        for name, values in vectors.items():
            self.assertAlmostEqual(result[name], float(values.mean()), places=7)

    def test_adapter_conditioning_loss_gradients_and_hybrid_decoding(self):
        expected, actual = self.models(True)
        # Exercise every zero-start residual and a learned signed feedback gate.
        with torch.no_grad():
            expected.item_arch_pair_alpha.fill_(0.2)
            actual.pair_scale.fill_(0.2)
            expected.item_arch_history_alpha.fill_(0.3)
            actual.history_scale.fill_(0.3)
            expected.item_arch_transition_alpha.fill_(0.4)
            actual.transition_scale.fill_(0.4)
            expected.item_arch_gate[-1].weight.fill_(0.1)
            actual.gate[-1].weight.fill_(0.1)
        batch = dict(
            input_ids=torch.tensor([[0, 0, 1, 3, 6], [0, 4, 3, 7, 8]]),
            labels=torch.tensor([[7], [9]]),
            split="test",
        )
        torch.manual_seed(91)
        reference = expected(batch)
        reference.loss.backward()
        torch.manual_seed(91)
        local = actual(batch)
        local.loss.backward()
        for field in ("loss", "his_mask_loss", "target_mask_loss", "item_arch_loss"):
            local_field = "item_loss" if field == "item_arch_loss" else field
            torch.testing.assert_close(
                getattr(reference, field), getattr(local, local_field), atol=1e-6, rtol=1e-6
            )
        for name, parameter in actual.named_parameters():
            if name.startswith("backbone."):
                self.assertIsNone(parameter.grad)
                continue
            head, _, suffix = name.partition(".")
            reference_name = self.pairs[head] + ("." + suffix if suffix else "")
            reference_grad = expected.get_parameter(reference_name).grad
            if reference_grad is None:
                self.assertIsNone(parameter.grad)
            else:
                torch.testing.assert_close(parameter.grad, reference_grad, atol=1e-6, rtol=1e-6)
        expected.eval()
        actual.eval()
        captured_scores = []
        source_fusion = expected._subset_catalog_preselection_scores

        def capture_scores(*args):
            scores = source_fusion(*args)
            captured_scores.append(scores)
            return scores

        expected._subset_catalog_preselection_scores = capture_scores
        reference = expected.generate(batch, 5)
        local = actual.generate(batch, 5, 5)
        torch.testing.assert_close(reference, local.sids, atol=0, rtol=0)
        torch.testing.assert_close(
            captured_scores[0].topk(5, sorted=True).values, local.scores, atol=1e-6, rtol=1e-6
        )
        self.assertEqual(local.trace["num_model_calls"], 5)
