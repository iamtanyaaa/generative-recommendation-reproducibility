"""Execute native RecTools/Lightning lifecycle; optional source dependencies.

Run with the pinned author checkout and RecTools/Lightning available on PYTHONPATH.
See reproduced/esasrec/README.md. Source weights are independently initialized.
"""

from __future__ import annotations

import copy
import gzip
import importlib.util
import json
import os
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from reproduced.esasrec.data import TrainingExamples, collate, prepare
from reproduced.esasrec.evaluator import evaluate
from reproduced.esasrec.model import ESASRec, sampled_softmax
from reproduced.esasrec.trainer import fit

NATIVE = all(importlib.util.find_spec(name) for name in ("rectools", "pytorch_lightning"))


@unittest.skipUnless(NATIVE, "Native RecTools 0.13, Lightning 2.5.6 and author source required")
class NativeLifecycleTests(unittest.TestCase):
    def assert_updates_close(self, actual, expected):
        for key, value in actual.items():
            if key.endswith("in_proj_bias"):
                for part, (ours, reference) in enumerate(
                    zip(value.chunk(3), expected[key].chunk(3), strict=True)
                ):
                    torch.testing.assert_close(
                        ours,
                        reference,
                        atol=3e-4 if part == 1 else 2e-6,
                        rtol=1e-5,
                        msg=f"{key}: {'QKV'[part]}",
                    )
            else:
                torch.testing.assert_close(value, expected[key], atol=2e-6, rtol=1e-5, msg=key)

    def test_independent_initialization_batches_rng_gradients_and_adam(self):
        import pandas as pd
        from pytorch_lightning import Callback, Trainer, seed_everything
        from pytorch_lightning.callbacks import ModelCheckpoint
        from rectools.dataset import Dataset
        from rectools.models import SASRecModel

        try:
            from src.models.transformers.trainer import RecallCallback, get_val_mask_func_all
            from src.models.transformers.transformer_layers.ligr import LiGRLayers
        except ModuleNotFoundError as error:
            self.skipTest(f"Pinned author source unavailable: {error}")

        torch.set_num_threads(1)
        settings = dict(dim=8, heads=1, layers=1, dropout=0.2, max_history=5, ff_multiplier=4)

        def mapped(state):
            replacements = {
                "item_model.item_net_blocks.0.ids_emb": "item_embedding",
                "pos_encoding_layer.pos_emb": "position_embedding",
                "transformer_layers.transformer_blocks": "layers",
            }
            result = {}
            for key, value in state.items():
                for original, renamed in replacements.items():
                    key = key.replace(original, renamed)
                result[key] = value.detach().clone()
            return result

        class Capture(Callback):
            def __init__(self):
                self.states, self.batches, self.grads, self.losses, self.rngs = [], [], [], [], []
                self.validation = []

            def on_train_epoch_start(self, trainer, module):
                self.states.append(mapped(module.torch_model.state_dict()))

            def on_train_batch_start(self, trainer, module, batch, index):
                self.batches.append({key: value.clone() for key, value in batch.items()})
                self.rngs.append(torch.get_rng_state().clone())

            def on_after_backward(self, trainer, module):
                self.grads.append(
                    mapped({k: p.grad for k, p in module.torch_model.named_parameters()})
                )

            def on_train_batch_end(self, trainer, module, outputs, batch, index):
                self.losses.append(float(outputs["loss"]))
                self.states.append(mapped(module.torch_model.state_dict()))

            def on_validation_epoch_end(self, trainer, module):
                if not trainer.sanity_checking:
                    self.validation.append(
                        {key: float(value) for key, value in trainer.callback_metrics.items()}
                    )

        def trainer():
            return Trainer(
                accelerator="cpu",
                devices=1,
                max_epochs=2,
                deterministic=True,
                enable_progress_bar=False,
                enable_model_summary=False,
                logger=False,
                enable_checkpointing=True,
                callbacks=[
                    RecallCallback(10, False),
                    Capture(),
                    ModelCheckpoint(
                        dirpath=Path(folder) / "native", monitor="recall@10", mode="max"
                    ),
                ],
            )

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "seq.txt"
            source.write_text(
                "\n".join(
                    f"{u} " + " ".join(str((u * 3 + i) % 20 + 1) for i in range(8))
                    for u in range(1, 13)
                )
                + "\n"
            )
            data = prepare(source, 5)
            rows = []
            for line in source.read_text().splitlines():
                user, *items = map(int, line.split())
                rows.extend([user, item, 1, pos + 1] for pos, item in enumerate(items[:-1]))
            frame = pd.DataFrame(rows, columns=["user_id", "item_id", "weight", "datetime"])
            seed_everything(32, workers=True)
            native = SASRecModel(
                n_blocks=1,
                n_heads=1,
                n_factors=8,
                dropout_rate=0.2,
                session_max_len=5,
                loss="sampled_softmax",
                n_negatives=3,
                batch_size=4,
                deterministic=True,
                get_val_mask_func=get_val_mask_func_all,
                get_trainer_func=trainer,
                transformer_layers_type=LiGRLayers,
                transformer_layers_kwargs={"ff_factors_multiplier": 4},
                use_key_padding_mask=True,
            )
            native.fit(Dataset.construct(frame))
            selected = next(
                c for c in native.fit_trainer.callbacks if isinstance(c, ModelCheckpoint)
            )
            native_checkpoint = torch.load(
                selected.best_model_path, map_location="cpu", weights_only=False
            )
            native_selected = mapped(
                {
                    key.removeprefix("torch_model."): value
                    for key, value in native_checkpoint["state_dict"].items()
                }
            )
        capture = next(c for c in native.fit_trainer.callbacks if isinstance(c, Capture))
        self.assertEqual(
            native.data_preparator.item_id_map.external_ids[1:].astype(str).tolist(),
            data["item_ids"],
        )
        seed_everything(32, workers=True)
        model = ESASRec(len(data["item_ids"]), settings)
        loader = DataLoader(
            TrainingExamples(data["train"]),
            batch_size=4,
            shuffle=True,
            collate_fn=partial(collate, length=5, items=len(data["item_ids"]), negatives=3),
        )
        config = {
            "model": settings,
            "training": dict(
                epochs=2,
                patience=50,
                batch_size=4,
                negatives=3,
                lr=0.001,
                betas=[0.9, 0.98],
                selection_metric="recall@10",
            ),
            "evaluation": dict(max_history=5, topk=[5, 10], batch_size=4),
        }
        observed = dict(
            initial=None, batches=[], rngs=[], grads=[], states=[], losses=[], reports=[]
        )
        original_init = model.initialize_training_weights
        original_step = torch.optim.Adam.step

        def initialize():
            original_init()
            observed["initial"] = copy.deepcopy(model.state_dict())

        def before_forward(module, args):
            if module.training:
                ids, candidates = args
                observed["batches"].append(
                    dict(
                        x=ids.clone(),
                        y=candidates[..., 0].clone(),
                        negatives=candidates[..., 1:].clone(),
                    )
                )
                observed["rngs"].append(torch.get_rng_state().clone())

        def compute_loss(logits, targets):
            loss = sampled_softmax(logits, targets)
            if model.training:
                observed["losses"].append(float(loss.detach()))
            return loss

        def step(optimizer, *args, **kwargs):
            observed["grads"].append(
                {key: p.grad.detach().clone() for key, p in model.named_parameters()}
            )
            result = original_step(optimizer, *args, **kwargs)
            observed["states"].append(copy.deepcopy(model.state_dict()))
            return result

        hook = model.register_forward_pre_hook(before_forward)
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch.object(model, "initialize_training_weights", initialize),
                patch("torch.optim.Adam.step", step),
                patch("reproduced.esasrec.trainer.sampled_softmax", compute_loss),
            ):
                summary = fit(
                    model,
                    loader,
                    data,
                    config,
                    Path(folder),
                    "fixture-sha",
                    lambda epoch, metrics: observed["reports"].append((epoch, metrics)),
                )
            selected = torch.load(Path(folder) / "best.pt", map_location="cpu", weights_only=True)
        hook.remove()
        for key, expected in capture.states[0].items():
            self.assertTrue(torch.equal(observed["initial"][key], expected), key)
        self.assertEqual(len(observed["batches"]), 6)
        for index, batch in enumerate(observed["batches"]):
            for key, value in batch.items():
                self.assertTrue(torch.equal(value, capture.batches[index][key]), key)
            self.assertTrue(torch.equal(observed["rngs"][index], capture.rngs[index]))
            self.assertAlmostEqual(observed["losses"][index], capture.losses[index], places=6)
            for key, gradient in observed["grads"][index].items():
                torch.testing.assert_close(
                    gradient, capture.grads[index][key], atol=5e-7, rtol=1e-4, msg=key
                )
            expected = capture.states[index + 1 + index // 3]
            self.assert_updates_close(observed["states"][index], expected)
        for (_, report), reference in zip(observed["reports"], capture.validation, strict=True):
            self.assertAlmostEqual(report["val/loss"], reference["val_loss"], places=6)
            self.assertAlmostEqual(report["val/recall@10"], reference["recall@10"], places=7)
        self.assertEqual(summary["steps"], 6)
        self.assertEqual(selected["epoch"], native_checkpoint["epoch"] + 1)
        self.assertEqual(summary["best_epoch"], selected["epoch"])
        self.assert_updates_close(selected["model_state"], native_selected)

        # Controlled plateau isolates strict ties, patience and best checkpoint;
        # the real validation sampler/loss is compared above through production fit.
        from pytorch_lightning.callbacks import EarlyStopping

        curve = [0.1, 0.1, 0.2, 0.2, 0.2, 0.3]
        stopping = EarlyStopping(monitor="recall@10", mode="max", patience=2)
        expected_best_epoch = 0
        for epoch, value in enumerate(curve, 1):
            old_best = stopping.best_score.clone()
            stop, _ = stopping._evaluate_stopping_criteria(torch.tensor(value))
            if stopping.best_score > old_best:
                expected_best_epoch = epoch
            if stop:
                expected_stop = epoch
                break
        plateau_config = copy.deepcopy(config)
        plateau_config["training"].update(epochs=len(curve), patience=2)
        plateau_reports = []
        with tempfile.TemporaryDirectory() as folder:
            values = iter(curve)
            with patch(
                "reproduced.esasrec.trainer.validate",
                side_effect=lambda *args: ({"recall@10": next(values)}, 0.0),
            ):
                summary = fit(
                    model,
                    loader,
                    data,
                    plateau_config,
                    Path(folder),
                    "fixture-sha",
                    lambda epoch, metrics: plateau_reports.append((epoch, metrics)),
                )
            selected = torch.load(Path(folder) / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(summary["epochs"], expected_stop)
        self.assertEqual(summary["best_epoch"], expected_best_epoch)
        self.assertEqual(selected["epoch"], expected_best_epoch)
        self.assertEqual(len(plateau_reports), expected_stop)

    @unittest.skipUnless(
        os.environ.get("ESASREC_FULL_BEAUTY_CHECK") == "1",
        "Set ESASREC_FULL_BEAUTY_CHECK=1 for full selected-checkpoint replay",
    )
    def test_full_beauty_native_metrics_and_production_evaluator(self):
        import pandas as pd
        from pytorch_lightning import Trainer
        from rectools.dataset import Dataset
        from rectools.metrics import NDCG, Recall, calc_metrics
        from rectools.models import SASRecModel
        from src.models.transformers.trainer import get_val_mask_func_all
        from src.models.transformers.transformer_layers.ligr import LiGRLayers

        names = ("ESASREC_AUTHOR_PROCESSED", "ESASREC_SELECTED_CHECKPOINT", "ESASREC_BEAUTY_INPUT")
        if any(not os.environ.get(name) for name in names):
            self.skipTest("Set all three ESASREC input paths for the full-checkpoint replay")
        source, weights, prepared = (Path(os.environ[name]) for name in names)
        if not (weights.exists() and prepared.exists() and (source / "holdout.csv").exists()):
            self.skipTest("Historical Beauty checkpoint, prepared input and native CSV required")
        torch.set_num_threads(4)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        data = json.loads(gzip.decompress(prepared.read_bytes()))
        interactions, holdout = (
            pd.read_csv(source / name) for name in ("train.csv", "holdout.csv")
        )
        settings = checkpoint["config"]["model"]

        def trainer():
            return Trainer(
                accelerator="cpu",
                devices=1,
                max_epochs=0,
                logger=False,
                enable_checkpointing=False,
                enable_model_summary=False,
                enable_progress_bar=False,
            )

        native = SASRecModel(
            n_blocks=settings["layers"],
            n_heads=settings["heads"],
            n_factors=settings["dim"],
            dropout_rate=settings["dropout"],
            session_max_len=settings["max_history"],
            loss="sampled_softmax",
            n_negatives=256,
            batch_size=128,
            deterministic=True,
            get_val_mask_func=get_val_mask_func_all,
            get_trainer_func=trainer,
            transformer_layers_type=LiGRLayers,
            transformer_layers_kwargs={"ff_factors_multiplier": settings["ff_multiplier"]},
            use_key_padding_mask=True,
            recommend_batch_size=256,
        )
        dataset = Dataset.construct(interactions)
        native.fit(dataset)
        replacements = {
            "item_model.item_net_blocks.0.ids_emb": "item_embedding",
            "pos_encoding_layer.pos_emb": "position_embedding",
            "transformer_layers.transformer_blocks": "layers",
        }
        state = {}
        for key in native.torch_model.state_dict():
            renamed = key
            for old, new in replacements.items():
                renamed = renamed.replace(old, new)
            state[key] = checkpoint["model_state"][renamed]
        native.torch_model.load_state_dict(state)
        users = holdout.user_id.unique()
        self.assertEqual(len(users), len(data["test"]))
        self.assertEqual(len(users), 22311)
        self.assertEqual(sum(row["target"] == -1 for row in data["test"]), 89)
        recos = native.recommend(
            users, dataset, k=10, filter_viewed=True, on_unsupported_targets="warn"
        )
        metrics = {f"recall@{k}": Recall(k=k) for k in (5, 10)}
        metrics.update({f"ndcg@{k}": NDCG(k=k, divide_by_achievable=True) for k in (5, 10)})
        reference = calc_metrics(
            metrics,
            recos,
            holdout,
            prev_interactions=interactions,
            catalog=interactions.item_id.unique(),
        )
        model = ESASRec(len(data["item_ids"]), settings).eval()
        model.load_state_dict(checkpoint["model_state"])
        for size in (128, 256):
            actual = evaluate(
                model,
                data["test"],
                {"max_history": 50, "topk": [5, 10], "batch_size": size},
                split="test",
            )
            print(
                f"Beauty full replay {len(users)} users batch={size}: native={reference}; port={actual}"
            )
            for name, value in reference.items():
                self.assertAlmostEqual(actual[name], value, places=12, msg=f"{name} batch{size}")
