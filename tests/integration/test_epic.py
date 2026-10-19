"""EPIC author adapter checks and an external-artifact CLI flow."""

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def tiny_config() -> dict:
    import yaml

    config = yaml.safe_load(
        (ROOT / "configs/experiments/reproduction/epic_author_beauty.yaml").read_text()
    )
    config.update(clearml_project=None, num_workers=0)
    config["dataset"]["require_paper_counts"] = False
    config["sid"].update(codebook_size=4, sha256=None)
    config["backbone"].update(
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2,
        max_item_seq_len=4,
        dropout_rate=0.0,
        num_beams=5,
    )
    config["adapter"].update(hidden_dim=8, gate_hidden_dim=4, candidate_budget=6, recent_k=2)
    for name in ("backbone_training", "adapter_training"):
        config[name].update(batch_size=4, max_updates=2, max_epochs=3, eval_every_epochs=1)
    config["evaluation"].update(topk=[5], batch_size=3, measure_time=False)
    return config


def tiny_model():
    import torch

    from reproduced.epic.model import AuthorEPIC, AuthorRecipe, EPICConfig, create_backbone

    config = tiny_config()
    # Items 1 and 2 collide intentionally; all four heads still use four codes.
    codes = torch.tensor(
        [[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [0, 1, 2, 3]]
    )
    backbone = create_backbone(
        config["backbone"], [f"i{i}" for i in range(6)], codes, 4, torch.device("cpu")
    )
    return AuthorEPIC(backbone, EPICConfig(**config["adapter"]), 4, AuthorRecipe())


class EPICTests(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        torch.manual_seed(2024)

    def test_author_support_deduplicates_tuples_but_resolution_keeps_collisions(self) -> None:
        import torch

        model = tiny_model().eval()
        self.assertEqual(len(model.catalog.tokens), 5)
        self.assertEqual(model.item_to_tuple[1], model.item_to_tuple[2])
        resolved, counts = model.resolution_catalog.resolve(model.resolution_catalog.tokens[None])
        self.assertEqual(resolved.tolist(), [[-1, -1, 3, 4, 5, 6]])
        self.assertEqual(counts.tolist(), [[2, 2, 1, 1, 1, 1]])
        state = torch.full((1, 4), model.backbone.mask_token_id)
        logits = torch.randn(1, 4, 19)
        output = model.refine_logits(logits, torch.randn(1, 4, 16), state, torch.tensor([[1, 3]]))
        torch.testing.assert_close(output.logits, logits, rtol=0, atol=0)
        torch.testing.assert_close(output.posterior.sum(-1), torch.ones(1))

    def test_nonzero_feedback_matches_author_global_log_residual(self) -> None:
        import torch

        model = tiny_model().eval()
        model.gate[-1].bias.data.fill_(0.5)
        state = torch.tensor([[1, 18, 18, 18]])
        logits = torch.randn(1, 4, 19)
        output = model.refine_logits(logits, torch.randn(1, 4, 16), state, torch.tensor([[1, 3]]))
        codes = model.catalog.tokens[output.support.indices].transpose(1, 2)
        marginal = torch.zeros_like(logits).scatter_add(
            2, codes, output.posterior[:, None].expand_as(codes)
        )
        residual = (marginal.clamp_min(1e-12).log() - logits.log_softmax(-1)).clamp(-8, 8)
        gates = model.settings.feedback_strength * math.tanh(0.5) * state.eq(18)
        expected = logits + gates[..., None] * residual
        torch.testing.assert_close(output.logits, expected, rtol=0, atol=1e-7)
        torch.testing.assert_close(output.logits[:, 0], logits[:, 0], rtol=0, atol=0)

    def test_frozen_backbone_gradients_and_checkpoint_round_trip(self) -> None:
        import torch

        model = tiny_model().train()
        before = {key: value.detach().clone() for key, value in model.backbone.state_dict().items()}
        gate_before = model.gate[-1].weight.detach().clone()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
        batch = dict(
            input_ids=torch.tensor([[0, 1, 3, 4], [0, 2, 4, 5]]), labels=torch.tensor([[6], [3]])
        )
        output = model(batch)
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        self.assertTrue(all(p.grad is None for p in model.backbone.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(gate_before, model.gate[-1].weight))
        for key, value in model.backbone.state_dict().items():
            self.assertTrue(torch.equal(before[key], value), key)
        restored = tiny_model()
        restored.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
        model.eval()
        restored.eval()
        torch.testing.assert_close(
            model.generate(batch, 5, 5).scores,
            restored.generate(batch, 5, 5).scores,
            rtol=0,
            atol=0,
        )

    def test_evaluator_does_not_refill_invalid_or_duplicate_slots(self) -> None:
        import torch

        from reproduced.epic.decoding import RecommendationBatch
        from reproduced.epic.evaluator import evaluate

        result = RecommendationBatch(
            torch.tensor([[-1, 3, 3]]),
            torch.zeros(1, 3),
            torch.zeros(1, 3, 4),
            dict(num_invalid_sids=1, num_duplicate_items=1),
        )
        metrics = evaluate(
            [dict(labels=torch.tensor([[3]]))], lambda _: result, [3], torch.device("cpu")
        )
        self.assertEqual(metrics["recall@3"], 1)
        self.assertAlmostEqual(metrics["ndcg@3"], 1 / math.log2(3), places=6)
        self.assertAlmostEqual(metrics["fill@3"], 1 / 3)

    def test_author_pretraining_adapter_and_standalone_evaluation(self) -> None:
        import yaml

        from reproduced.epic.data import digest

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config = tiny_config()
            config_path = folder / "config.yaml"
            config_path.write_text(yaml.safe_dump(config))
            rows = []
            for user in range(6):
                sequence = [f"i{(user + offset) % 6}" for offset in range(6)]
                rows.extend(
                    dict(reviewerID=f"u{user}", asin=item, unixReviewTime=index)
                    for index, item in enumerate(sequence)
                )
            reviews = folder / "reviews.jsonl"
            reviews.write_text("".join(json.dumps(row) + "\n" for row in rows))
            sids = folder / "items.sem_ids"
            sids.write_text(
                json.dumps(
                    {
                        f"i{i}": codes
                        for i, codes in enumerate(
                            [
                                [0, 0, 0, 0],
                                [0, 0, 0, 0],
                                [1, 1, 1, 1],
                                [2, 2, 2, 2],
                                [3, 3, 3, 3],
                                [0, 1, 2, 3],
                            ]
                        )
                    }
                )
            )
            env = {
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "DS_ACCELERATOR": "cpu",
                "HF_HUB_OFFLINE": "1",
                "CLEARML_OFFLINE_MODE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }

            def run(stage: str, output: str, *extra: str | Path, success: bool = True):
                command = [
                    sys.executable,
                    "-m",
                    "reproduced.epic.run",
                    stage,
                    "--config",
                    str(config_path),
                    "--output-dir",
                    str(folder / output),
                    "--cpu",
                ]
                if stage != "prepare":
                    command += ["--data-dir", str(folder / "data"), "--sids", str(sids)]
                process = subprocess.run(
                    command + list(map(str, extra)),
                    cwd=ROOT,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=120,
                )
                if success:
                    self.assertEqual(process.returncode, 0, process.stdout)
                else:
                    self.assertNotEqual(process.returncode, 0)
                return process

            run("prepare", "data", "--source", reviews)
            original = {path: digest(path) for path in (folder / "data").iterdir()}
            run("pretrain", "backbone")
            run("train", "adapter", "--backbone-checkpoint", folder / "backbone/best.pt")
            run("evaluate", "evaluation", "--checkpoint", folder / "adapter/best.pt")
            trained = json.loads((folder / "adapter/metrics.json").read_text())
            reloaded = json.loads((folder / "evaluation/metrics.json").read_text())
            self.assertEqual(trained, reloaded)
            self.assertEqual(
                (folder / "adapter/predictions.jsonl").read_text(),
                (folder / "evaluation/predictions.jsonl").read_text(),
            )
            self.assertEqual(
                json.loads((folder / "adapter/training.json").read_text())["updates"], 2
            )
            for path, checksum in original.items():
                self.assertEqual(digest(path), checksum)
            changed_recipe = copy.deepcopy(config)
            changed_recipe["author_recipe"]["soft_view_consistency_w"] = 0.123
            config_path.write_text(yaml.safe_dump(changed_recipe))
            failure = run(
                "evaluate",
                "recipe-mismatch",
                "--checkpoint",
                folder / "adapter/best.pt",
                success=False,
            )
            self.assertIn("author recipe mismatch", failure.stdout)
            config_path.write_text(yaml.safe_dump(config))
            altered = json.loads(sids.read_text())
            altered["i0"] = [3, 2, 1, 0]
            sids.write_text(json.dumps(altered))
            failure = run(
                "evaluate", "mismatch", "--checkpoint", folder / "adapter/best.pt", success=False
            )
            self.assertIn("mismatch", failure.stdout)


if __name__ == "__main__":
    unittest.main()
