"""MaskGR CPU checks with local artifacts and no external service connections."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from reproduced.maskgr.data import SequenceDataset, collate, load_catalog
from reproduced.maskgr.decoding import get_expanded_candidates
from reproduced.maskgr.evaluator import sid_metrics
from reproduced.maskgr.model import create_model
from reproduced.maskgr.prepare import convert_sids, write_sequences
from reproduced.maskgr.retrieval import recommend
from reproduced.maskgr.trainer import backward_batch, training_loss

ROOT = Path(__file__).resolve().parents[2]


class MaskGRTests(unittest.TestCase):
    def setUp(self) -> None:
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)
        torch.manual_seed(7)
        self.config = yaml.safe_load(
            (ROOT / "tests/fixtures/configs/maskgr_amazon_p5.yaml").read_text()
        )
        self.config["model"].update(
            num_positions=2,
            vocab_size=4,
            embedding_dim=8,
            n_heads=2,
            feedforward_dim=16,
            n_layers=1,
            dropout=0.0,
        )
        self.config["decoding"].update(num_steps=2, num_candidates=2)
        self.config["training"].update(
            batch_size=8, micro_batch_size=2, max_steps=2, validation_interval=1, log_interval=1
        )
        self.config["training"]["scheduler"]["warmup_steps"] = 1
        self.config["evaluation"].update(batch_size=8, topk=[1, 2], selection_metric="recall@1")
        self.config.update(clearml_project=None, max_tokens=6)
        self.sids = torch.tensor([[0, 0], [1, 1], [2, 2], [2, 2]])
        self.sequences = [self.sids[[0, 1, 2]].flatten(), self.sids[[1, 0]].flatten()]

    def test_activation_checkpointing_preserves_loss_gradients_and_rng(self) -> None:
        self.config["model"].update(n_layers=3, dropout=0.25)
        native = create_model(self.config, self.sids)
        checkpoint_config = copy.deepcopy(self.config)
        checkpoint_config.setdefault("runtime", {})["activation_checkpointing"] = True
        recomputed = create_model(checkpoint_config, self.sids)
        self.assertEqual(list(native.state_dict()), list(recomputed.state_dict()))
        recomputed.load_state_dict(native.state_dict())
        batch = collate(self.sequences, 2, 4)
        state = torch.get_rng_state()
        native_loss = training_loss(native, copy.deepcopy(batch))
        native_loss.backward()
        final_state = torch.get_rng_state()
        torch.set_rng_state(state)
        recomputed_loss = training_loss(recomputed, copy.deepcopy(batch))
        recomputed_loss.backward()
        torch.testing.assert_close(recomputed_loss, native_loss, rtol=0, atol=0)
        self.assertTrue(torch.equal(final_state, torch.get_rng_state()))
        for native_param, recomputed_param in zip(native.parameters(), recomputed.parameters()):
            torch.testing.assert_close(recomputed_param.grad, native_param.grad, rtol=0, atol=0)
        embedded = torch.randn(2, 6, 8)
        state = torch.get_rng_state()
        native_output = native.model(embedded)
        torch.set_rng_state(state)
        torch.testing.assert_close(recomputed.model(embedded), native_output, rtol=0, atol=0)
        native.eval()
        recomputed.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                recomputed.model(embedded), native.model(embedded), rtol=0, atol=0
            )

    def test_native_artifact_conversion_preserves_rows_and_sid_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "native.pt"
            destination = folder / "sids.npz"
            torch.save(self.sids.t(), source)
            count = convert_sids(source, destination, 2, 4)
            ids, sids = load_catalog(destination, 2, 4)
            self.assertEqual(ids, ["0", "1", "2", "3"])
            torch.testing.assert_close(sids, self.sids)
            rows = [
                {"sequence_data": [0, 1, 0, 2], "user_id": [17]},
                {"sequence_data": [3]},
                {"sequence_data": [0, 1, 0, 2], "user_id": [17]},
            ]
            target = folder / "train.jsonl"
            self.assertEqual(write_sequences(rows, target, count, evaluate=False), 3)
            converted = [json.loads(line) for line in target.read_text().splitlines()]
            self.assertEqual(converted[0], converted[2])
            self.assertEqual(converted[0]["user_id"], [17])
            for native, converted_row in zip(rows, converted):
                self.assertEqual(
                    list(map(str, native["sequence_data"])),
                    converted_row["history_item_ids"] + [converted_row["target_item_id"]],
                )
            dataset = SequenceDataset(target, ids, sids, max_tokens=6)
            torch.testing.assert_close(dataset[0], sids[[1, 0, 2]].flatten())
            torch.testing.assert_close(dataset[1], sids[3])
            with self.assertRaisesRegex(ValueError, "history item"):
                collate([dataset[1]], 2, 4, evaluate=True)
            with self.assertRaisesRegex(ValueError, "matching configured positions"):
                convert_sids(source, folder / "bad.npz", 3, 4)
            with self.assertRaisesRegex(ValueError, "valid direct SID-table indices"):
                write_sequences(
                    [{"sequence_data": [0, 4]}], folder / "bad.jsonl", count, evaluate=False
                )

    def test_training_and_all_native_position_policies(self) -> None:
        model = create_model(self.config, self.sids)
        before = model.item_sid_embedding_table_encoder.weight.detach().clone()
        batch = collate(self.sequences, 2, 4)
        loss = training_loss(model, batch)
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.item_sid_embedding_table_encoder.weight))
        model.eval()
        for policy in ("random", "top-prob", "top-margin", "left-to-right"):
            for precision in ("float16", "float32"):
                model.diffusion_config.update(unmasking_type=policy, beam_score_dtype=precision)
                generated, scores, targets = recommend(
                    model, collate(self.sequences, 2, 4, evaluate=True)
                )
                self.assertEqual(generated.shape, (2, 2, 2))
                self.assertEqual(scores.shape, (2, 2))
                self.assertTrue(torch.isfinite(scores).all())
                catalog, _ = model.transform_input_and_labels(self.sids, None, None)
                self.assertTrue(
                    (generated[:, :, None, :] == catalog[None, None, :, :]).all(-1).any(-1).all()
                )
                self.assertEqual(targets.tolist(), [[2, 7], [0, 5]])

    def test_batched_beams_preserve_decoding_and_rng(self) -> None:
        self.config["model"].update(num_positions=5, vocab_size=16)
        self.config["decoding"].update(num_steps=5, num_candidates=7)
        codes = torch.randint(16, (12, 5))
        model = create_model(self.config, codes).eval()
        batch = collate([codes[:4].flatten(), codes[4:7].flatten()], 5, 16, evaluate=True)
        for policy in ("random", "top-prob", "top-margin", "left-to-right"):
            for precision in ("float16", "float32"):
                model.diffusion_config.update(unmasking_type=policy, beam_score_dtype=precision)
                outputs = []
                for chunk in (1, 3, 8):
                    model.diffusion_config["beam_chunk_size"] = chunk
                    torch.manual_seed(2024)
                    with torch.inference_mode():
                        result = model.beam_search_generation(
                            copy.deepcopy(batch[0]), copy.deepcopy(batch[1])
                        )
                    outputs.append((result, torch.get_rng_state()))
                for result, rng in outputs[1:]:
                    self.assertTrue(torch.equal(outputs[0][0][0], result[0]))
                    torch.testing.assert_close(outputs[0][0][1], result[1], rtol=2e-5, atol=1e-8)
                    self.assertTrue(torch.equal(outputs[0][1], rng))

    def test_microbatches_preserve_loss_and_gradients(self) -> None:
        for reduction in ("example_mean", "weight_mean"):
            for suffix_size in (4, 16384):
                with self.subTest(reduction=reduction, suffix_size=suffix_size):
                    self.config["loss"]["reduction"] = reduction
                    self.config["model"]["collision_suffix_size"] = suffix_size
                    sids = self.sids.clone()
                    if suffix_size > 4:
                        sids[:, -1] = torch.tensor([4, 256, 11462, 16383])
                    full = create_model(self.config, sids)
                    split = copy.deepcopy(full)
                    sequences = [sids[[0, 1, 2]].flatten(), sids[[3, 0]].flatten()] * 3
                    torch.manual_seed(45)
                    full_loss = backward_batch(
                        full, collate(sequences, 2, suffix_size), len(sequences)
                    )
                    torch.manual_seed(45)
                    split_loss = backward_batch(split, collate(sequences, 2, suffix_size), 2)
                    # FP32 accumulation may differ by one ULP at the larger softmax loss.
                    torch.testing.assert_close(full_loss, split_loss, rtol=2e-7, atol=2e-6)
                    for expected, actual in zip(full.parameters(), split.parameters()):
                        torch.testing.assert_close(expected.grad, actual.grad, atol=2e-6, rtol=2e-5)

    def test_native_duplicate_metric_semantics_and_projection_ties(self) -> None:
        generated = torch.tensor([[[0, 0], [1, 1], [0, 0]], [[1, 1], [2, 2], [3, 3]]])
        values = sid_metrics(
            generated,
            torch.tensor([[0.9, 0.8, 0.7], [0.9, 0.8, 0.7]]),
            torch.tensor([[0, 0], [0, 0]]),
            [1, 2],
        )
        torch.testing.assert_close(values["recall@2"], torch.tensor([0.5, 0.0]))
        torch.testing.assert_close(
            values["ndcg@2"], torch.tensor([1 / (1 + 1 / np.log2(3)), 0.0], dtype=torch.float32)
        )
        model = create_model(self.config, self.sids)
        # One matching position for either row; native argmax takes the first catalog row.
        projected = model.project_generated_ids(torch.tensor([[[0, 6]]]))
        self.assertEqual(projected.tolist(), [[[0, 5]]])

    def test_paper_margin_reveal_and_single_target_metrics(self) -> None:
        # Position 0 has the largest maximum; position 1 has the largest top-two margin.
        probabilities = torch.tensor([[[0.6, 0.39, 0.01, 0.0], [0.55, 0.25, 0.2, 0.0]]])
        model = SimpleNamespace(
            device=torch.device("cpu"),
            masking_token_id=3,
            diffusion_config={
                "unmasking_type": "top-margin",
                "beam_score_dtype": "float32",
                "maskout_masking_token_prob_decoding": True,
            },
            forward=lambda values: probabilities.clone(),
            encoder_output_to_probabilities=lambda values: values,
        )
        revealed, _ = get_expanded_candidates(
            model, torch.tensor([[[3, 3]]]), torch.ones(1, 1), 1, 2, 1, None, None
        )
        self.assertEqual(revealed.tolist(), [[[3, 0]]])
        metrics = sid_metrics(
            torch.tensor([[[2], [1], [1]]]),
            torch.tensor([[0.9, 0.8, 0.7]]),
            torch.tensor([[1]]),
            [1, 3],
            semantics="single_target",
        )
        self.assertEqual(metrics["recall@1"].item(), 0)
        self.assertEqual(metrics["recall@3"].item(), 1)
        self.assertAlmostEqual(metrics["ndcg@3"].item(), 1 / np.log2(3), places=6)

    def test_checkpoint_cli_roundtrip_and_artifact_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            artifact = folder / "sids.npz"
            np.savez(artifact, item_ids=np.array(["i0", "i1", "i2", "i3"]), sids=self.sids.numpy())
            ids, sids = load_catalog(artifact, 2, 4)
            self.assertEqual(ids, ["i0", "i1", "i2", "i3"])
            torch.testing.assert_close(sids, self.sids)
            config_path = folder / "config.yaml"
            config_path.write_text(yaml.safe_dump(self.config))
            records = [
                {"history_item_ids": ["i0", "i1"], "target_item_id": "i2"},
                {"history_item_ids": ["i1"], "target_item_id": "i0"},
            ] * 4
            data = folder / "examples.jsonl"
            data.write_text("".join(json.dumps(row) + "\n" for row in records))
            env = {
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            }

            def run(
                stage: str, name: str, *extra: str | Path, success: bool = True
            ) -> subprocess.CompletedProcess:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "reproduced.maskgr.run",
                        stage,
                        "--config",
                        str(config_path),
                        "--sids",
                        str(artifact),
                        "--test-data",
                        str(data),
                        "--output-dir",
                        str(folder / name),
                        "--device",
                        "cpu",
                        *map(str, extra),
                    ],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                if success:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                return result

            run("train", "train-output", "--train-data", data, "--validation-data", data)
            checkpoint = folder / "train-output/model.pt"
            original = checkpoint.read_bytes()
            run("evaluate", "eval-output", "--checkpoint", checkpoint)
            self.assertEqual(checkpoint.read_bytes(), original)
            self.assertEqual(
                json.loads((folder / "train-output/metrics.json").read_text()),
                json.loads((folder / "eval-output/metrics.json").read_text()),
            )
            self.assertFalse(list((folder / "eval-output").glob("*.pt")))
            np.savez(
                artifact,
                item_ids=np.array(["i0", "i1", "i2", "i3"]),
                sids=(self.sids.numpy() + 1) % 4,
            )
            result = run("evaluate", "mismatch", "--checkpoint", checkpoint, success=False)
            self.assertIn("Checkpoint does not match", result.stderr)
            self.assertFalse((folder / "mismatch").exists())


if __name__ == "__main__":
    unittest.main()
