"""LLaDA-Rec model and native pipeline checks on project dependencies."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


class LLaDARecTests(unittest.TestCase):
    def test_training_step_and_native_sid_generation(self) -> None:
        import torch
        import yaml

        from reproduced.llada_rec.model import create_model

        torch.manual_seed(2024)
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        config = yaml.safe_load(
            (
                ROOT / "configs/experiments/reproduction/llada_rec_scientific_h8_w3p5.yaml"
            ).read_text()
        )
        config.update(
            device=torch.device("cpu"),
            accelerator=SimpleNamespace(is_main_process=True),
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=2,
            max_item_seq_len=2,
            dropout_rate=0.0,
            num_beams=2,
        )
        dataset = SimpleNamespace(n_items=5, item2id={f"i{i}": i for i in range(1, 5)})
        tokenizer = SimpleNamespace(
            n_digit=4,
            vocab_size=19,
            padding_token=0,
            eos_token=17,
            mask_token=18,
            ignored_label=-100,
            item2tokens={f"i{i}": (i, i + 4, i + 8, i + 12) for i in range(1, 5)},
        )
        model = create_model(config, dataset, tokenizer)
        batch = {"input_ids": torch.tensor([[1, 2], [0, 3]]), "labels": torch.tensor([[3], [4]])}
        before = model.item_pos_emb.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        output = model(batch)
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.item_pos_emb.weight))

        model.eval()
        with torch.no_grad():
            predictions = model.generate({**batch, "split": "test"}, n_return_sequences=2)
        self.assertEqual(tuple(predictions.shape), (2, 2, 4))
        # Native predictions are positional SID tokens, not item IDs.
        offsets = torch.arange(4) * 4 + 1
        local_codes = predictions - offsets
        self.assertTrue(((local_codes >= 0) & (local_codes < 4)).all())


class LLaDARecRunnerTests(unittest.TestCase):
    def test_checkpoint_identity_tracks_user_sequences(self) -> None:
        """An unchanged catalog and SID table must not hide changed user histories."""
        import yaml

        from reproduced.llada_rec.run import checkpoint_identity

        config = yaml.safe_load(
            (ROOT / "tests/fixtures/configs/llada_rec_musical.yaml").read_text()
        )
        config["source_commit"] = "reference"
        dataset = SimpleNamespace(item2id={"a": 1, "b": 2}, all_item_seqs={"u": ["a", "b"]})
        with tempfile.TemporaryDirectory() as tmp:
            sids = Path(tmp) / "sids.json"
            sids.write_text('{"a": [0, 0, 0, 0], "b": [1, 1, 1, 1]}')
            previous = checkpoint_identity(config, dataset, sids)
            dataset.all_item_seqs["u"] = ["b", "a"]
            current = checkpoint_identity(config, dataset, sids)
        self.assertEqual(previous["sid_sha256"], current["sid_sha256"])
        self.assertNotEqual(previous["sequence_sha256"], current["sequence_sha256"])

    def test_sid_training_checkpoint_and_evaluation(self) -> None:
        """Exercise actual native data, VQ training, model training and checkpoint reload."""
        import numpy as np
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            category = "Musical_Instruments"
            raw = folder / "cache" / "AmazonReviews2023" / category / "raw"
            raw.mkdir(parents=True)
            items = [f"i{i}" for i in range(6)]
            for split, length in [("train", 4), ("valid", 5), ("test", 6)]:
                with (raw / f"{category}.{split}.csv").open("w") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["user_id", "parent_asin", "history"])
                    for user in range(6):
                        sequence = (items[user:] + items[:user])[:length]
                        writer.writerow([f"u{user}", sequence[-1], " ".join(sequence[:-1])])
            (raw / f"meta_{category}.jsonl").write_text(
                "".join(
                    json.dumps(
                        dict(
                            parent_asin=item, title=item, features=[], categories=[], description=[]
                        )
                    )
                    + "\n"
                    for item in items
                )
            )
            config = yaml.safe_load(
                (ROOT / "tests/fixtures/configs/llada_rec_musical.yaml").read_text()
            )
            config.update(
                clearml_project=None,
                epochs=1,
                d_model=16,
                n_layers=1,
                n_heads=2,
                n_kv_heads=2,
                max_item_seq_len=3,
                dropout_rate=0.0,
                train_batch_size=32,
                eval_batch_size=6,
                test_batch_size=6,
                num_beams=2,
                topk=[1, 2],
                vq_codebook_size=4,
                vqvae_hidden_sizes=[8],
                vqvae_e_dim=2,
                vqvae_batch_size=6,
                vqvae_epoch=1,
                vqvae_num_workers=0,
                vqvae_verbose=1,
                kmeans_init=False,
                sent_emb_pca=4,
                sent_emb_dim=8,
            )
            config_path = folder / "config.yaml"
            config_path.write_text(yaml.safe_dump(config))
            # Deliberately reverse item order: loading must join by IDs, not row numbers.
            np.save(folder / "item_ids.npy", np.array(items[::-1]))
            np.save(
                folder / "embeddings.npy",
                np.random.default_rng(2024).normal(size=(6, 8)).astype("float32"),
            )
            env = {
                **os.environ,
                "HF_HOME": str(folder / "hf"),
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "CLEARML_OFFLINE_MODE": "1",
                "CLEARML_CACHE_DIR": str(folder / "clearml"),
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "DS_ACCELERATOR": "cpu",
            }

            def run(
                stage: str, output: str, *options: str | Path, success: bool = True
            ) -> subprocess.CompletedProcess:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "reproduced.llada_rec.run",
                        stage,
                        "--config",
                        str(config_path),
                        "--cache-dir",
                        str(folder / "cache"),
                        "--output-dir",
                        str(folder / output),
                        "--cpu",
                        *map(str, options),
                    ],
                    cwd=ROOT,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=180,
                )
                if success:
                    self.assertEqual(result.returncode, 0, result.stdout)
                else:
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                return result

            run(
                "build-sids",
                "sid-output",
                "--embeddings",
                folder / "embeddings.npy",
                "--item-ids",
                folder / "item_ids.npy",
            )
            sids = folder / "sid-output/sem_ids/tokenizer.sem_ids"
            sid_bytes = sids.read_bytes()
            self.assertEqual(set(json.loads(sid_bytes)), set(items))
            config["clearml_project"] = "sidrec-integration-test"
            config_path.write_text(yaml.safe_dump(config))
            run("train", "training", "--sids", sids)
            checkpoint = folder / "training/checkpoints/model.pth"
            self.assertTrue(checkpoint.is_file())
            checkpoint_bytes = checkpoint.read_bytes()
            run("evaluate", "evaluation", "--sids", sids, "--checkpoint", checkpoint)
            trained_metrics = json.loads((folder / "training/metrics.json").read_text())
            evaluated_metrics = json.loads((folder / "evaluation/metrics.json").read_text())
            self.assertEqual(trained_metrics, evaluated_metrics)
            self.assertEqual(set(evaluated_metrics), {"ndcg@1", "ndcg@2", "recall@1", "recall@2"})
            self.assertTrue(all(0 <= value <= 1 for value in evaluated_metrics.values()))
            self.assertEqual(checkpoint.read_bytes(), checkpoint_bytes)
            self.assertEqual(sids.read_bytes(), sid_bytes)
            self.assertFalse(list((folder / "evaluation").rglob("*.pth")))
            self.assertFalse((folder / "clearml").exists())
            result = run(
                "evaluate",
                "missing-sid",
                "--sids",
                folder / "missing.json",
                "--checkpoint",
                checkpoint,
                success=False,
            )
            self.assertIn("Missing input --sids", result.stdout)
            self.assertFalse((folder / "missing-sid").exists())
            changed = json.loads(sid_bytes)
            changed[items[0]][0] = (changed[items[0]][0] + 1) % 4
            other_sids = folder / "other-sids.json"
            other_sids.write_text(json.dumps(changed))
            result = run(
                "evaluate",
                "mismatch",
                "--sids",
                other_sids,
                "--checkpoint",
                checkpoint,
                success=False,
            )
            self.assertIn("Checkpoint does not match", result.stdout)


if __name__ == "__main__":
    unittest.main()
