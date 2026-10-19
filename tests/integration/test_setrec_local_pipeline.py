"""Offline native SETRec stages with small supplied features and a real tiny T5."""

import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sentencepiece as spm
import torch
import yaml
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from reproduced.setrec.run import main
from reproduced.setrec.semantics import load_embeddings

ROOT = Path(__file__).resolve().parents[2]


class SETRecLocalPipelineTests(unittest.TestCase):
    def test_prepare_import_train_reload_and_reject_changed_features(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "native"
            source.mkdir()
            splits = {
                "training_dict": [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [0, 2, 4, 5]],
                "validation_dict": [[4], [5], [6], [1]],
                "testing_dict": [[5, 6], [6, 7], [0, 7], [3, 7]],
            }
            for name, rows in splits.items():
                np.save(source / f"{name}.npy", dict(enumerate(rows)))
            generator = np.random.default_rng(42)
            cf = generator.normal(size=(8, 4)).astype(np.float32)
            with (source / "cf.pkl").open("wb") as stream:
                pickle.dump(cf, stream)
            np.save(source / "semantic.npy", generator.normal(size=(8, 8)).astype(np.float32))
            config = yaml.safe_load(
                (ROOT / "configs/experiments/reproduction/setrec_author_toys_4gpu.yaml").read_text()
            )
            # A CPU execution fixture, not the measured four-GPU training recipe.
            config.pop("author_provenance")
            config["model"].update(n_sem=2, n_query=3, layers=[8])
            config["training"].update(
                trainer="local",
                world_size=1,
                batch_size=4,
                micro_batch_size=2,
                num_epochs=1,
                validation_batch_size=2,
                warmup_steps=0,
                precision="float32",
                eval_steps=1,
                logging_steps=1,
            )
            config["evaluation"].update(topk=[1, 2], selection_metric="recall@1", batch_size=2)
            config["runtime"]["cpu_threads"] = 1
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config))
            backbone = root / "t5"
            backbone.mkdir()
            corpus = backbone / "corpus.txt"
            corpus.write_text(
                "What would user be likely to purchase next after buying items ?;\n" * 20
            )
            spm.SentencePieceTrainer.train(
                input=str(corpus),
                model_prefix=str(backbone / "spiece"),
                vocab_size=40,
                hard_vocab_limit=False,
                pad_id=0,
                unk_id=2,
                bos_id=-1,
                eos_id=1,
                minloglevel=2,
            )
            tokenizer = T5Tokenizer.from_pretrained(backbone, local_files_only=True, extra_ids=0)
            tokenizer.save_pretrained(backbone)
            T5ForConditionalGeneration(
                T5Config(
                    vocab_size=len(tokenizer),
                    d_model=8,
                    d_kv=4,
                    d_ff=16,
                    num_layers=2,
                    num_decoder_layers=2,
                    num_heads=2,
                    dropout_rate=0.0,
                )
            ).save_pretrained(backbone)

            def run(command, *args):
                with (
                    patch.object(
                        sys, "argv", ["setrec", command, *map(str, args), "--device", "cpu"]
                    ),
                    patch(
                        "reproduced.setrec.run.download_model",
                        side_effect=AssertionError("Unexpected download"),
                    ),
                ):
                    main()

            prepared, features, trained, evaluated = [
                root / name for name in ("data", "features", "train", "eval")
            ]
            run("prepare", "--config", config_path, "--source", source, "--output-dir", prepared)
            data_path = prepared / "dataset.json"
            data = json.loads(data_path.read_text())
            self.assertEqual(data["train"][0], [1, 2, 3, 4])
            run(
                "import-features",
                "--config",
                config_path,
                "--data",
                data_path,
                "--cf",
                source / "cf.pkl",
                "--semantics",
                source / "semantic.npy",
                "--output-dir",
                features,
            )
            cf_path, sem_path = features / "cf_embeddings.npz", features / "semantic_embeddings.npz"
            torch.testing.assert_close(
                load_embeddings(cf_path, data["item_ids"]), torch.from_numpy(cf)
            )
            inputs = [
                "--data",
                data_path,
                "--cf",
                cf_path,
                "--semantics",
                sem_path,
                "--base-model",
                backbone,
            ]
            run("train", "--config", config_path, *inputs, "--output-dir", trained)
            checkpoint = trained / "best.pt"
            before = checkpoint.read_bytes()
            run("evaluate", "--checkpoint", checkpoint, *inputs, "--output-dir", evaluated)
            self.assertEqual(before, checkpoint.read_bytes())
            self.assertEqual(
                json.loads((trained / "metrics.json").read_text()),
                json.loads((evaluated / "metrics.json").read_text()),
            )
            self.assertEqual(
                json.loads((trained / "beta_selection.json").read_text())["split"], "test"
            )
            self.assertFalse((trained / "clearml.json").exists())
            with np.load(sem_path, allow_pickle=False) as archive:
                changed = dict(archive)
            changed["embeddings"] = changed["embeddings"] + 0.1
            np.savez_compressed(sem_path, **changed)
            with self.assertRaisesRegex(ValueError, "inputs differ"):
                run(
                    "evaluate",
                    "--checkpoint",
                    checkpoint,
                    *inputs,
                    "--output-dir",
                    root / "invalid",
                )


if __name__ == "__main__":
    unittest.main()
