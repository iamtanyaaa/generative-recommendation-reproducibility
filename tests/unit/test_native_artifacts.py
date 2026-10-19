"""Reject incompatible native artifacts and preserve unwrapped checkpoint keys."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from reproduced.diffgrm.tokenizer import DIFF_GRMTokenizer
from reproduced.diffgrm.trainer import DIFF_GRMTrainer
from sidrec.experiments.local import checksum, write_json
from sidrec.experiments.native_amazon import (
    checkpoint_identity,
    prepared_cache_checksum,
    verify_checkpoint,
)


class NativeArtifactTests(unittest.TestCase):
    def test_diffgrm_fp32_encoder_and_cache_layout(self):
        tokenizer = DIFF_GRMTokenizer.__new__(DIFF_GRMTokenizer)
        tokenizer.config = {
            "metadata": "sentence",
            "sent_emb_model": "/inputs/sentence-t5-base",
            "sent_emb_batch_size": 256,
            "sent_emb_dtype": "float32",
            "device": "cpu",
        }
        tokenizer.dataset = SimpleNamespace(
            n_items=2, id_mapping={"id2item": [None, "item"]}, item2meta={"item": "title"}
        )
        tokenizer.log = Mock()
        embeddings = np.array([[0.5, 0.25]], dtype=np.float16)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "embeddings.bin"
            with patch("reproduced.diffgrm.tokenizer.SentenceTransformer") as factory:
                encoder = factory.return_value.to.return_value
                encoder.encode.return_value = embeddings
                result = tokenizer._encode_sent_emb(tokenizer.dataset, str(path))
                factory.assert_called_once_with(
                    "/inputs/sentence-t5-base",
                    trust_remote_code=True,
                    local_files_only=True,
                    model_kwargs={"torch_dtype": torch.float32},
                )
                encoder.float.assert_called_once_with()
            self.assertEqual(result.dtype, np.float32)
            np.testing.assert_array_equal(tokenizer._read_sent_emb(str(path), 2), result)
            embeddings.tofile(path)
            with self.assertRaisesRegex(ValueError, "expected 8"):
                tokenizer._read_sent_emb(str(path), 2)

    def test_diffgrm_remote_encoder_requires_pinned_revision(self):
        tokenizer = DIFF_GRMTokenizer.__new__(DIFF_GRMTokenizer)
        tokenizer.config = {
            "metadata": "sentence",
            "sent_emb_model": "sentence-transformers/sentence-t5-base",
            "sent_emb_batch_size": 2,
            "device": "cpu",
        }
        dataset = SimpleNamespace(
            n_items=2, id_mapping={"id2item": [None, "item"]}, item2meta={"item": "title"}
        )
        tokenizer.log = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "embeddings.bin")
            with patch("reproduced.diffgrm.tokenizer.SentenceTransformer") as factory:
                for revision in (None, "main", "1234"):
                    tokenizer.config["sent_emb_revision"] = revision or ""
                    with self.assertRaisesRegex(ValueError, "sent_emb_revision"):
                        tokenizer._encode_sent_emb(dataset, path)
                factory.assert_not_called()
                tokenizer.config["sent_emb_revision"] = "a" * 40
                factory.return_value.to.return_value.encode.return_value = np.ones((1, 2))
                tokenizer._encode_sent_emb(dataset, path)
                factory.assert_called_once_with(
                    "sentence-transformers/sentence-t5-base",
                    trust_remote_code=True,
                    revision="a" * 40,
                )

    def test_flat_prepared_cache_preserves_identity_and_rejects_changed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "native/AmazonReviews2014/Beauty/processed"
            processed.mkdir(parents=True)
            (processed / "id_mapping.json").write_text('{"item": 1}')
            (processed / "codes.sem_ids").write_text('{"item": [0, 1]}')
            expected = prepared_cache_checksum(root / "native", "Beauty")
            flat = root / "flat"
            flat.mkdir()
            for path in processed.iterdir():
                (flat / path.name).write_bytes(path.read_bytes())
            write_json(flat / "manifest.json", {"cache_sha256": expected})
            self.assertEqual(prepared_cache_checksum(flat, "Beauty"), expected)
            (flat / "codes.sem_ids").write_text('{"item": [1, 0]}')
            self.assertNotEqual(prepared_cache_checksum(flat, "Beauty"), expected)

    def test_checkpoint_requires_matching_identity_and_weight_bytes(self):
        config = {"sent_emb_model": "sentence-transformers/sentence-t5-base", "n_head": 4}
        manifest = {"model": "RPG", "raw_sha256": {}, "cache_sha256": "a", "sid_settings": {}}
        identity = checkpoint_identity(config, manifest)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            torch.save({"weight": torch.ones(1)}, checkpoint)
            with self.assertRaisesRegex(ValueError, "identity sidecar"):
                verify_checkpoint(checkpoint, identity)
            write_json(
                checkpoint.with_suffix(".identity.json"),
                {
                    "format": "sidrec_native_checkpoint_v1",
                    "identity": identity,
                    "checkpoint_sha256": checksum(checkpoint),
                },
            )
            verify_checkpoint(checkpoint, identity)
            for other in (
                checkpoint_identity(config, {**manifest, "cache_sha256": "b"}),
                checkpoint_identity({**config, "n_head": 2}, manifest),
            ):
                with self.assertRaisesRegex(ValueError, "SID mapping or research configuration"):
                    verify_checkpoint(checkpoint, other)
            torch.save({"weight": torch.zeros(1)}, checkpoint)
            with self.assertRaisesRegex(ValueError, "content differs"):
                verify_checkpoint(checkpoint, identity)

    def test_diffgrm_training_reads_sid_without_fitting_or_writing_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = DIFF_GRMTokenizer.__new__(DIFF_GRMTokenizer)
            tokenizer.config = {
                "sent_emb_model": "sentence-t5-base",
                "sent_emb_pca": 4,
                "n_digit": 2,
                "codebook_size": 4,
                "allow_sid_fit": False,
            }
            tokenizer.sid_quantizer = "opq_pq"
            tokenizer.index_factory = "OPQ2,IVF1,PQ2x2"
            tokenizer.sid_offset = 3
            dataset = SimpleNamespace(category="Beauty", cache_dir=directory)
            with self.assertRaisesRegex(FileNotFoundError, "Prepared SID file"):
                tokenizer._init_tokenizer(dataset)
            path = Path(directory) / "processed/sentence-t5-base_pca4_OPQ2,IVF1,PQ2x2.sem_ids"
            path.write_text(json.dumps({"item": [0, 1]}))
            before = checksum(Path(directory))
            self.assertEqual(tokenizer._init_tokenizer(dataset), {"item": (3, 8)})
            self.assertEqual(checksum(Path(directory)), before)

    def test_diffgrm_fit_reloads_unwrapped_checkpoint(self):
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def forward(self, batch, return_loss=True):
                return SimpleNamespace(loss=(self.weight * batch).square().mean())

        class Wrapper(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, *args, **kwargs):
                return self.module(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            model = TinyModel()
            accelerator = SimpleNamespace(
                is_main_process=True,
                num_processes=1,
                init_trackers=Mock(),
                log=Mock(),
                print=Mock(),
                wait_for_everyone=Mock(),
                backward=lambda loss: loss.backward(),
                unwrap_model=lambda wrapped: wrapped.module,
                prepare=lambda module, *objects: (Wrapper(module), *objects),
            )
            config = {
                "accelerator": accelerator,
                "checkpoint_path": str(Path(directory) / "best.pt"),
                "lr": 0.01,
                "weight_decay": 0.0,
                "epochs": 1,
                "steps": None,
                "warmup_steps": 0,
                "eval_interval": 1,
                "patience": 0,
                "max_grad_norm": None,
                "use_ddp": True,
                "val_metric": "ndcg@10",
            }
            trainer = DIFF_GRMTrainer(config, model, SimpleNamespace())
            with patch.object(trainer, "evaluate", return_value={"ndcg@10": 1.0}):
                trainer.fit([torch.ones(1)], [torch.ones(1)])
            saved = torch.load(config["checkpoint_path"], weights_only=True)
            self.assertEqual(set(saved), {"weight"})
            torch.testing.assert_close(model.weight, saved["weight"])
            accelerator.wait_for_everyone.assert_called()


if __name__ == "__main__":
    unittest.main()
