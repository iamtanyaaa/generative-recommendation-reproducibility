"""Small training/inference checks for the SETRec core."""

import os
import tempfile
import unittest
from pathlib import Path

# Optional DeepSpeed in a developer environment must not probe MPS in CPU tests.
os.environ.setdefault("DS_ACCELERATOR", "cpu")

import numpy as np
import sentencepiece as spm
import torch
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from reproduced.setrec.data import history_batch
from reproduced.setrec.model import create_model as setrec_model
from reproduced.setrec.query_decoder import Qdecoder
from reproduced.setrec.retrieval import catalog_scores

ROOT = Path(__file__).resolve().parents[2]


class SIDReproTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        np.random.seed(7)
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.threads)

    def test_setrec_local_checkpoint_training_scoring_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            corpus = folder / "corpus.txt"
            corpus.write_text(
                "What would user be likely to purchase next after buying items ?;\n" * 20
            )
            spm.SentencePieceTrainer.train(
                input=str(corpus),
                model_prefix=str(folder / "spiece"),
                vocab_size=40,
                hard_vocab_limit=False,
                pad_id=0,
                unk_id=2,
                bos_id=-1,
                eos_id=1,
                minloglevel=2,
            )
            tokenizer = T5Tokenizer.from_pretrained(folder, local_files_only=True, extra_ids=0)
            self.assertGreater(len(tokenizer), 4)  # Load the actual SentencePiece vocabulary.
            tokenizer.save_pretrained(folder)
            config = T5Config(
                vocab_size=len(tokenizer),
                d_model=8,
                d_kv=4,
                d_ff=16,
                num_layers=2,
                num_decoder_layers=2,
                num_heads=2,
                dropout_rate=0.0,
            )
            T5ForConditionalGeneration(config).save_pretrained(folder)
            settings = dict(
                n_cf=1,
                n_sem=2,
                n_query=3,
                alpha=0.7,
                layers=[8],
                dropout_prob=0.0,
                bn=False,
                loss_type="mse",
            )
            cf, sem = torch.randn(6, 4), torch.randn(6, 8)
            model = setrec_model(settings, cf, sem, folder)
            history, mask = history_batch([[1, 2], [3]], 5, 3)
            torch.testing.assert_close(history, torch.tensor([[1, 2], [0, 3]]))
            loss = model(history, mask, torch.tensor([2, 3])).loss
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(model.t5_model.decoder.query_emb.weight.grad)
            torch.optim.Adam(model.parameters(), lr=0.001).step()
            scores = catalog_scores(model, history, mask, beta=0.5)
            self.assertEqual(scores.shape, (2, 6))
            self.assertTrue(torch.isfinite(scores).all())
            state = folder / "model.pt"
            torch.save(model.state_dict(), state)
            restored = setrec_model(settings, cf, sem, folder)
            restored.load_state_dict(torch.load(state, weights_only=True))
            torch.testing.assert_close(scores, catalog_scores(restored, history, mask, beta=0.5))
            torch.testing.assert_close(
                scores[:1], catalog_scores(restored, history[:1], mask[:1], beta=0.5)
            )

            # Exercise native Trainer validation, shared-weight checkpoint save,
            # and best restoration; current HF defaults otherwise use safetensors.
            from torch.utils.data import DataLoader

            from reproduced.setrec.trainer import fit_author

            examples = [([1, 2], 2), ([3], 3), ([2, 4], 4), ([1], 1)]
            loader = DataLoader(examples, batch_size=2)
            selected, curves = [], []
            import yaml

            settings = yaml.safe_load(
                (
                    Path(__file__).resolve().parents[2]
                    / "configs/experiments/reproduction/setrec_author_toys_4gpu.yaml"
                ).read_text()
            )["training"]
            settings.update(
                world_size=1,
                batch_size=2,
                micro_batch_size=2,
                validation_batch_size=2,
                num_epochs=1,
                warmup_steps=0,
                precision="float32",
                logging_steps=1,
                eval_steps=1,
            )

            def save_best(epoch, step, value):
                selected.append(
                    (
                        step,
                        value,
                        {
                            name: tensor.detach().clone()
                            for name, tensor in restored.state_dict().items()
                        },
                    )
                )

            summary = fit_author(
                restored,
                loader,
                loader,
                settings,
                save_best,
                lambda step, values: curves.append(values),
                folder / "author-training",
            )
            self.assertEqual(summary["steps"], 2)
            self.assertEqual(len(selected), 1)
            validation_losses = [
                row["validation/loss"] for row in curves if "validation/loss" in row
            ]
            self.assertEqual(len(validation_losses), 2)
            self.assertAlmostEqual(selected[0][1], min(validation_losses))
            native = torch.load(
                folder
                / "author-training"
                / "trainer"
                / f"checkpoint-{selected[0][0]}"
                / "pytorch_model.bin",
                weights_only=True,
            )
            for name, tensor in restored.state_dict().items():
                torch.testing.assert_close(tensor, native[name], rtol=0, atol=0)

    def test_setrec_keeps_native_additive_query_bias(self) -> None:
        actual = Qdecoder.create_extended_attention_mask_for_Qdecoder((2, 3), torch.ones(2, 3), 3)
        torch.testing.assert_close(actual, torch.eye(3)[None, None].expand(2, 1, 3, 3))


if __name__ == "__main__":
    unittest.main()
