"""DiffGRM temporal batches agree with the retained native tokenizer/collator."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from test_temporal_training import fixture, tiny_profile

from benchmark.adapters.diffgrm import DiffGRMAdapter, DiffGRMTrainingData
from reproduced.diffgrm.data import collate_fn_train
from reproduced.diffgrm.tokenizer import DIFF_GRMTokenizer


class TemporalDiffGRMTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.profile = tiny_profile("diffgrm", "amazon-2014-beauty")
        self.profile["parameters"].update(codebook_size=4, beam_size=8, sid_offset=3)
        self.codes = torch.tensor([[1, 0], [2, 0], [0, 1], [0, 1]])
        self.data = SimpleNamespace(catalog=np.array([10, 20, 30, 40]), history=3)
        self.adapter = DiffGRMAdapter(self.profile, self.data, "cpu", self.codes)

    def native_tokenizer(self):
        tokenizer = DIFF_GRMTokenizer.__new__(DIFF_GRMTokenizer)
        tokenizer.config = {"n_digit": 2, "codebook_size": 4, "max_history_len": 3}
        tokenizer.sid_offset, tokenizer.pad_token = 3, 0
        tokenizer.item2tokens = self.adapter.model.tokenizer.item2tokens
        return tokenizer

    def test_training_batches_offsets_loss_and_gradients_match_native_collate(self):
        native = self.native_tokenizer()
        expected = collate_fn_train(
            [
                native.tokenize_function({"item_seq": ["1", "2", "3"]}, "train"),
                native.tokenize_function({"item_seq": ["2", "4"]}, "train"),
            ]
        )
        rows = torch.tensor([[0, 1, 2, 3], [0, 0, 2, 4]])
        actual = self.adapter.batch(rows[:, :-1], targets=rows[:, -1])
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(self.adapter.tokens, self.codes + torch.tensor([3, 7]))
        tokenizer = self.adapter.model.tokenizer
        self.assertEqual((tokenizer.padding_token, tokenizer.mask_token), (0, -1))
        self.assertEqual((tokenizer.bos_token, tokenizer.eos_token), (1, 2))
        self.adapter.model.train()
        torch.manual_seed(24)
        expected_loss = self.adapter.model(expected).loss
        expected_loss.backward()
        gradients = {
            name: value.grad.clone()
            for name, value in self.adapter.model.named_parameters()
            if value.grad is not None
        }
        self.adapter.model.zero_grad(set_to_none=True)
        torch.manual_seed(24)
        numerator, denominator = self.adapter.objective(rows, 0, 2)
        actual_loss = numerator / denominator
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        actual_loss.backward()
        for name, value in self.adapter.model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(value.grad, gradients[name], rtol=0, atol=0)

    def test_explicit_lengths_keep_cold_slots_in_native_positions(self):
        native = self.native_tokenizer()
        expected_sids, expected_mask = native.encode_history_with_mask(["missing", "2"])
        batch = self.adapter.batch(torch.tensor([[0, 0, 2]]), lengths=torch.tensor([2]))
        torch.testing.assert_close(batch["history_sid"][0], torch.tensor(expected_sids))
        torch.testing.assert_close(batch["history_mask"][0], torch.tensor(expected_mask))

    def test_legacy_checkpoint_keeps_its_embedding_offset(self):
        del self.profile["parameters"]["sid_offset"]
        legacy = DiffGRMAdapter(self.profile, self.data, "cpu", self.codes)
        self.assertEqual(legacy.model.tokenizer.sid_offset, 1)
        torch.testing.assert_close(legacy.tokens, self.codes + torch.tensor([1, 5]))

    def test_filtering_precedes_topk_and_excludes_ambiguous_tuples(self):
        def decoder(batch, **kwargs):
            logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]] * 2)
            return SimpleNamespace(
                logits=logits.expand(len(batch["decoder_input_ids"]), -1, -1),
                past_key_values=None,
            )

        self.adapter.model.eval()
        with patch.object(self.adapter.model, "forward_decoder_only", side_effect=decoder):
            with torch.no_grad():
                self.assertEqual(self.adapter._predict(torch.tensor([[0, 1, 2]]), 2), [[10, 20]])

    def test_prefixes_start_at_native_minimum_and_cover_late_train_events(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            data = DiffGRMTrainingData(root, 3, min_history=2)
            rows = [data[index].tolist() for index in range(len(data))]
            self.assertEqual(rows[0], [0, 1, 2, 3])
            self.assertEqual(len(data), sum(max(int(n) - 2, 0) for n in np.diff(data.offsets)))
            self.assertTrue(all(sum(item > 0 for item in row[:-1]) >= 2 for row in rows))
            # Native LOO's first-H-target cap does not truncate temporal training.
            stop = int(data.offsets[1])
            self.assertEqual(rows[int(data.ends[0]) - 1], data.items[stop - 4 : stop].tolist())
            with self.assertRaises(ValueError):
                DiffGRMTrainingData(root, 3, min_history=0)


if __name__ == "__main__":
    unittest.main()
