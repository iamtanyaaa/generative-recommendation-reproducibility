"""RPG data binding against released tokenizer functions and native scoring."""

import ast
import tempfile
import unittest
from pathlib import Path

import torch
from test_temporal_training import fixture, tiny_profile

from benchmark.adapters.rpg import RPGAdapter
from benchmark.training_data import RPGTrainingData, TrainingData, right_pad


def native_window_tokenizer(history, items):
    # Execute only the released pure window methods; importing the full tokenizer
    # would require an unrelated sentence-encoder runtime for this data check.
    source = Path("reproduced/rpg/tokenizer.py")
    tree = ast.parse(source.read_text())
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    names = {"_tokenize_first_n_items", "_tokenize_later_items", "tokenize_function"}
    original.body = [node for node in original.body if getattr(node, "name", None) in names]
    namespace = {}
    exec(compile(ast.Module(body=[original], type_ignores=[]), str(source), "exec"), namespace)
    tokenizer = namespace["RPGTokenizer"]()
    tokenizer.config = {"max_item_seq_len": history}
    tokenizer.max_token_seq_len = history
    tokenizer.ignored_label = -100
    tokenizer.item2id = {str(item): item for item in items}
    return tokenizer


class TemporalRPGTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_windows_equal_released_tokenizer_and_supervise_each_transition_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            for history in (3, 50):
                data = RPGTrainingData(root, history)
                tokenizer = native_window_tokenizer(history, range(1, len(data.catalog) + 1))
                expected = []
                for start, end in zip(data.offsets[:-1], data.offsets[1:]):
                    sequence = [str(item) for item in data.items[start:end]]
                    native = tokenizer.tokenize_function({"item_seq": [sequence]}, "train")
                    expected.extend(zip(native["input_ids"], native["labels"]))
                actual = [data[index].tolist() for index in range(len(data))]
                self.assertEqual(actual, [[inputs, labels] for inputs, labels in expected])
                self.assertEqual(sum(int(data[i][1].ne(-100).sum()) for i in range(len(data))), 34)

    def test_native_loss_denominator_and_native_top20(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            data = RPGTrainingData(root, 3)
            profile = tiny_profile("rpg")
            codes = torch.stack([torch.arange(32), torch.arange(32)], dim=1)
            adapter = RPGAdapter(profile, data, "cpu", codes)
            adapter.model.eval()
            rows = torch.stack([data[0], data[1]])
            total, denominator = adapter.objective(rows, 0, 10)
            expected = adapter.model(
                {
                    "input_ids": rows[:, 0],
                    "attention_mask": rows[:, 0].ne(0).long(),
                    "labels": rows[:, 1].contiguous(),
                }
            ).loss
            self.assertEqual(denominator, 4)
            torch.testing.assert_close(total / denominator, expected)
            pieces = [adapter.objective(row[None], 0, 10) for row in rows]
            torch.testing.assert_close(
                sum(x for x, _ in pieces) / sum(n for _, n in pieces), expected
            )
            expected.backward()
            self.assertTrue(
                all(
                    torch.isfinite(p.grad).all()
                    for p in adapter.model.parameters()
                    if p.grad is not None
                )
            )
            left = torch.tensor([[0, 1, 2], [0, 0, 3]])
            right, lengths = right_pad(left)
            with torch.no_grad():
                native = adapter.model.generate(
                    {"input_ids": right, "attention_mask": right.ne(0).long(), "seq_lens": lengths},
                    n_return_sequences=20,
                ).squeeze(-1)
                expected_items = [[int(data.catalog[item - 1]) for item in row] for row in native]
                self.assertEqual(adapter._predict(left, 20), expected_items)

    def test_cold_slots_keep_original_span_and_first_item_views(self):
        left = torch.tensor([[0, 0, 4, 0]])
        right, lengths = right_pad(left, torch.tensor([3]))
        self.assertEqual(right.tolist(), [[0, 4, 0, 0]])
        self.assertEqual(lengths.tolist(), [3])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "data"
            fixture(root)
            data = TrainingData(root, 3, dense=False, include_first=True)
            self.assertEqual(len(data), len(data.items))
            self.assertEqual(data[0].tolist(), [0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()
