"""Native positional layouts and finite SETRec empty-prefix supervision."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from benchmark.adapters.setrec import SETAdapter


class TemporalSETBindingsTests(unittest.TestCase):
    def test_set_uses_batch_dynamic_padding_and_preserves_cold_history_span(self):
        adapter = object.__new__(SETAdapter)
        adapter.model = SimpleNamespace(n_query=5)
        ids, mask = adapter.history_batch(torch.tensor([[0, 0, 0, 1], [0, 0, 1, 2]]))
        self.assertEqual(ids.tolist(), [[0, 1], [1, 2]])
        self.assertEqual(mask.shape, (2, 10))
        ids, _ = adapter.history_batch(torch.tensor([[0, 0, 1, 0]]), torch.tensor([3]))
        self.assertEqual(ids.tolist(), [[0, 1, 0]])

    def test_set_all_empty_prefix_batch_has_finite_prompt_only_loss(self):
        adapter = object.__new__(SETAdapter)
        scores = torch.randn(5, 2, 4, requires_grad=True)
        adapter.model = SimpleNamespace(
            n_query=5,
            predict=Mock(return_value=(None, None, scores, None, None, None)),
            criterion=torch.nn.CrossEntropyLoss(),
        )
        rows = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 2]])
        numerator, denominator = adapter.objective(rows, 0, 1)
        self.assertEqual(denominator, 2)
        self.assertTrue(torch.isfinite(numerator))
        numerator.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())


if __name__ == "__main__":
    unittest.main()
