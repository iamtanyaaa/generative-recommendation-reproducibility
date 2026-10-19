"""Shared equations retain ranks, first-match semantics and native precision."""

import math
import unittest

import torch

from sidrec.evaluation.metrics import ndcg_at_k, rank_metrics, recall_at_k


class MetricTests(unittest.TestCase):
    def test_first_match_duplicates_and_misses(self) -> None:
        hits = torch.tensor([[False, True, True], [True, False, False], [False] * 3])
        torch.testing.assert_close(recall_at_k(hits, 1), torch.tensor([0.0, 1.0, 0.0]))
        torch.testing.assert_close(recall_at_k(hits, 3), torch.tensor([1.0, 1.0, 0.0]))
        torch.testing.assert_close(ndcg_at_k(hits, 3), torch.tensor([1 / math.log2(3), 1.0, 0.0]))

    def test_invalid_slots_are_not_compacted_and_fill_counts_unique_items(self) -> None:
        metrics = rank_metrics([[-1, 4, 4], [2, -1, 3]], [4, 9], [1, 3])
        self.assertEqual(metrics["recall@1"], 0.0)
        self.assertEqual(metrics["recall@3"], 0.5)
        self.assertEqual(metrics["ndcg@3"], 1 / math.log2(3) / 2)
        self.assertEqual(metrics["fill@3"], 0.5)

    def test_tensor_and_list_apis_agree_on_single_target_ranks(self) -> None:
        predictions = [[7, 4, 3], [-1, 3, 3], [7, 3, 2]]
        targets = [7, 3, 9]
        hits = torch.tensor(
            [[item == target for item in row] for row, target in zip(predictions, targets)]
        )
        metrics = rank_metrics(predictions, targets, [1, 3])
        for k in (1, 3):
            self.assertAlmostEqual(metrics[f"recall@{k}"], recall_at_k(hits, k).mean().item())
            self.assertAlmostEqual(metrics[f"ndcg@{k}"], ndcg_at_k(hits, k).mean().item())


if __name__ == "__main__":
    unittest.main()
