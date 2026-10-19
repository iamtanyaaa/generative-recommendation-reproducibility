"""Temporal leakage, item resolution and common multi-target evaluation contracts."""

import unittest

import torch

from benchmark.adapters.catalog import audit_sids, rank_scores, resolve_sids
from benchmark.data import Event, Query, evaluation_queries, training_examples
from benchmark.evaluator import evaluate


class BenchmarkTests(unittest.TestCase):
    def test_train_prefixes_keep_repeat_events_and_never_cross_users(self):
        rows = [Event(1, 4, 1), Event(1, 4, 1), Event(1, 6, 2), Event(2, 7, 3)]
        self.assertEqual(list(training_examples(rows, 1)), [(1, (4,), 4), (1, (4,), 6)])

    def test_window_queries_use_fixed_history_and_binary_targets(self):
        train = [Event(1, 1, 1), Event(1, 2, 2), Event(2, 6, 1)]
        heldout = [Event(1, 3, 3), Event(1, 3, 4), Event(1, 4, 5), Event(3, 8, 6)]
        self.assertEqual(
            list(evaluation_queries(train, heldout, 1)),
            [Query(1, (2,), (3, 4)), Query(3, (), (8,))],
        )

    def test_future_history_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            list(evaluation_queries([Event(1, 1, 4)], [Event(1, 2, 3)], 5))

    def test_scores_align_to_canonical_ids_and_ties_are_stable(self):
        scores = torch.tensor([[0.5, 0.8, 0.8]])
        self.assertEqual(rank_scores(scores, [9, 7, 2], 3), [[2, 7, 9]])
        with self.assertRaises(ValueError):
            rank_scores(scores, [9, 9, 2], 3)

    def test_sid_collisions_are_not_resolved_using_targets(self):
        self.assertEqual(
            resolve_sids([[[1, 2], [3, 4], [3, 4], [0, 0]]], [5, 6, 7], [[1, 2], [1, 2], [3, 4]]),
            [[-1, 7, 7, -1]],
        )

    def test_sid_identity_audit_and_oracle_recommendations(self):
        codes = torch.tensor([[0, 1], [1, 0], [1, 0], [2, 2]])
        audit = audit_sids(codes, 4, 2, 3)
        self.assertEqual(audit["singleton_items"], 2)
        self.assertEqual(audit["ambiguous_items"], 2)
        self.assertEqual(audit["largest_collision"], 2)
        for invalid in (codes.float(), codes - 1, codes[:, :1]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                audit_sids(invalid, 4, 2, 3)
        mapped = resolve_sids([[[2, 2], [0, 1]]], [10, 20, 30, 40], codes.tolist())
        report = evaluate([Query(9, (10,), (40,))], [(9, mapped[0])], {10, 20, 30, 40})
        self.assertEqual(report["metrics"]["warm"]["recall@10"], 1.0)
        self.assertEqual(report["metrics"]["warm"]["ndcg@10"], 1.0)

    def test_invalid_duplicate_slots_keep_rank_and_cold_targets_are_reported(self):
        queries = [Query(1, (1,), (2, 3, 99)), Query(2, (1,), (3,))]
        report = evaluate(queries, [(1, [2, 2, 99, 3]), (2, [3])], {1, 2, 3}, (1, 4))
        self.assertAlmostEqual(report["metrics"]["warm"]["recall@4"], 1.0)
        self.assertAlmostEqual(report["metrics"]["all"]["recall@4"], (2 / 3 + 1) / 2)
        self.assertEqual(report["counts"]["duplicate_slots"], 1)
        self.assertEqual(report["counts"]["invalid_slots"], 1)
        self.assertEqual(report["counts"]["cold_targets"], 1)
        self.assertAlmostEqual(report["metrics"]["warm"]["fill@4"], (2 / 4 + 1 / 4) / 2)
        ideal = 1 + 1 / torch.log2(torch.tensor(3.0)).item()
        first_user_ndcg = (1 + 1 / torch.log2(torch.tensor(5.0)).item()) / ideal
        self.assertAlmostEqual(report["metrics"]["warm"]["ndcg@4"], (first_user_ndcg + 1) / 2)

    def test_cold_users_are_counted_but_excluded_from_warm_selection(self):
        report = evaluate([Query(1, (), (2,))], [(1, [2])], {2}, (1,))
        self.assertEqual(report["counts"]["cold_users"], 1)
        self.assertEqual(report["counts"]["scored_users"], {"all": 1, "warm": 0})
        self.assertEqual(report["metrics"]["warm"], {})

    def test_missing_or_reordered_predictions_cannot_change_denominator(self):
        for predictions in ([], [(2, [2])], [(1, [2]), (2, [2])]):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                evaluate([Query(1, (1,), (2,))], predictions, {1, 2}, (1,))


if __name__ == "__main__":
    unittest.main()
