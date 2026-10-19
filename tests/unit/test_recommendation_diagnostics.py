"""Check rank preservation, dataset-specific repeat support and paired diagnostics."""

import unittest

from benchmark.data import Query
from benchmark.recommendation_diagnostics import (
    aggregate,
    compare_hits,
    diagnose_user,
)


class RecommendationDiagnosticsTests(unittest.TestCase):
    def test_contributions_sum_to_original_metrics_with_invalid_slots(self):
        row = diagnose_user(Query(1, (1, 2, 1), (1, 3, 3, 99)), [1, 1, 99, 3], {1, 2, 3}, 4)
        self.assertEqual(row["target_count"], 2)
        self.assertEqual(row["repeat_target_count"], 1)
        self.assertEqual(row["novel_target_count"], 1)
        for metric in ("recall", "ndcg"):
            self.assertAlmostEqual(
                row[f"repeat_{metric}_contribution"] + row[f"novel_{metric}_contribution"],
                row["metrics"][f"{metric}@4"],
            )
        self.assertEqual(row["fill"], 0.5)
        self.assertEqual(row["seen_slots_fraction"], 0.25)

    def test_no_repeat_dataset_has_null_conditional_quality(self):
        row = diagnose_user(Query(1, (1,), (2,)), [2], {1, 2}, 10)
        report = aggregate([row])
        self.assertEqual(report["repeat_analysis"], "no_repeat_targets")
        self.assertIsNone(report["means"]["repeat_conditional_recall"])
        self.assertEqual(report["support"]["repeat_conditional_recall"], 0)
        self.assertEqual(report["means"]["novel_recall_contribution"], 1)
        self.assertEqual(row["fill"], 0.1)

    def test_useful_complementarity_not_just_different_lists(self):
        query = Query(1, (1,), (2, 3, 4))
        a = diagnose_user(query, [2, 3, 5], {1, 2, 3, 4, 5, 6}, 3)
        b = diagnose_user(query, [3, 4, 6], {1, 2, 3, 4, 5, 6}, 3)
        pair = compare_hits([a], [b])
        self.assertEqual(pair["hit_counts"], {"left_only": 1, "right_only": 1, "shared": 1})
        self.assertAlmostEqual(pair["macro_recall_contributions"]["right_only"], 1 / 3)
        self.assertAlmostEqual(pair["mean_valid_item_jaccard"], 1 / 5)
        with self.assertRaises(ValueError):
            compare_hits([a], [])

    def test_empty_and_cold_queries_do_not_enter_warm_analysis(self):
        self.assertIsNone(diagnose_user(Query(1, (), (2,)), [2], {2}, 10))
        self.assertIsNone(diagnose_user(Query(1, (2,), (99,)), [2], {2}, 10))


if __name__ == "__main__":
    unittest.main()
