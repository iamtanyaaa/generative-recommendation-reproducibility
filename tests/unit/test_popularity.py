import unittest

from benchmark.popularity import analyze_popularity, build_popularity_groups


class PopularityTests(unittest.TestCase):
    def test_unique_users_ties_and_mass(self):
        histories = {1: [1, 1, 2, 3, 4, 5], 2: [3, 4, 5], 3: [5]}
        result = build_popularity_groups(histories)
        self.assertEqual(result["pretest_user_item_mass"], 9)
        self.assertEqual(result["groups"]["low"]["item_ids"], [1, 2])
        self.assertEqual(result["groups"]["medium"]["item_ids"], [3, 4])
        self.assertEqual(result["groups"]["high"]["item_ids"], [5])

    def test_macro_conditional_additivity_and_invalid_slots(self):
        grouping = {
            "groups": {
                name: {"item_ids": ids}
                for name, ids in [("low", [1, 2]), ("medium", [3]), ("high", [4])]
            }
        }
        rows = [
            {"uid": 1, "targets": [1, 2, 3], "rankings": {"a": [1, 1, 99, 3]}},
            {"uid": 2, "targets": [4, 4], "rankings": {"a": [4, 2]}},
        ]
        result = analyze_popularity(rows, grouping, k=3)
        model = result["models"]["a"]
        self.assertAlmostEqual(model["recall"], 2 / 3)
        self.assertAlmostEqual(model["fill"], 1 / 2)
        self.assertAlmostEqual(model["groups"]["low"]["conditional_recall"], 1 / 2)
        self.assertAlmostEqual(model["groups"]["low"]["recall_contribution"], 1 / 6)
        self.assertEqual(model["groups"]["medium"]["conditional_recall"], 0)
        self.assertEqual(model["groups"]["high"]["conditional_recall"], 1)
        self.assertEqual(model["groups"]["low"]["catalog_coverage"], 1)
        self.assertAlmostEqual(
            sum(g["recall_contribution"] for g in model["groups"].values()), model["recall"]
        )
        self.assertAlmostEqual(sum(g["exposure"] for g in model["groups"].values()), model["fill"])

    def test_unsupported_is_null_and_cohort_is_strict(self):
        grouping = {"groups": {str(i): {"item_ids": [i]} for i in (1, 2, 3)}}
        rows = [{"uid": 1, "targets": [1], "rankings": {"a": [1]}}]
        result = analyze_popularity(rows, grouping)
        self.assertIsNone(result["models"]["a"]["groups"]["2"]["conditional_recall"])
        with self.assertRaises(ValueError):
            analyze_popularity(
                rows + [{"uid": 2, "targets": [2], "rankings": {"b": [2]}}], grouping
            )

    def test_insufficient_ties_and_missing_reach_rejected(self):
        with self.assertRaises(ValueError):
            build_popularity_groups({1: [1, 2, 3]})
        with self.assertRaises(ValueError):
            build_popularity_groups({1: [1]}, catalog=[1, 2])

    def test_boundaries_minimize_joint_distance(self):
        histories = {u: [i for i in range(1, 7) if u < i] for u in range(6)}
        result = build_popularity_groups(histories)
        masses = [
            result["groups"][name]["pretest_user_item_mass"] for name in ("low", "medium", "high")
        ]
        actual = abs(3 * masses[0] - 21) + abs(3 * sum(masses[:2]) - 42)
        prefix = [0, 1, 3, 6, 10, 15, 21]
        expected = min(
            abs(3 * prefix[a] - 21) + abs(3 * prefix[b] - 42)
            for a in range(1, 5)
            for b in range(a + 1, 6)
        )
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
