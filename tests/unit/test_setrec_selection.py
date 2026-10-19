"""SETRec beta selection must use validation precision rather than printed digits."""

import unittest

from reproduced.setrec.evaluator import select_beta


class SETRecSelectionTests(unittest.TestCase):
    def test_prefers_better_metric_even_when_report_rounding_ties(self) -> None:
        values = {0.1: 0.01061, 0.2: 0.01064}
        self.assertEqual(round(values[0.1], 4), round(values[0.2], 4))
        calls = []

        def validate(beta: float) -> dict[str, float]:
            calls.append(beta)
            return {"recall@5": values[beta]}

        beta, rows = select_beta([0.1, 0.2], "recall@5", validate)
        self.assertEqual(beta, 0.2)
        self.assertEqual(calls, [0.1, 0.2])
        self.assertEqual(rows[1]["recall@5"], values[0.2])

    def test_exact_tie_preserves_grid_order_including_zero(self) -> None:
        beta, _ = select_beta([0.0, 0.1], "recall@5", lambda _: {"recall@5": 0.5})
        self.assertEqual(beta, 0.0)

    def test_rejects_invalid_grid_before_evaluation(self) -> None:
        for candidates in ([], [-0.1], [1.1], [float("nan")], [float("inf")]):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                select_beta(candidates, "recall@5", lambda _: self.fail("Invalid grid was scored"))

    def test_rejects_missing_and_nonfinite_selection_metric(self) -> None:
        for values in ({}, {"recall@5": float("nan")}, {"recall@5": float("inf")}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                select_beta([0.1], "recall@5", lambda _: values)


if __name__ == "__main__":
    unittest.main()
