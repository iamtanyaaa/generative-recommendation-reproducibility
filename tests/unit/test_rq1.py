"""Matched targets, original rank slots, and report identity for RQ1."""

import io
import json
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from benchmark.data import Event, Query, evaluation_queries
from benchmark.evaluator import evaluate
from benchmark.rq1 import (
    PROTOCOL,
    TargetComparison,
    check_reference,
    summarize,
    validate_checkpoint,
)


class RQ1Tests(unittest.TestCase):
    def test_cold_first_target_is_not_replaced_and_cohorts_match(self):
        queries = [
            Query(1, (1,), (2, 3, 2)),
            Query(2, (1,), (99, 2)),  # Still included in the original warm window metric.
            Query(3, (), (2,)),
            Query(4, (1,), (3,)),
        ]
        predictions = [(1, [2, 2, 99, 3]), (2, [2]), (3, [2]), (4, [2, 3])]
        stream = io.StringIO()
        observer = TargetComparison({1, 2, 3}, stream)
        result = evaluate(queries, predictions, {1, 2, 3}, on_user=observer)
        self.assertEqual(result, evaluate(queries, predictions, {1, 2, 3}))
        report = observer.report()
        self.assertEqual(result["counts"]["scored_users"]["warm"], 3)
        self.assertEqual(report["counts"]["matched_users"], 2)
        self.assertEqual(report["counts"]["cold_first_target"], 1)
        self.assertEqual(report["counts"]["no_history"], 1)
        next_score = (1 + 1 / math.log2(3)) / 2
        window_score = ((1 + 1 / math.log2(5)) / (1 + 1 / math.log2(3)) + 1 / math.log2(3)) / 2
        self.assertAlmostEqual(report["metrics"]["next_item"]["ndcg@10"], next_score)
        self.assertAlmostEqual(report["metrics"]["window"]["ndcg@10"], window_score)
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(rows[0]["item_ids"], [2, 2, 99, 3])
        self.assertEqual(rows[1]["first_target"], 99)
        self.assertFalse(rows[1]["matched"])
        self.assertIsNone(rows[1]["next_item"])
        self.assertIsNotNone(rows[1]["window"])

    def test_first_event_preserves_repeats_and_timestamp_ties(self):
        for scale in (1, 1000):
            queries = list(
                evaluation_queries(
                    [Event(7, 4, 10 * scale)],
                    [Event(7, 9, 11 * scale), Event(7, 4, 11 * scale), Event(7, 9, 12 * scale)],
                    1,
                )
            )
            self.assertEqual(queries, [Query(7, (4,), (9, 4), first_target_tied=True)])
        comparison = TargetComparison({4, 9}, io.StringIO())
        evaluate(queries, [(7, [9, 4])], {4, 9}, on_user=comparison)
        self.assertEqual(comparison.report()["counts"]["first_ties"], 1)

    def test_empty_cohort_and_invalid_refit_history_are_explicit(self):
        comparison = TargetComparison({1}, io.StringIO())
        evaluate([Query(1, (1,), (99, 1))], [(1, [1])], {1}, on_user=comparison)
        self.assertEqual(comparison.report()["metrics"], {"next_item": {}, "window": {}})
        with self.assertRaisesRegex(ValueError, "Refit history"):
            comparison(Query(1, (99,), (1,)), [1], [1])

    def test_only_final_refit_is_eligible(self):
        saved = {
            "config": {
                "phase": "refit",
                "fit_splits": ["train", "validation"],
                "protocol": "fixed_window_refit_catalog_v1",
                "profile": {"model": "rpg", "phase": "refit"},
            },
            "validation": None,
        }
        validate_checkpoint(saved)
        for key, value in (("phase", "select"), ("fit_splits", ["train"]), ("protocol", "other")):
            invalid = deepcopy(saved)
            invalid["config"][key] = value
            with self.assertRaisesRegex(ValueError, "final train"):
                validate_checkpoint(invalid)

    def test_reference_mismatch_and_summary_cohort_guards(self):
        window = evaluate([Query(1, (1,), (2,))], [(1, [2])], {1, 2})
        self.assertEqual(check_reference(window, window)["status"], "passed")
        wrong = deepcopy(window)
        wrong["metrics"]["warm"]["ndcg@10"] = 0.5
        self.assertEqual(check_reference(window, wrong)["status"], "mismatch")
        metric = window["metrics"]["warm"]
        report = {
            "protocol": PROTOCOL,
            "status": "complete",
            "dataset": "fixture",
            "model": "rpg",
            "manifest_sha256": "manifest",
            "data_sha256": {"test": "test"},
            "catalog_sha256": "catalog",
            "checkpoint_sha256": "weights",
            "topk": [5, 10, 20],
            "reference_check": {"status": "passed"},
            "window": window,
            "comparison": {
                "cohort_sha256": "cohort",
                "counts": {"matched_users": 1},
                "metrics": {"next_item": metric, "window": metric},
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            first, second = (Path(temporary) / name for name in ("rpg.json", "esasrec.json"))
            first.write_text(json.dumps(report))
            report["model"] = "esasrec"
            second.write_text(json.dumps(report))
            rows = summarize([first, second])["datasets"]["fixture"]["models"]
            self.assertEqual(rows["rpg"]["ranks"]["next_item_matched"], 1)
            self.assertEqual(rows["rpg"]["relative_to_esasrec_percent"]["window_matched"], 0.0)
            with self.assertRaisesRegex(ValueError, "Multiple reports"):
                summarize([first, first])
            report["comparison"]["cohort_sha256"] = "different"
            second.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different data"):
                summarize([first, second])


if __name__ == "__main__":
    unittest.main()
