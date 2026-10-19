"""Dataset policy checks with explicit examples, independent of model training."""

import unittest
from dataclasses import replace

import polars as pl

from sidrec.data.config import load_recipe
from sidrec.data.preprocessing import core, event_split, prepare


def events(rows):
    return pl.DataFrame(rows, schema=["uid", "item_id", "timestamp"], orient="row")


class PreprocessingTests(unittest.TestCase):
    def test_global_cutoffs_keep_timestamp_ties_together(self):
        timestamps = [1] * 10 + [2] * 5 + [3] * 3 + [4] * 2
        frame = events([("u", str(i), time) for i, time in enumerate(timestamps)])
        parts, bounds = event_split(frame)
        self.assertEqual(bounds, {"validation_start": 2, "test_start": 3})
        self.assertEqual([part.height for part in parts.values()], [10, 5, 5])
        self.assertEqual(parts["train"]["timestamp"].unique().to_list(), [1])
        self.assertEqual(parts["validation"]["timestamp"].unique().to_list(), [2])
        self.assertEqual(set(parts["test"]["timestamp"]), {3, 4})

    def test_core_repeats_count_only_for_event_degree_and_pruning_is_iterative(self):
        repeated = events([("u", "a", i) for i in range(5)])
        self.assertEqual(core(repeated, 5, "events")[0].height, 5)
        self.assertEqual(core(repeated, 5, "unique_neighbors")[0].height, 0)
        chain = events(
            [("u1", "a", 1), ("u1", "b", 2), ("u2", "b", 3), ("u2", "c", 4), ("u3", "c", 5)]
        )
        result, history = core(chain, 2)
        self.assertEqual(result.height, 0)
        self.assertGreater(len(history), 1)

    def test_author_split_rows_and_cold_users_are_preserved(self):
        recipe = replace(load_recipe("amazon-2023-video-games"), expected_input_events=0)
        frames = {
            "train": events([("u", "a", 1), ("u", "a", 2)]),
            "validation": events([("cold", "b", 3)]),
            "test": events([("cold", "b", 4), ("u", "c", 5)]),
        }
        parts, mapping, _, _, stats = prepare(frames, recipe)
        self.assertEqual([part.height for part in parts.values()], [2, 1, 2])
        self.assertEqual(mapping["raw_item_id"].to_list(), ["a", "b", "c"])
        self.assertEqual(stats["cold_filtering"]["validation"]["cold_user_events_removed"], 0)

    def test_yambda_gaps_repeats_and_full_period_core(self):
        recipe = load_recipe("yambda-50m")
        frame = events(
            [
                (10, 100, 1),
                (10, 100, 2),
                (10, 100, 25_823_600),
                (10, 100, 25_825_400),
                (10, 100, 25_911_800),
                (10, 100, 25_913_600),
                (20, 200, 25_913_601),
            ]
        )
        parts, mapping, users, _, stats = prepare({"interactions": frame}, recipe)
        self.assertEqual([part.height for part in parts.values()], [2, 1, 1])
        self.assertEqual(stats["after_core"], 6)
        self.assertEqual(stats["gap_events_removed"], 2)
        self.assertEqual(mapping["raw_item_id"].to_list(), [100])
        self.assertIsNone(users)
        self.assertEqual(parts["train"]["uid"].to_list(), [10, 10])

    def test_yelp_latest_pair_then_distinct_neighbor_core(self):
        recipe = load_recipe("yelp")
        rows = [(f"u{u}", f"i{i}", 1 + i * 5 + u) for u in range(5) for i in range(5)]
        rows += [("u0", "i0", 30), ("outside", "i0", 31)]
        parts, mapping, _, _, stats = prepare({"interactions": events(rows)}, recipe)
        self.assertEqual(stats["after_deduplication"], 26)
        self.assertEqual(stats["after_core"], 25)
        self.assertEqual(sum(part.height for part in parts.values()), 25)
        all_events = pl.concat(list(parts.values())).join(mapping, on="item_id")
        selected = all_events.filter((pl.col("uid") == 1) & (pl.col("raw_item_id") == "i0"))
        self.assertEqual(selected["timestamp"].to_list(), [30])


if __name__ == "__main__":
    unittest.main()
