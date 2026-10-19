"""Native EPIC input contracts, including chronology ties and fixed SID alignment."""

import json
import tempfile
import unittest
from pathlib import Path

from reproduced.epic.data import digest, load_catalog, prepare


class EPICDataTests(unittest.TestCase):
    def test_native_split_keeps_ties_and_repeated_consumption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "reviews.jsonl"
            # Intentionally not chronological; tied c/d retain their source order.
            events = [(5, "f"), (2, "c"), (1, "a"), (2, "d"), (3, "a"), (4, "e")]
            source.write_text(
                "".join(
                    json.dumps(dict(reviewerID="u", asin=item, unixReviewTime=time)) + "\n"
                    for time, item in events
                )
            )
            output = root / "prepared"
            manifest = prepare(
                source, output, dict(format="amazon2014", require_paper_counts=False), 2
            )

            def read(split):
                return [
                    json.loads(line)
                    for line in (output / f"{split}.jsonl").read_text().splitlines()
                ]

            self.assertEqual(
                [(row["history_item_ids"], row["target_item_id"]) for row in read("train")],
                [(["a"], "c"), (["a", "c"], "d"), (["c", "d"], "a")],
            )
            self.assertEqual(read("validation")[0]["history_item_ids"], ["d", "a"])
            self.assertEqual(read("validation")[0]["target_item_id"], "e")
            self.assertEqual(read("test")[0]["history_item_ids"], ["a", "e"])
            self.assertEqual(read("test")[0]["target_item_id"], "f")
            self.assertEqual(manifest["stats"], dict(users=1, items=5, interactions=6))
            self.assertEqual(manifest["sources"], {source.name: digest(source)})
            with self.assertRaisesRegex(ValueError, "empty output"):
                prepare(source, output, dict(format="amazon2014", require_paper_counts=False), 2)

    def test_fixed_sids_align_by_item_id_and_keep_collisions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "catalog.json").write_text(json.dumps(dict(item_ids=["b", "a", "c"])))
            sids = root / "items.sem_ids"
            sids.write_text(json.dumps({"a": [0, 1], "c": [1, 0], "b": [0, 1]}))
            items, codes = load_catalog(root, sids, 2, 2, digest(sids))
            self.assertEqual(items, ["b", "a", "c"])
            self.assertEqual(codes.tolist(), [[0, 1], [0, 1], [1, 0]])
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_catalog(root, sids, 2, 2, "0" * 64)
            for mapping, message in [
                ({"a": [0, 1], "b": [0, 1]}, "different item IDs"),
                ({"a": [0, 1], "b": [0, 1], "c": [True, 0]}, "Invalid SID code"),
                ({"a": [0, 1], "b": [0, 1], "c": [2, 0]}, "Invalid SID code"),
                ({"a": [0, 1], "b": [0, 1], "c": [1]}, "Invalid SID shape"),
            ]:
                with self.subTest(mapping=mapping):
                    sids.write_text(json.dumps(mapping))
                    with self.assertRaisesRegex(ValueError, message):
                        load_catalog(root, sids, 2, 2)


if __name__ == "__main__":
    unittest.main()
