"""Source integrity and record semantics without downloads or model dependencies."""

import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from sidrec.data.amazon2014 import inspect, read_records, verify


class Amazon2014Tests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_json_and_legacy_records_preserve_text_and_order(self) -> None:
        path = self.root / "records.gz"
        with gzip.open(path, "wt") as stream:
            stream.write(json.dumps({"text": "true false", "flag": True, "missing": None}) + "\n")
            stream.write("\n{'text': 'second', 'flag': False}\n")
        self.assertEqual(
            list(read_records(path)),
            [
                {"text": "true false", "flag": True, "missing": None},
                {"text": "second", "flag": False},
            ],
        )
        path = self.root / "bad.jsonl"
        path.write_text("{'x': object()}\n")
        with self.assertRaisesRegex(ValueError, "bad.jsonl:1"):
            list(read_records(path))

    def inputs(self) -> tuple[Path, Path]:
        reviews, metadata = self.root / "reviews.jsonl", self.root / "metadata.jsonl"
        rows = [("u", "a", 2), ("u", "b", 1), ("u", "a", 1), ("v", "c", 3)]
        reviews.write_text(
            "".join(
                json.dumps({"reviewerID": u, "asin": i, "unixReviewTime": t}) + "\n"
                for u, i, t in rows
            )
        )
        metadata.write_text(
            "{'asin': 'a', 'title': 'A'}\n{'asin': 'a', 'title': 'A'}\n"
            "{'asin': 'b', 'categories': [['Beauty']]}\n{'asin': 'unused'}\n"
        )
        return reviews, metadata

    def test_inspection_counts_duplicates_ties_and_missing_metadata(self) -> None:
        reviews, metadata = self.inputs()
        before = reviews.read_bytes()
        stats = inspect(reviews, metadata)
        self.assertEqual((stats["users"], stats["items"], stats["interactions"]), (2, 3, 4))
        for key in (
            "duplicate_user_item_events",
            "additional_timestamp_ties_within_users",
            "missing_item_metadata",
            "duplicate_metadata_rows",
        ):
            self.assertEqual(stats[key], 1, key)
        self.assertEqual(stats["metadata_field_presence"]["title"], 1)
        self.assertEqual(reviews.read_bytes(), before)

    def test_verification_rejects_changed_bytes_and_wrong_counts(self) -> None:
        reviews, metadata = self.inputs()
        manifest = {
            "format": "sidrec_amazon2014_sources_v1",
            "dataset": "tiny",
            "source": {},
            "files": {
                name: {
                    "filename": path.name,
                    "size_bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for name, path in (("reviews", reviews), ("metadata", metadata))
            },
            "expected_stats": {"users": 2, "items": 3, "interactions": 4},
        }
        self.assertEqual(verify(self.root, manifest)["status"], "verified_raw_inputs")
        manifest["expected_stats"]["users"] = 9
        with self.assertRaisesRegex(ValueError, "Dataset counts differ"):
            verify(self.root, manifest)
        manifest["expected_stats"]["users"] = 2
        reviews.write_text(reviews.read_text().replace('"a"', '"z"'))
        with self.assertRaisesRegex(ValueError, "SHA256"):
            verify(self.root, manifest)


if __name__ == "__main__":
    unittest.main()
