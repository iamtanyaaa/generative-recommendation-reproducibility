"""Malformed input must not silently change DiffGRM sequences or splits."""

import gzip
import tempfile
import unittest
from pathlib import Path

from reproduced.diffgrm.data import AmazonReviews2014


class DiffGRMDataTests(unittest.TestCase):
    def test_json_and_legacy_records_preserve_order_and_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "reviews.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                stream.write('{"asin": "first", "text": "true false"}\n\n')
                stream.write("{'asin': 'second', 'flag': True}\n")
            dataset = AmazonReviews2014.__new__(AmazonReviews2014)
            self.assertEqual(
                list(dataset._parse_gz(str(path))),
                [{"asin": "first", "text": "true false"}, {"asin": "second", "flag": True}],
            )

    def test_invalid_line_reports_file_and_position(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "reviews.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                stream.write('{"asin": "first"}\n\ninvalid record\n')
            dataset = AmazonReviews2014.__new__(AmazonReviews2014)
            with self.assertRaises(ValueError) as raised:
                list(dataset._parse_gz(str(path)))
            self.assertIn(f"{path}:3:", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
