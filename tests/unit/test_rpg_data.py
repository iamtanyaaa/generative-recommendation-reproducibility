"""Native RPG input parsing preserves the author recipe and rejects executable records."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from reproduced.rpg.data import AmazonReviews2014


class RPGDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.dataset = AmazonReviews2014.__new__(AmazonReviews2014)

    def parse(self, text):
        path = self.directory / "records.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write(text)
        return list(self.dataset._parse_gz(str(path)))

    def test_json_and_legacy_literals_preserve_author_normalization(self):
        record = {"title": "true false untrue", "flag": True}
        expected = {"title": "True False unTrue", "flag": True}
        self.assertEqual(self.parse(json.dumps(record) + "\n\n" + repr(record)), [expected] * 2)

    def test_invalid_record_is_not_silently_dropped(self):
        with self.assertRaises((ValueError, SyntaxError)):
            self.parse('{"asin": "valid"}\nnot a record\n')

    def test_expressions_are_never_executed(self):
        marker = self.directory / "executed"
        with self.assertRaises(ValueError):
            self.parse(f"__import__('pathlib').Path({str(marker)!r}).touch()")
        self.assertFalse(marker.exists())

    def test_raw_metadata_is_saved_and_reloaded(self):
        metadata = {"item": {"title": "true to colour"}}
        self.dataset.config = {"metadata": "raw"}
        self.dataset.id_mapping = {"item2id": {"item": 1}}
        self.dataset.log = Mock()
        self.dataset._load_metadata = Mock(return_value=metadata)
        self.assertEqual(self.dataset._process_meta("unused", str(self.directory)), metadata)
        self.assertEqual(self.dataset._process_meta("unused", str(self.directory)), metadata)
        self.dataset._load_metadata.assert_called_once()


if __name__ == "__main__":
    unittest.main()
