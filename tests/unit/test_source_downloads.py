"""Reject damaged downloads without poisoning the local source cache."""

import gzip
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sidrec.data.config import Source
from sidrec.data.sources import acquire


class SourceDownloadTests(unittest.TestCase):
    def test_bad_download_can_be_retried_without_manual_cleanup(self):
        payload = b'{"item": "a"}\n'
        source = Source(
            "events.jsonl",
            "jsonl",
            url="https://example.org/events.jsonl",
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        recipe = SimpleNamespace(sources=[source])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("sidrec.data.sources.urlopen", return_value=io.BytesIO(b"damaged")):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    acquire(recipe, root, download=True)
            self.assertEqual(list(root.iterdir()), [])
            with patch("sidrec.data.sources.urlopen", return_value=io.BytesIO(payload)):
                report = acquire(recipe, root, download=True)
            self.assertEqual((root / source.path).read_bytes(), payload)
            self.assertEqual(report[source.path]["sha256"], source.sha256)

    def test_compressed_delivery_checks_decoded_source_bytes(self):
        payload = b'{"item": "a"}\n'
        source = Source(
            "events.jsonl",
            "jsonl",
            url="https://example.org/events.jsonl.gz",
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        with tempfile.TemporaryDirectory() as folder:
            with patch(
                "sidrec.data.sources.urlopen", return_value=io.BytesIO(gzip.compress(payload))
            ):
                acquire(SimpleNamespace(sources=[source]), folder, download=True)
            self.assertEqual((Path(folder) / source.path).read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
