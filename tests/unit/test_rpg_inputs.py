"""Public input delivery must never publish unverified or replace existing bytes."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reproduced.rpg import inputs


class RPGInputsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name).resolve()
        self.payload = b"compressed archive fixture"
        self.record = {
            "filename": "reviews.json.gz",
            "size_bytes": len(self.payload),
            "sha256": hashlib.sha256(self.payload).hexdigest(),
            "url": "https://example.org/reviews.json.gz",
        }

    def test_real_manifest_urls_match_native_digests(self):
        records = inputs.sources()
        self.assertEqual(set(records), {"reviews", "metadata"})
        for record in records.values():
            self.assertTrue(record["url"].startswith("https://snap.stanford.edu/"))
            self.assertTrue(record["url"].endswith(record["filename"]))

    def test_verify_default_never_downloads(self):
        with patch.object(inputs.urllib.request, "urlopen") as request:
            with self.assertRaises(FileNotFoundError):
                inputs.deliver(self.directory, self.record)
            path = self.directory / self.record["filename"]
            path.write_bytes(self.payload)
            self.assertEqual(inputs.deliver(self.directory, self.record), path)
            request.assert_not_called()

    def test_verified_download_preserves_bytes_and_cleans_temporary(self):
        with patch.object(inputs.urllib.request, "urlopen", return_value=io.BytesIO(self.payload)):
            path = inputs.deliver(self.directory, self.record, download=True)
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertEqual(list(self.directory.iterdir()), [path])

    def test_verify_inputs_returns_bound_metadata_without_network(self):
        path = self.directory / self.record["filename"]
        path.write_bytes(self.payload)
        with patch.object(inputs, "sources", return_value={"reviews": self.record}):
            with patch.object(inputs.urllib.request, "urlopen") as request:
                report = inputs.verify_inputs(self.directory)
                request.assert_not_called()
        self.assertEqual(report["reviews"]["path"], str(path))
        self.assertEqual(report["reviews"]["sha256"], self.record["sha256"])

    def test_bad_size_or_digest_never_published(self):
        for payload in (b"short", self.payload + b"long", b"x" * len(self.payload)):
            with self.subTest(payload=payload):
                with patch.object(
                    inputs.urllib.request, "urlopen", return_value=io.BytesIO(payload)
                ):
                    with self.assertRaises(ValueError):
                        inputs.deliver(self.directory, self.record, download=True)
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_bad_existing_file_never_overwritten(self):
        path = self.directory / self.record["filename"]
        path.write_bytes(b"existing")
        with patch.object(inputs.urllib.request, "urlopen") as request:
            with self.assertRaises(ValueError):
                inputs.deliver(self.directory, self.record, download=True)
            request.assert_not_called()
        self.assertEqual(path.read_bytes(), b"existing")

    def test_interrupted_download_cleans_temporary(self):
        with patch.object(inputs.urllib.request, "urlopen", side_effect=OSError("offline")):
            with self.assertRaises(OSError):
                inputs.deliver(self.directory, self.record, download=True)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_repository_destination_rejected(self):
        with self.assertRaises(ValueError):
            inputs.deliver(inputs.ROOT / "downloaded", self.record, download=True)

    def test_concurrent_destination_never_replaced(self):
        path = self.directory / self.record["filename"]

        def competing_writer(source, destination):
            path.write_bytes(b"other process")
            raise FileExistsError()

        with patch.object(inputs.urllib.request, "urlopen", return_value=io.BytesIO(self.payload)):
            with patch.object(inputs.os, "link", side_effect=competing_writer):
                with self.assertRaises(ValueError):
                    inputs.deliver(self.directory, self.record, download=True)
        self.assertEqual(path.read_bytes(), b"other process")
        self.assertEqual(list(self.directory.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
