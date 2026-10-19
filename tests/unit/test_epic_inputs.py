"""EPIC's published SIDs must arrive as verified bytes, not a repository page."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reproduced.epic import inputs


class EPICInputTests(unittest.TestCase):
    def test_download_verify_and_preserve_inputs(self):
        content = b"fixture input"
        record = {
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "source_url": "https://example.invalid/input",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(inputs, "sources", return_value={"raw/reviews.gz": record}):
                with patch.object(
                    inputs.urllib.request, "urlopen", return_value=io.BytesIO(content)
                ):
                    inputs.prepare_inputs(root, download=True)
                with patch.object(inputs.urllib.request, "urlopen") as network:
                    inputs.prepare_inputs(root, download=True)
                    inputs.prepare_inputs(root)
                    network.assert_not_called()
                (root / "raw/reviews.gz").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "differs"):
                    inputs.prepare_inputs(root, download=True)
                self.assertEqual((root / "raw/reviews.gz").read_bytes(), b"changed")

    def test_html_or_corruption_not_published(self):
        record = {"size_bytes": 1, "sha256": "0" * 64, "source_url": "https://example.invalid"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch.object(inputs, "sources", return_value={"beauty.sem_ids": record}),
                patch.object(inputs.urllib.request, "urlopen", return_value=io.BytesIO(b"<html>")),
            ):
                with self.assertRaisesRegex(ValueError, "differs"):
                    inputs.prepare_inputs(root, download=True)
            self.assertEqual(list(root.iterdir()), [])

    def test_public_manifest_sources(self):
        records = inputs.sources()
        self.assertEqual(set(records), {"raw/reviews_Beauty_5.json.gz", "beauty.sem_ids"})
        self.assertEqual(
            records["beauty.sem_ids"]["source_url"],
            "https://anonymous.4open.science/api/repo/EPIC/file/semantic_ids/beauty.sem_ids",
        )
        self.assertEqual(records["beauty.sem_ids"]["size_bytes"], 413807)

    def test_input_directory_must_be_external(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            inputs.prepare_inputs(inputs.ROOT / "data")
