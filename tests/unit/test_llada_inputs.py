"""Public native inputs are usable only after their compressed bytes match the pin."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reproduced.llada_rec import inputs


class ScientificInputTests(unittest.TestCase):
    def test_download_verify_and_preserve_existing_inputs(self):
        content = b"fixture compressed bytes"
        record = {
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "source_url": "https://example.invalid/archive.gz",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "source.json"
            manifest.write_text(json.dumps({"files": {"archive.gz": record}}))
            raw = root / "raw"
            with patch.object(inputs, "MANIFEST", manifest):
                with patch.object(
                    inputs.urllib.request, "urlopen", return_value=io.BytesIO(content)
                ):
                    inputs.prepare_inputs(raw, download=True)
                with patch.object(inputs.urllib.request, "urlopen") as network:
                    inputs.prepare_inputs(raw, download=True)
                    inputs.prepare_inputs(raw)
                    network.assert_not_called()
                self.assertEqual((raw / "archive.gz").read_bytes(), content)
                self.assertEqual(
                    json.loads((raw / "manifest.json").read_text()),
                    json.loads(manifest.read_text()),
                )
                (raw / "archive.gz").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "checksum differs"):
                    inputs.prepare_inputs(raw, download=True)
                self.assertEqual((raw / "archive.gz").read_bytes(), b"corrupt")

    def test_bad_download_is_not_published(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "source.json"
            manifest.write_text(
                json.dumps(
                    {
                        "files": {
                            "archive.gz": {
                                "size_bytes": 4,
                                "sha256": "0" * 64,
                                "source_url": "https://example.invalid/archive.gz",
                            }
                        }
                    }
                )
            )
            raw = root / "raw"
            with (
                patch.object(inputs, "MANIFEST", manifest),
                patch.object(inputs.urllib.request, "urlopen", return_value=io.BytesIO(b"oops")),
            ):
                with self.assertRaisesRegex(ValueError, "checksum differs"):
                    inputs.prepare_inputs(raw, download=True)
            self.assertEqual(list(raw.iterdir()), [])

    def test_input_directory_must_be_external(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            inputs.prepare_inputs(inputs.ROOT / "data")
