"""Encoder origin checks need no model runtime or network."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sidrec.experiments.encoder_identity import verify_encoder


class EncoderIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.encoder = self.root / "encoder"
        self.encoder.mkdir()
        files = {"config.json": b"{}", "model.safetensors": b"weights"}
        inventory = {}
        for name, content in files.items():
            (self.encoder / name).write_bytes(content)
            digest = (
                {"sha256": hashlib.sha256(content).hexdigest()}
                if name.endswith("safetensors")
                else {"git_blob_sha1": hashlib.sha1(b"blob 2\0" + content).hexdigest()}
            )
            inventory[name] = {"bytes": len(content), **digest}
        self.manifest = self.root / "inventory.json"
        self.manifest.write_text(
            json.dumps(
                {
                    "repository": "example/encoder",
                    "revision": "pinned",
                    "required": ["config.json"],
                    "weight_alternatives": [["model.safetensors"]],
                    "files": inventory,
                }
            )
        )
        patcher = patch("sidrec.experiments.encoder_identity.MANIFEST", self.manifest)
        patcher.start()
        self.addCleanup(patcher.stop)

    def verify(self):
        return verify_encoder(self.encoder, "example/encoder", "pinned")

    def test_matching_bytes_and_hub_bookkeeping(self):
        cache = self.encoder / ".cache/huggingface"
        cache.mkdir(parents=True)
        (cache / "download.lock").write_text("local bookkeeping")
        self.assertEqual(len(self.verify()["files_sha256"]), 2)

    def test_wrong_weights_with_same_size_are_rejected(self):
        (self.encoder / "model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differs"):
            self.verify()

    def test_wrong_config_with_same_size_is_rejected(self):
        (self.encoder / "config.json").write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "differs"):
            self.verify()

    def test_missing_weights_are_rejected(self):
        (self.encoder / "model.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.verify()

    def test_extra_loader_config_is_rejected(self):
        (self.encoder / "adapter_config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            self.verify()

    def test_wrong_revision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No trusted"):
            verify_encoder(self.encoder, "example/encoder", "other")


if __name__ == "__main__":
    unittest.main()
