"""Public input delivery tests with a local Git release; no network or ML imports."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reproduced.setrec import inputs


class SETRecInputsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repository = self.root / "author"
        self.repository.mkdir()
        self.git("init", "--quiet")
        folder = self.repository / "data" / "toys"
        folder.mkdir(parents=True)
        for name in inputs.FILES:
            (folder / name).write_bytes(f"fixture:{name}".encode())
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.test",
            "commit",
            "-qm",
            "fixture",
        )
        revision = self.git("rev-parse", "HEAD").strip()
        self.patch = patch.object(inputs, "REVISION", revision)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repository), *args], text=True)

    def test_export_committed_bytes_and_hashes(self):
        (self.repository / "data/toys/training_dict.npy").write_bytes(b"uncommitted")
        output = self.root / "export"
        manifest = inputs.export_inputs(self.repository, output)
        for name in inputs.FILES:
            expected = f"fixture:{name}".encode()
            self.assertEqual((output / name).read_bytes(), expected)
            self.assertEqual(
                manifest["files"][name]["sha256"], hashlib.sha256(expected).hexdigest()
            )
        self.assertEqual(json.loads((output / "release.json").read_text()), manifest)

    def test_existing_directory_is_preserved(self):
        output = self.root / "export"
        output.mkdir()
        (output / "existing").write_text("keep")
        with self.assertRaises(FileExistsError):
            inputs.export_inputs(self.repository, output)
        self.assertEqual((output / "existing").read_text(), "keep")

    def test_missing_release_file_leaves_no_partial_output(self):
        output = self.root / "export"
        with patch.object(inputs, "FILES", (*inputs.FILES, "missing.npy")):
            with self.assertRaises(subprocess.CalledProcessError):
                inputs.export_inputs(self.repository, output)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
