"""Check provenance and package structure without importing or training models."""

import ast
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOTS = (ROOT / "reproduced",)


class SourceLayoutTests(unittest.TestCase):
    def test_provenance_maps_to_existing_files(self) -> None:
        records = []
        for directory in ("reproduced",):
            central = ROOT / directory / "sources.json"
            records.extend(
                (central, ROOT / directory / source.get("local_directory", method), source)
                for method, source in json.loads(central.read_text()).items()
            )
        for manifest, model_dir, source in records:
            if "source_files" in source:
                # Anonymous releases expose file content hashes without a Git commit.
                self.assertTrue(source["source"].startswith("https://"))
                self.assertTrue(source["source_files"])
                for name, digest in source["source_files"].items():
                    self.assertTrue(name)
                    self.assertRegex(digest, r"^[a-f0-9]{64}$")
                if source.get("immutable_commit") is not None:
                    self.assertRegex(source["immutable_commit"], r"^[a-f0-9]{40}$")
                continue
            # Some manifests map local files to origins; consulted-source
            # inventories instead record upstream paths and hash strings.
            pins = [source] if "repository" in source else [source["author"], source["rectools"]]
            with self.subTest(manifest=manifest):
                for pin in pins:
                    self.assertRegex(pin.get("commit", pin.get("revision", "")), r"^[a-f0-9]{40}$")
                    self.assertTrue(pin["repository"].startswith("https://"))
                entries = source.get("files", source.get("source_sha256", {}))
                self.assertTrue(entries)
            for name, entry in entries.items():
                with self.subTest(manifest=manifest, file=name):
                    if isinstance(entry, str):
                        self.assertTrue(name)
                        self.assertRegex(entry, r"^[a-f0-9]{64}$")
                        continue
                    path = model_dir / name
                    self.assertTrue(path.resolve().is_relative_to(model_dir.resolve()))
                    self.assertTrue(path.is_file(), str(path))
                    for original in [entry, *entry.get("additional_sources", [])]:
                        self.assertTrue(original["source_path"])
                        self.assertRegex(original["source_sha256"], r"^[a-f0-9]{64}$")

    def test_shared_metadata_keeps_notices_and_one_model_readme(self) -> None:
        notice = (ROOT / "LICENSES.md").read_text()
        for directory in ("reproduced",):
            sources = json.loads((ROOT / directory / "sources.json").read_text())
            for method, source in sources.items():
                local = source.get("local_directory", method)
                folder = ROOT / directory / local
                if not source.get("reference_only", False):
                    self.assertEqual(sorted(p.name for p in folder.glob("*.md")), ["README.md"])
                    self.assertFalse(list(folder.glob("*MANIFEST.json")))
                for name, record in source.get("notice_files", {}).items():
                    if name == "CITATION.cff":
                        content = source["citation_cff"]
                    else:
                        prefix = method
                        marker = f"## {prefix}: {name}\n\n```text\n"
                        content = notice.split(marker, 1)[1].split("\n```", 1)[0]
                    self.assertEqual(hashlib.sha256(content.encode()).hexdigest(), record["sha256"])

    def test_python_311_syntax_and_local_imports(self) -> None:
        for path in (path for folder in SOURCE_ROOTS for path in folder.rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path), feature_version=(3, 11))
            for node in ast.walk(tree):
                targets = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.level:
                        parent = path.parent
                        for _ in range(node.level - 1):
                            parent = parent.parent
                        targets.append(parent / node.module.replace(".", "/"))
                    elif node.module.startswith(("baselines.", "reproduced.")):
                        targets.append(ROOT / node.module.replace(".", "/"))
                    self.assertNotIn(node.module.split(".")[0], ("genrec", "LLaDA"))
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], ("genrec", "LLaDA"))
                        if alias.name.startswith(("baselines.", "reproduced.")):
                            targets.append(ROOT / alias.name.replace(".", "/"))
                for target in targets:
                    with self.subTest(file=path, module=str(target)):
                        self.assertTrue(target.is_dir() or target.with_suffix(".py").is_file())

    def test_no_single_implementation_lifecycle_modules(self) -> None:
        for folder in (child for source in SOURCE_ROOTS for child in source.iterdir()):
            if folder.is_dir():
                for name in (
                    "base_model.py",
                    "base_dataset.py",
                    "base_tokenizer.py",
                    "base_trainer.py",
                    "runtime.py",
                    "pipeline.py",
                ):
                    self.assertFalse((folder / name).exists(), str(folder / name))

    def test_no_copied_repository_trees(self) -> None:
        for name in ("upstream", "grid_upstream", "genrec"):
            for folder in SOURCE_ROOTS:
                self.assertFalse(list(folder.rglob(name)), name)


if __name__ == "__main__":
    unittest.main()
