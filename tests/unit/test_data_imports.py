"""Native prepared-data readers must not require the Parquet preprocessing stack."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class DataImportTests(unittest.TestCase):
    def test_named_recipe_outside_checkout(self):
        root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(root / "src")
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", "from sidrec.data import load_recipe; load_recipe('yelp')"],
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_native_imports_without_polars(self):
        root = Path(__file__).resolve().parents[2]
        script = """
import importlib.abc
import sys

class WithoutPolars(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "polars" or fullname.startswith("polars."):
            raise ModuleNotFoundError("polars deliberately unavailable", name="polars")

sys.meta_path.insert(0, WithoutPolars())
from sidrec.data import Recipe, load_recipe
from sidrec.data.sid_repro import import_splits, statistics
import sidrec.data
assert "sidrec.data.artifacts" not in sys.modules
assert "polars" not in sys.modules
assert callable(import_splits) and callable(statistics) and callable(load_recipe)
try:
    sidrec.data.run_pipeline
except ModuleNotFoundError as error:
    assert error.name == "polars"
else:
    raise AssertionError("Parquet API must load its dependency when requested")
"""
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(root / "src"), environment.get("PYTHONPATH")])
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
