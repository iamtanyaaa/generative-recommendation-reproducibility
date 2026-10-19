"""Run with SIDREC_TEST_WHEEL pointing to a built wheel; no network or weights needed."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WHEEL = os.environ.get("SIDREC_TEST_WHEEL")
ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(WHEEL, "Set SIDREC_TEST_WHEEL to test an ordinary wheel installation")
class InstalledPackageTests(unittest.TestCase):
    def test_runners_resources_and_source_identity_outside_checkout(self):
        script = """
import importlib
import json
from pathlib import Path
from sidrec.paths import ROOT, shared_sources
from sidrec.data import DATASETS, load_recipe
from sidrec.experiments.huggingface import model_spec
from benchmark.profiles import load_profiles
from benchmark.cache import source_identity
for dataset in DATASETS:
    load_recipe(dataset)
assert model_spec('sentence-t5-base')['revision']
assert load_profiles()['models']
for model in ('rpg', 'diffgrm', 'tiger', 'esasrec', 'epic', 'setrec', 'llada_rec', 'maskgr'):
    importlib.import_module(f'reproduced.{model}.run')
importlib.import_module('benchmark.run')
importlib.import_module('benchmark.adapters.factory')
assert shared_sources()['src/sidrec/evaluation/metrics.py'].is_file()
print(json.dumps({'root': str(ROOT), 'identity': source_identity(ROOT)}))
"""
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "installed"
            installed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--no-index",
                    "--target",
                    str(target),
                    str(Path(WHEEL).resolve()),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(installed.returncode, 0, installed.stdout + installed.stderr)
            results = []
            for pythonpath in (str(target), os.pathsep.join((str(ROOT / "src"), str(ROOT)))):
                env = {
                    **os.environ,
                    "PYTHONPATH": pythonpath,
                    "HF_HUB_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                }
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    cwd=directory,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                results.append(json.loads(result.stdout.splitlines()[-1]))
            self.assertEqual(results[0]["root"], str(target))
            self.assertEqual(results[0]["identity"], results[1]["identity"])
