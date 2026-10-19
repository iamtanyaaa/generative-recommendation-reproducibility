"""Local MaskGR metadata must not require the optional reporting package."""

import importlib.metadata
import json
import sys
import unittest
from unittest.mock import patch

from reproduced.maskgr.trainer import environment_versions


class MaskGROptionalReportingTests(unittest.TestCase):
    def test_installed_reporting_version_is_recorded(self):
        installed = {"torch": "2.0", "numpy": "1.0", "accelerate": "1.0", "clearml": "2.0"}
        with patch(
            "reproduced.maskgr.trainer.importlib.metadata.version", side_effect=installed.get
        ):
            self.assertEqual(environment_versions(), {**installed, "python": sys.version})

    def test_absent_reporting_package_keeps_serializable_local_metadata(self):
        installed = {"torch": "2.0", "numpy": "1.0", "accelerate": "1.0"}

        def version(name):
            if name == "clearml":
                raise importlib.metadata.PackageNotFoundError(name)
            return installed[name]

        with patch("reproduced.maskgr.trainer.importlib.metadata.version", side_effect=version):
            metadata = json.loads(json.dumps(environment_versions()))
        self.assertEqual(metadata, {**installed, "clearml": None, "python": sys.version})

    def test_missing_required_package_is_not_silenced(self):
        for missing in ("torch", "numpy", "accelerate"):
            with self.subTest(package=missing):

                def version(name):
                    if name == missing:
                        raise importlib.metadata.PackageNotFoundError(name)
                    return "1.0"

                with patch(
                    "reproduced.maskgr.trainer.importlib.metadata.version", side_effect=version
                ):
                    with self.assertRaises(importlib.metadata.PackageNotFoundError):
                        environment_versions()


if __name__ == "__main__":
    unittest.main()
