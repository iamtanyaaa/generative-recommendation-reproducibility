"""Native commands require explicit consent to remote experiment reporting."""

import argparse
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sidrec.experiments.cli import add_reporting_arguments


class ReportingCliTests(unittest.TestCase):
    def test_native_parsers_keep_reporting_local_with_real_inputs(self):
        from reproduced.llada_rec.run import parse_args as llada_args
        from reproduced.maskgr.run import parse_args as maskgr_args

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            source.touch()
            common = ["evaluate", "--config", str(source), "--checkpoint", str(source)]
            common += ["--sids", str(source), "--output-dir", str(root / "output")]
            for parse, extra in (
                (maskgr_args, ["--test-data", str(source)]),
                (llada_args, ["--cache-dir", str(root / "cache")]),
            ):
                for flags, local in (([], True), (["--no-clearml"], True), (["--clearml"], False)):
                    with self.subTest(parser=parse.__module__, flags=flags):
                        with patch.object(sys, "argv", ["run", *common, *extra, *flags]):
                            self.assertEqual(parse().no_clearml, local)

    def test_local_default_and_explicit_reporting(self):
        parser = argparse.ArgumentParser()
        add_reporting_arguments(parser)
        for flags, local in (([], True), (["--no-clearml"], True), (["--clearml"], False)):
            with self.subTest(flags=flags):
                self.assertEqual(parser.parse_args(flags).no_clearml, local)

    def test_conflicting_flags_fail_in_both_orders(self):
        parser = argparse.ArgumentParser()
        add_reporting_arguments(parser)
        for flags in (("--clearml", "--no-clearml"), ("--no-clearml", "--clearml")):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parser.parse_args(flags)
                self.assertEqual(error.exception.code, 2)
