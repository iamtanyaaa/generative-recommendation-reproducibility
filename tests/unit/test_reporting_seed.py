"""Reporting must not reseed experiments or rewind partially consumed RNG streams."""

import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sidrec.experiments.local import finish_task, save_selected_metrics, start_task


class ReportingSeedTests(unittest.TestCase):
    def test_selected_checkpoint_upload_is_explicit_and_waits(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = output / "best.pt"
            checkpoint.write_bytes(b"selected weights")
            save_selected_metrics(output, checkpoint, {}, {}, {"epoch": 1})
            for enabled in (False, True):
                task = Mock()
                finish_task(task, output, upload_checkpoint=enabled)
                weights = [
                    call
                    for call in task.upload_artifact.call_args_list
                    if call.kwargs["name"] == "selected_checkpoint"
                ]
                self.assertEqual(len(weights), int(enabled))
                if enabled:
                    self.assertEqual(weights[0].kwargs["artifact_object"], checkpoint)
                    self.assertTrue(weights[0].kwargs["wait_on_upload"])
                task.close.assert_called_once_with()

    def test_clearml_initialization_preserves_experiment_rng_progress(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        random.seed(2024)
        np.random.seed(2024)
        torch.manual_seed(2024)
        random.random()
        np.random.rand(7)
        torch.rand(7)
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        seed = [1337]
        task = Mock(id="test-task")
        task.get_output_log_web_page.return_value = "https://example.invalid/task"

        def init(**kwargs):
            if seed[0] is not None:
                random.seed(seed[0])
                np.random.seed(seed[0])
                torch.manual_seed(seed[0])
            return task

        sdk_task = SimpleNamespace(
            init=Mock(side_effect=init),
            set_random_seed=Mock(side_effect=lambda value: seed.__setitem__(0, value)),
        )
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(sys.modules, clearml=SimpleNamespace(Task=sdk_task)):
                actual = start_task({"rand_seed": 2024}, Path(directory), "seed-test", "test")
        self.assertIs(actual, task)
        sdk_task.set_random_seed.assert_called_once_with(None)
        self.assertFalse(sdk_task.init.call_args.kwargs["auto_connect_streams"])
        self.assertFalse(sdk_task.init.call_args.kwargs["auto_connect_frameworks"])
        task.connect.assert_any_call({"rand_seed": 2024}, name="experiment")
        self.assertEqual(random.getstate(), before[0])
        after_numpy = np.random.get_state()
        self.assertEqual(after_numpy[0], before[1][0])
        np.testing.assert_array_equal(after_numpy[1], before[1][1])
        self.assertEqual(after_numpy[2:], before[1][2:])
        torch.testing.assert_close(torch.get_rng_state(), before[2], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
