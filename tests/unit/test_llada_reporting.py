"""Verify explicit ClearML export of the checkpoint used for native evaluation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from reproduced.llada_rec.run import export_checkpoint
from sidrec.experiments.local import save_selected_metrics


class LLaDACheckpointExportTests(unittest.TestCase):
    def test_upload_uses_verified_nested_checkpoint_and_waits(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = output / "checkpoints/model.pth"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"selected model")
            checkpoint.with_suffix(".json").write_text('{"identity": "fixture"}')
            save_selected_metrics(output, checkpoint, {}, {}, {"epoch": 112})
            task = Mock(id="task-id")
            task.get_output_log_web_page.return_value = "https://example.invalid/task"
            task.upload_artifact.return_value = True
            export_checkpoint(task, output, checkpoint)
            uploads = {
                call.kwargs["name"]: call.kwargs for call in task.upload_artifact.call_args_list
            }
            self.assertEqual(uploads["selected_checkpoint"]["artifact_object"], checkpoint)
            self.assertTrue(all(call["wait_on_upload"] for call in uploads.values()))
            self.assertIn("selected_checkpoint_identity", uploads)
            self.assertEqual(json.loads((output / "clearml.json").read_text())["id"], "task-id")
            task.upload_artifact.reset_mock()
            checkpoint.write_bytes(b"different model")
            with self.assertRaisesRegex(ValueError, "differs"):
                export_checkpoint(task, output, checkpoint)
            task.upload_artifact.assert_not_called()

    def test_failed_upload_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            checkpoint = output / "model.pth"
            checkpoint.write_bytes(b"weights")
            save_selected_metrics(output, checkpoint, {}, {}, {"epoch": 1})
            task = Mock()
            task.upload_artifact.return_value = False
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                export_checkpoint(task, output, checkpoint)
            self.assertFalse((output / "clearml.json").exists())
