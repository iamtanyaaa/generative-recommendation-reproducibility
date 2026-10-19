"""Check native eSASRec CLI artifacts and input guards without remote reporting."""

import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from reproduced.esasrec.run import main

ROOT = Path(__file__).resolve().parents[2]


class ESASRecLocalPipelineTests(unittest.TestCase):
    def test_prepare_train_reload_and_reject_changed_inputs(self):
        previous_threads = torch.get_num_threads()
        previous_determinism = torch.are_deterministic_algorithms_enabled()
        self.addCleanup(torch.set_num_threads, previous_threads)
        self.addCleanup(torch.use_deterministic_algorithms, previous_determinism)
        config = yaml.safe_load(
            (ROOT / "configs/experiments/reproduction/esasrec_author_beauty_d64.yaml").read_text()
        )
        config["runtime"]["cpu_threads"] = 1
        config["model"].update(dim=8, max_history=5, dropout=0.0)
        config["training"].update(epochs=2, patience=2, batch_size=4, negatives=4)
        config["evaluation"].update(batch_size=4, max_history=5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "Beauty.txt"
            source.write_text(
                "\n".join(
                    f"u{user} " + " ".join(str((user + step) % 20 + 1) for step in range(7))
                    for user in range(20)
                )
                + "\n"
            )
            config["data"]["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            profile = root / "fixture.yaml"
            profile.write_text(yaml.safe_dump(config))

            def run(command, output, *arguments):
                with patch(
                    "sys.argv",
                    [
                        "esasrec",
                        command,
                        "--device",
                        "cpu",
                        "--output-dir",
                        str(output),
                        *arguments,
                    ],
                ):
                    main()

            prepared, trained, evaluated = (root / name for name in ("prepared", "train", "eval"))
            with patch("sidrec.experiments.local.start_task") as remote:
                run("prepare", prepared, "--config", str(profile), "--source", str(source))
                data = prepared / "dataset.json.gz"
                run("train", trained, "--config", str(profile), "--data", str(data))
                checkpoint = trained / "best.pt"
                run("evaluate", evaluated, "--checkpoint", str(checkpoint), "--data", str(data))
                remote.assert_not_called()
            before = json.loads((trained / "metrics.json").read_text())
            after = json.loads((evaluated / "metrics.json").read_text())
            self.assertEqual(before, after)
            selected = json.loads((trained / "selected_metrics.json").read_text())
            self.assertEqual(
                selected["checkpoint"]["sha256"],
                hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
            self.assertTrue((trained / "metrics.jsonl").is_file())
            self.assertFalse((trained / "clearml.json").exists())
            source.write_text(source.read_text() + "u99 1 2 3 4\n")
            with self.assertRaisesRegex(ValueError, "pinned author Beauty"):
                run(
                    "prepare",
                    root / "bad-source",
                    "--config",
                    str(profile),
                    "--source",
                    str(source),
                )
            changed = root / "changed.json"
            with gzip.open(data, "rt") as stream:
                prepared_data = json.load(stream)
            changed.write_text(json.dumps(prepared_data))
            with self.assertRaisesRegex(ValueError, "Checkpoint data or catalog differs"):
                run(
                    "evaluate",
                    root / "bad-data",
                    "--checkpoint",
                    str(checkpoint),
                    "--data",
                    str(changed),
                )


if __name__ == "__main__":
    unittest.main()
