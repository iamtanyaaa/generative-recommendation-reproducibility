"""Four real Gloo ranks match averaged native gradients and an optimizer update."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from reproduced.maskgr.data import collate
from reproduced.maskgr.distributed import TrainingObjective, TrainingStream
from reproduced.maskgr.model import create_model

ROOT = Path(__file__).resolve().parents[2]


def fixture():
    import yaml

    config = yaml.safe_load((ROOT / "tests/fixtures/configs/maskgr_amazon_p5.yaml").read_text())
    config["model"].update(
        num_positions=2,
        vocab_size=4,
        embedding_dim=8,
        n_heads=2,
        feedforward_dim=16,
        n_layers=1,
        dropout=0.0,
    )
    config.setdefault("runtime", {})["activation_checkpointing"] = True
    config["decoding"].update(num_steps=2, num_candidates=2)
    torch.manual_seed(7)
    return create_model(config, torch.tensor([[0, 0], [1, 1], [2, 2], [3, 3]]))


def batch(rank):
    return collate(
        [torch.tensor([rank % 4, 1, 2, 0]), torch.tensor([1, 1, (rank + 1) % 4, 2, 3, 0])],
        num_positions=2,
        vocab_size=4,
    )


def worker(output):
    import argparse

    import numpy as np
    import yaml
    from torch.nn.parallel import DistributedDataParallel

    from reproduced.maskgr.trainer import run

    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo")
    rank = torch.distributed.get_rank()
    model = fixture()
    if rank == 0:
        model.diffusion_config["max_mask_fraction"] = 0.0
    objective = DistributedDataParallel(TrainingObjective(model))
    torch.manual_seed(123 + rank)
    loss, active = objective(*batch(rank))
    assert active == (rank != 0)
    loss.backward()
    gradients = {name: value.grad.clone() for name, value in model.named_parameters()}
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001).step()
    torch.save(
        {"gradients": gradients, "model": model.state_dict()}, Path(output) / f"rank{rank}.pt"
    )
    folder = Path(output)
    config = yaml.safe_load((ROOT / "tests/fixtures/configs/maskgr_amazon_p5.yaml").read_text())
    config["model"].update(
        num_positions=2,
        vocab_size=4,
        embedding_dim=8,
        n_heads=2,
        feedforward_dim=16,
        n_layers=1,
        dropout=0.0,
    )
    config.setdefault("runtime", {})["activation_checkpointing"] = True
    config["decoding"].update(num_steps=2, num_candidates=2)
    config["training"].update(
        world_size=4,
        per_device_batch_size=2,
        batch_size=8,
        data_order="author_stream",
        num_workers=0,
        max_steps=2,
        validation_interval=1,
        log_interval=1,
    )
    config["evaluation"].update(batch_size=2, topk=[1, 2], selection_metric="recall@2")
    config["max_tokens"] = 8
    config["clearml_project"] = None
    if rank == 0:
        np.savez(
            folder / "sids.npz",
            item_ids=np.array(["0", "1", "2", "3"]),
            sids=np.array([[0, 0], [1, 1], [2, 2], [3, 3]]),
        )
        rows = [
            {"history_item_ids": [str(i % 4)], "target_item_id": str((i + 1) % 4)} for i in range(5)
        ]
        (folder / "data.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    torch.distributed.barrier()
    args = argparse.Namespace(
        stage="train",
        device="cpu",
        sids=folder / "sids.npz",
        train_data=folder / "data.jsonl",
        validation_data=folder / "data.jsonl",
        test_data=folder / "data.jsonl",
        checkpoint=None,
        output_dir=folder / "train",
        train_shards=None,
    )
    run(args, config)


class MaskGRDistributedTests(unittest.TestCase):
    def test_four_rank_update_matches_native_rank_mean_with_an_empty_rank(self):
        reference = fixture()
        for rank in range(4):
            local = copy.deepcopy(reference)
            if rank == 0:
                local.diffusion_config["max_mask_fraction"] = 0.0
            torch.manual_seed(123 + rank)
            loss, _ = TrainingObjective(local)(*batch(rank))
            (loss / 4).backward()
            for expected, parameter in zip(reference.parameters(), local.parameters()):
                if expected.grad is None:
                    expected.grad = parameter.grad.clone()
                else:
                    expected.grad += parameter.grad
        gradients = {name: value.grad.clone() for name, value in reference.named_parameters()}
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        torch.optim.AdamW(reference.parameters(), lr=0.001, weight_decay=0.001).step()
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--rdzv-backend=c10d",
                    "--rdzv-endpoint=127.0.0.1:0",
                    "--local-addr=127.0.0.1",
                    "--rdzv-id=maskgr-cpu-verification",
                    "--nproc_per_node=4",
                    str(Path(__file__).resolve()),
                    "--worker",
                    directory,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=240,
                env={
                    **os.environ,
                    "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "DS_ACCELERATOR": "cpu",
                    "TOKENIZERS_PARALLELISM": "false",
                },
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for rank in range(4):
                actual = torch.load(Path(directory) / f"rank{rank}.pt", weights_only=True)
                for name, expected in gradients.items():
                    torch.testing.assert_close(
                        actual["gradients"][name], expected, rtol=1e-5, atol=1e-6
                    )
                for name, expected in reference.state_dict().items():
                    torch.testing.assert_close(
                        actual["model"][name], expected, rtol=1e-5, atol=1e-6
                    )
            folder = Path(directory) / "train"
            selected = json.loads((folder / "selected_metrics.json").read_text())
            self.assertTrue((folder / "model.pt").is_file())
            self.assertEqual(
                json.loads((folder / "metrics.json").read_text()), selected["metrics"]["test"]
            )
            records = [
                json.loads(row) for row in (folder / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(sum(any(k.startswith("val/") for k in row) for row in records), 2)
            from functools import partial

            from torch.utils.data import DataLoader

            from reproduced.maskgr.data import SequenceDataset, load_catalog
            from reproduced.maskgr.evaluator import evaluate

            ids, sids = load_catalog(Path(directory) / "sids.npz", 2, 4)
            model = fixture()
            model.load_state_dict(torch.load(folder / "model.pt", weights_only=True)["model"])
            loader = DataLoader(
                SequenceDataset(Path(directory) / "data.jsonl", ids, sids, 8),
                batch_size=2,
                collate_fn=partial(
                    collate, num_positions=2, vocab_size=4, evaluate=True, max_tokens=8
                ),
            )
            expected = evaluate(model, loader, [1, 2], "single_target")
            for key, value in expected.items():
                self.assertAlmostEqual(selected["metrics"]["test"][key], value, places=6)

    def test_streams_are_independent_and_repeat_the_entire_catalog(self):
        import itertools

        class Rows:
            def __len__(self):
                return 17

            def __getitem__(self, index):
                return index

        streams = [list(itertools.islice(TrainingStream(Rows(), rank, 4), 34)) for rank in range(4)]
        for stream in streams:
            self.assertEqual(sorted(stream[:17]), list(range(17)))
            self.assertEqual(sorted(stream[17:]), list(range(17)))
        self.assertEqual(len({tuple(stream) for stream in streams}), 4)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        unittest.main()
