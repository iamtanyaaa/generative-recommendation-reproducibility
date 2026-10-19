"""Atomic training snapshots, including the shuffled loader and random generators."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch


class TrainingPaused(RuntimeError):
    """A complete optimizer snapshot is ready for a subsequent job."""


def atomic_save(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def random_state() -> dict:
    numpy = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy[0], torch.from_numpy(numpy[1].astype(np.int64)), *numpy[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_random_state(state: dict) -> None:
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], numpy[1].numpy().astype(np.uint32), *numpy[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume needs the same number of CUDA devices")
        torch.cuda.set_rng_state_all(state["cuda"])


def require_same_config(expected: dict, actual: dict) -> None:
    if json.loads(json.dumps(expected)) != json.loads(json.dumps(actual)):
        raise ValueError("Resume configuration differs from saved training configuration")


def trim_log(path: Path, update: int, pending: bool) -> None:
    """Discard lines newer than the last atomic snapshot, including a pending evaluation."""
    if not path.exists():
        return
    temporary = path.with_suffix(".jsonl.tmp")
    with path.open() as source, temporary.open("w") as target:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # A killed process can leave its final JSONL write incomplete.
                if source.read().strip():
                    raise
                break
            step = row.get("update", 0)
            if step < update or (step == update and not pending):
                target.write(line)
    temporary.replace(path)
