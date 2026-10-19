"""Run a full-batch four-GPU smoke and independently reload its selected checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "sids",
        "sid-metadata",
        "train-data",
        "train-shards",
        "validation-data",
        "test-data",
        "output-dir",
    ):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    folder = args.output_dir.resolve()
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Preflight output must be empty")
    folder.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(args.sid_metadata.read_text())
    actual_sha = hashlib.sha256(args.sids.read_bytes()).hexdigest()
    artifact = metadata.get("outputs", {}).get("sids.npz")
    if artifact is None:
        artifact = metadata.get("artifacts", {}).get("sids.npz")
    expected_sha = artifact.get("sha256") if isinstance(artifact, dict) else artifact
    if expected_sha is None or expected_sha != actual_sha:
        raise ValueError("SID artifact SHA256 does not match GRID metadata")
    config = yaml.safe_load(args.config.read_text())
    config["run_name"] += "_preflight"
    config["training"].update(max_steps=2, validation_interval=1, log_interval=1, patience=2)
    config_path = folder / "preflight_config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    train_output = folder / "train"
    env = {**os.environ, "DS_ACCELERATOR": "cuda"}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            "-m",
            "reproduced.maskgr.run",
            "train",
            "--config",
            str(config_path),
            "--sids",
            str(args.sids),
            "--train-data",
            str(args.train_data),
            "--train-shards",
            str(args.train_shards),
            "--validation-data",
            str(args.validation_data),
            "--test-data",
            str(args.test_data),
            "--output-dir",
            str(train_output),
            "--device",
            "cuda",
        ],
        check=True,
        env=env,
    )
    checkpoint = train_output / "model.pt"
    selected = json.loads((train_output / "selected_metrics.json").read_text())
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if selected["checkpoint"]["sha256"] != checkpoint_sha:
        raise ValueError("Selected checkpoint SHA256 mismatch")
    reload_output = folder / "reload"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "reproduced.maskgr.run",
            "evaluate",
            "--config",
            str(config_path),
            "--sids",
            str(args.sids),
            "--test-data",
            str(args.test_data),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(reload_output),
            "--device",
            "cuda",
        ],
        check=True,
        env=env,
    )
    reloaded = json.loads((reload_output / "metrics.json").read_text())
    differences = {
        key: abs(value - reloaded[key]) for key, value in selected["metrics"]["test"].items()
    }
    if any(value > 1e-6 for value in differences.values()):
        raise ValueError(
            f"Distributed and independent checkpoint evaluation disagree: {differences}"
        )
    records = [json.loads(row) for row in (train_output / "metrics.jsonl").read_text().splitlines()]
    memory = {
        key: max(row.get(key, 0) for row in records)
        for key in ("train/peak_allocated_gib", "train/peak_reserved_gib")
    }
    report = {
        "status": "passed",
        "world_size": 4,
        "per_device_batch_size": 2048,
        "sid_sha256": actual_sha,
        "checkpoint_sha256": checkpoint_sha,
        "reload_metric_differences": differences,
        "memory": memory,
    }
    (folder / "preflight.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
