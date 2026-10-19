"""Local run outputs and optional experiment reporting."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import zipfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import yaml

from sidrec.paths import ROOT, shared_sources

if TYPE_CHECKING:
    from clearml import Task


def checksum(path: Path) -> str:
    """Hash a file or a local model directory, including relative filenames."""
    if path.is_file():
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    # Hub download timestamps/locks are not part of the model contents.
    files = sorted(
        file
        for file in path.rglob("*")
        if file.is_file() and file.relative_to(path).parts[:2] != (".cache", "huggingface")
    )
    if not files:
        raise ValueError(f"Missing or empty input: {path}")
    digest = hashlib.sha256()
    for file in files:
        digest.update(str(file.relative_to(path)).encode() + b"\0")
        digest.update(checksum(file).encode() + b"\0")
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    """Write a finite, human-readable JSON artifact."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def start_task(config: dict, output: Path, name: str, project: str | None) -> Task | None:
    """Create a distinct ClearML task; credentials stay in the runtime environment."""
    if not project:
        return None
    from clearml import Task

    # Task.init otherwise resets Python/NumPy/PyTorch RNGs to ClearML's default 1337,
    # even with auto_connect_frameworks=False. Launchers own seeds and RNG progress.
    Task.set_random_seed(None)
    task = Task.init(
        project_name=project,
        task_name=name,
        reuse_last_task_id=False,
        auto_connect_arg_parser=False,
        auto_connect_frameworks=False,
        # Keep stdout/stderr local; send only explicit metrics and artifacts to ClearML.
        auto_connect_streams=False,
        output_uri=False,
    )
    task.connect(config, name="experiment")
    for name in ("inputs", "source_hashes", "environment"):
        path = output / f"{name}.json"
        if path.exists():
            task.connect(json.loads(path.read_text()), name=name)
    write_json(output / "clearml.json", {"id": task.id, "url": task.get_output_log_web_page()})
    return task


def archive_result(output: Path) -> Path | None:
    """Package selected weights and run reports without data, caches or credentials."""
    selected = output / "selected_metrics.json"
    if not selected.is_file():
        return None
    metadata = json.loads(selected.read_text())
    checkpoint = output / metadata["checkpoint"]["filename"]
    backbone = metadata["selection"].get("kind") == "backbone"
    path = output / ("backbone_results.zip" if backbone else "results.zip")
    files = [
        "selected_metrics.json",
        "resolved_config.yaml",
        "metrics.json",
        "metrics.jsonl",
        "training.json",
        "timing.json",
        "inputs.json",
        "source_hashes.json",
        "environment.json",
        "clearml.json",
    ]
    # EPIC's pretrained weights are exported separately as the next stage's input.
    if checkpoint.is_file() and not backbone:
        if checksum(checkpoint) != metadata["checkpoint"]["sha256"]:
            raise ValueError("Selected checkpoint changed before result export")
        files.extend((checkpoint.name, checkpoint.with_suffix(".identity.json").name))
    temporary = path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in files:
            file = output / name
            if file.is_file():
                archive.write(file, arcname=name)
    temporary.replace(path)
    return path


def finish_task(
    task: Task | None, output: Path, *, failed: bool = False, upload_checkpoint: bool = False
) -> None:
    """Retain reports and optionally the selected checkpoint in ClearML."""
    if not failed:
        archive_result(output)
    if task is None:
        return
    try:
        for name in (
            "resolved_config.yaml",
            "inputs.json",
            "environment.json",
            "source_hashes.json",
            "training.json",
            "metrics.json",
            "selected_metrics.json",
            "timing.json",
        ):
            path = output / name
            if path.exists():
                task.upload_artifact(name=path.stem, artifact_object=path, wait_on_upload=True)
        selected = output / "selected_metrics.json"
        if selected.exists():
            metadata = json.loads(selected.read_text())
            if upload_checkpoint and not failed:
                checkpoint = output / metadata["checkpoint"]["filename"]
                if checksum(checkpoint) != metadata["checkpoint"]["sha256"]:
                    raise ValueError("Selected checkpoint changed before ClearML upload")
                task.upload_artifact(
                    name="selected_checkpoint", artifact_object=checkpoint, wait_on_upload=True
                )
                identity = checkpoint.with_suffix(".identity.json")
                if identity.exists():
                    task.upload_artifact(
                        name="selected_checkpoint_identity",
                        artifact_object=identity,
                        wait_on_upload=True,
                    )
            for split, metrics in metadata["metrics"].items():
                for key, value in metrics.items():
                    if isinstance(value, (float, int)):
                        task.get_logger().report_scalar(
                            f"Selected {split}", key, float(value), iteration=0
                        )
    except Exception:
        if not failed:
            raise
        logging.exception("Could not upload final reports after a failed run")
    finally:
        # ClearML rejects artifact uploads after the task enters a terminal status.
        if failed:
            try:
                task.mark_failed(status_reason="Run raised an exception; see console output")
            except Exception:
                logging.exception("Could not mark the ClearML task as failed")
        task.close()


def log_native_metrics(config: dict, metrics: dict, *, step: int) -> None:
    """Keep native training curves locally, with optional Accelerator tracking."""
    accelerator = config["accelerator"]
    if not accelerator.is_main_process:
        return
    metrics = {key: float(value) for key, value in metrics.items()}
    output = config.get("metrics_dir")
    if output:
        with (Path(output) / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": step, **metrics}, allow_nan=False) + "\n")
    accelerator.log(metrics, step=step)


def save_selected_metrics(
    output: Path,
    checkpoint: Path,
    validation: dict,
    test: dict,
    selection: dict,
) -> None:
    """Link native validation/test results to the exact checkpoint evaluated."""
    write_json(
        output / "selected_metrics.json",
        {
            "checkpoint": {"filename": checkpoint.name, "sha256": checksum(checkpoint)},
            "selection": selection,
            "metrics": {"validation": validation, "test": test},
        },
    )


def initialize(
    config: dict,
    output: Path,
    inputs: dict[str, Path],
    device: str,
    source_dir: Path,
    *,
    distributed: bool = False,
) -> dict:
    """Initialize one process, seeds and a fresh external output directory."""
    if not distributed and int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("These runners support one process/device")
    root = ROOT
    if output.resolve().is_relative_to(root) or (output.exists() and any(output.iterdir())):
        raise ValueError("Use an empty output directory outside the checkout")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    threads = config["runtime"]["cpu_threads"]
    if threads < 1:
        raise ValueError("cpu_threads must be positive")
    torch.set_num_threads(threads)
    signatures = {
        name: {"path": str(path.resolve()), "sha256": checksum(path)}
        for name, path in inputs.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    write_json(output / "inputs.json", signatures)
    source_files = {str(p.relative_to(root)): p for p in source_dir.rglob("*.py")}
    source_files.update(shared_sources())
    write_json(
        output / "source_hashes.json",
        {name: checksum(file) for name, file in sorted(source_files.items())},
    )
    write_json(
        output / "environment.json",
        {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "transformers": version("transformers"),
            "cuda": torch.version.cuda,
            "device": device,
        },
    )
    return signatures


@contextmanager
def reporting(config: dict, output: Path, enabled: bool, command: str):
    """Record scalar curves locally and, when enabled, in ClearML."""
    task = None
    failed = False
    try:
        if enabled:
            task = start_task(
                config,
                output,
                f"{config['profile']}_{command}_seed{config['seed']}",
                config["clearml"]["project"],
            )

        def report(step: int, metrics: dict[str, float]) -> None:
            record = json.dumps({"step": step, **metrics}, allow_nan=False)
            with (output / "metrics.jsonl").open("a") as stream:
                stream.write(record + "\n")
            print(record, flush=True)
            if task is not None:
                for name, value in metrics.items():
                    title, _, series = name.partition("/")
                    task.get_logger().report_scalar(title, series or title, value, iteration=step)

        yield report
    except BaseException:
        failed = True
        raise
    finally:
        finish_task(
            task,
            output,
            failed=failed,
            upload_checkpoint=config.get("clearml_upload_selected_checkpoint", False),
        )
