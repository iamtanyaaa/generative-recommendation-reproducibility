"""Verified, phase-specific preparation reuse inside one sequential search run."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import torch

from sidrec.data.sources import checksum


def source_identity(root: Path) -> str:
    """Include working-tree code and profiles, not merely the last Git commit."""
    digest = hashlib.sha256()
    for name in ("pyproject.toml", "poetry.lock"):
        digest.update(name.encode() + b"\0" + checksum(root / name).encode())
    for directory in ("benchmark", "reproduced", "src/sidrec", "configs"):
        folder = root / directory
        if directory == "src/sidrec" and not folder.is_dir():
            folder = root / "sidrec"
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".yaml", ".json", ".toml"}:
                digest.update(
                    (directory + "/" + path.relative_to(folder).as_posix()).encode() + b"\0"
                )
                digest.update(checksum(path).encode())
    return digest.hexdigest()


class PreparationCache:
    """Match inputs, recipe, phase and seed; cross-revision reuse must be explicit."""

    def __init__(self, root: Path, identity: dict, previous: Path | None = None):
        self.root, self.identity, self.previous = root, identity, previous

    def entry(self, stage: str, recipe: dict) -> Path:
        key = {"identity": self.identity, "stage": stage, "recipe": recipe}
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        return self.root / f"{stage}-{digest}"

    def load(self, stage: str, recipe: dict, output: Path):
        entry = self.entry(stage, recipe)
        manifest = entry / "complete.json"
        if not manifest.exists() and self.previous:
            prior = json.loads((self.previous / "search.json").read_text())
            if (
                prior["model"] != self.identity["model"]
                or prior["dataset"] != self.identity["dataset"]
                or prior["manifest_sha256"] != self.identity["manifest"]
            ):
                raise ValueError("Preparation reuse belongs to different data/model")
            # An explicit recovery request accepts the previous source revision.
            # Every other key (recipe, seed, data bytes, phase, runtime) must match.
            prior_cache = PreparationCache(
                self.previous / "cache", {**self.identity, "source": prior["source_sha256"]}
            )
            entry = prior_cache.entry(stage, recipe)
            manifest = entry / "complete.json"
        if not manifest.exists():
            return None
        record = json.loads(manifest.read_text())
        for name, expected in record["files"].items():
            path = entry / name
            if checksum(path) != expected:
                raise ValueError(f"Preparation cache checksum mismatch: {path}")
        for name in record["files"]:
            if name != "assets.pt":
                target = output / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(entry / name, target)
        print(
            json.dumps(
                {
                    "preparation_cache": stage,
                    "key": entry.name,
                    "reused": True,
                    "source": str(entry.parent),
                }
            ),
            flush=True,
        )
        current = self.entry(stage, recipe)
        if entry != current and not current.exists():
            current.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(entry, current)
        return torch.load(entry / "assets.pt", map_location="cpu", weights_only=True)

    def save(self, stage: str, recipe: dict, assets: dict, output: Path, paths: list[str]):
        entry = self.entry(stage, recipe)
        if entry.exists() and not (entry / "complete.json").exists():
            shutil.rmtree(entry)
        entry.mkdir(parents=True, exist_ok=False)
        torch.save(assets, entry / "assets.pt")
        for name in paths:
            source = output / name
            if source.is_file():
                target = entry / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        files = {
            str(path.relative_to(entry)): checksum(path)
            for path in entry.rglob("*")
            if path.is_file()
        }
        (entry / "complete.json").write_text(json.dumps({"files": files}, indent=2) + "\n")


def stage_reports(stage: str) -> list[str]:
    return [f"{stage}/{name}" for name in ("config.json", "metrics.json", "metrics.jsonl")]
