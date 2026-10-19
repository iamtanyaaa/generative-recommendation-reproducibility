"""Verify or explicitly download the pinned native RPG Beauty input archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs/datasets/amazon2014_beauty.json"
URL_MANIFEST = ROOT / "configs/datasets/amazon-2014-beauty.toml"


def sources() -> dict[str, dict]:
    """Join public URLs by filename AND digest; retain the native input specification."""
    records = json.loads(MANIFEST.read_text())["files"]
    urls = tomllib.loads(URL_MANIFEST.read_text())["sources"]
    result = {}
    for role, record in records.items():
        matches = [
            entry["url"]
            for entry in urls
            if entry["path"] == record["filename"] and entry["sha256"] == record["sha256"]
        ]
        if len(matches) != 1:
            raise ValueError(f"No unique checksum-matched public URL for {role}")
        result[role] = {**record, "url": matches[0]}
    return result


def verify(path: Path, record: dict) -> None:
    """Check compressed archive bytes without unpacking or changing their format."""
    if path.stat().st_size != record["size_bytes"]:
        raise ValueError(f"Input size mismatch: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"Input SHA256 mismatch: {path}")


def deliver(directory: Path, record: dict, *, download: bool = False) -> Path:
    """Publish verified bytes without replacing any existing destination."""
    directory = directory.resolve()
    if directory.is_relative_to(ROOT):
        raise ValueError("Input archives must stay outside the repository")
    name = record["filename"]
    if Path(name).name != name:
        raise ValueError("Input filename must be a basename")
    destination = directory / name
    if destination.exists() or destination.is_symlink():
        verify(destination, record)
        return destination
    if not download:
        raise FileNotFoundError(f"Missing input: {destination}; use --download to fetch it")
    directory.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f".{name}.", delete=False) as out:
            temporary = Path(out.name)
            with urllib.request.urlopen(record["url"], timeout=60) as response:
                count = 0
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > record["size_bytes"]:
                        raise ValueError(f"Download exceeds pinned size: {name}")
                    out.write(chunk)
        verify(temporary, record)
        # Hard-link publication is atomic and fails if another process created the target.
        try:
            os.link(temporary, destination)
        except FileExistsError:
            verify(destination, record)
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_inputs(raw_dir: Path) -> dict[str, dict]:
    """Verify both pinned compressed inputs locally; never access the network."""
    return {
        role: {**record, "path": str(deliver(raw_dir, record))}
        for role, record in sources().items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download missing pinned archives")
    args = parser.parse_args()
    paths = {
        role: str(deliver(args.raw_dir, record, download=args.download))
        for role, record in sources().items()
    }
    print(json.dumps({"verified": paths}, indent=2))


if __name__ == "__main__":
    main()
