"""Download or verify the four pinned native Scientific input archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs/datasets/llada_rec_scientific.json"


def verify(path: Path, record: dict) -> None:
    """Check compressed bytes, before the native preparation stage decompresses them."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != record["size_bytes"] or digest != record["sha256"]:
        raise ValueError(f"Official archive checksum differs: {path.name}")


def prepare_inputs(raw_dir: Path, *, download: bool = False) -> None:
    """Keep valid existing inputs; publish new files only after verification."""
    if raw_dir.resolve().is_relative_to(ROOT):
        raise ValueError("Raw data must stay outside the checkout")
    manifest = json.loads(MANIFEST.read_text())
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, record in manifest["files"].items():
        destination = raw_dir / name
        if destination.exists() or not download:
            verify(destination, record)
            continue
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{name}.", dir=raw_dir)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as output:
                with urllib.request.urlopen(record["source_url"], timeout=60) as source:
                    shutil.copyfileobj(source, output)
            verify(temporary, record)
            try:
                os.link(temporary, destination)
            except FileExistsError:
                verify(destination, record)
        finally:
            temporary.unlink(missing_ok=True)
    manifest_path = raw_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Existing manifest differs from the Scientific input manifest")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing archives")
    args = parser.parse_args()
    prepare_inputs(args.raw_dir, download=args.download)
    print(f"Verified Scientific archives and manifest: {args.raw_dir}")


if __name__ == "__main__":
    main()
