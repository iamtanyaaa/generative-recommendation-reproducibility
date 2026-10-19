"""Download or verify the pinned Beauty reviews and released EPIC semantic IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sources() -> dict[str, dict]:
    """Use native input hashes; the temporal manifest supplies only the review URL."""
    datasets = ROOT / "configs/datasets"
    reviews = json.loads((datasets / "amazon2014_beauty.json").read_text())["files"]["reviews"]
    public_sources = tomllib.loads((datasets / "amazon-2014-beauty.toml").read_text())["sources"]
    review_url = next(
        source["url"]
        for source in public_sources
        if source["path"] == reviews["filename"] and source["sha256"] == reviews["sha256"]
    )
    sids = json.loads((datasets / "beauty_author_releases.json").read_text())["epic"]["files"]
    return {
        "raw/" + reviews["filename"]: {**reviews, "source_url": review_url},
        "beauty.sem_ids": sids["beauty.sem_ids"],
    }


def verify(path: Path, record: dict) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != record["size_bytes"] or digest != record["sha256"]:
        raise ValueError(f"Input differs from the pinned release: {path}")


def prepare_inputs(data_dir: Path, *, download: bool = False) -> None:
    """Publish verified downloads atomically; never replace an existing input."""
    if data_dir.resolve().is_relative_to(ROOT):
        raise ValueError("Inputs must stay outside the checkout")
    for name, record in sources().items():
        destination = data_dir / name
        if destination.exists() or not download:
            verify(destination, record)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".download-", dir=destination.parent)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing inputs")
    args = parser.parse_args()
    prepare_inputs(args.data_dir, download=args.download)
    print(f"Verified Beauty reviews and released EPIC SIDs: {args.data_dir}")


if __name__ == "__main__":
    main()
