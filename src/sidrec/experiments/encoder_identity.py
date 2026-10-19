"""Verify local encoder bytes against a checked-in public revision inventory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sidrec.paths import ROOT

MANIFEST = ROOT / "configs/semantics/sentence_t5_base_files.json"


def verify_encoder(directory: Path, repository: str, revision: str) -> dict:
    """Check weights, tokenizer and module configs offline; ignore Hub/Git bookkeeping."""
    expected = json.loads(MANIFEST.read_text())
    if (repository, revision) != (expected["repository"], expected["revision"]):
        raise ValueError("No trusted file inventory for this encoder revision")
    directory = Path(directory)
    files = {
        p.relative_to(directory).as_posix(): p
        for p in directory.rglob("*")
        if p.is_file() and not {".git", ".cache"}.intersection(p.relative_to(directory).parts)
    }
    missing = set(expected["required"]) - files.keys()
    if missing or any(
        not set(group).intersection(files) for group in expected["weight_alternatives"]
    ):
        raise ValueError(
            f"Incomplete encoder snapshot; missing files: {sorted(missing)} or weights"
        )
    hashes = {}
    for name, path in sorted(files.items()):
        spec = expected["files"].get(name)
        if spec is None:
            raise ValueError(f"Unrecognized encoder file: {name}")
        size = path.stat().st_size
        if size != spec["bytes"]:
            raise ValueError(f"Encoder file differs from pinned revision: {name}")
        sha256 = hashlib.sha256()
        git_hash = hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha256.update(chunk)
                git_hash.update(chunk)
        digest = sha256.hexdigest()
        actual = digest if "sha256" in spec else git_hash.hexdigest()
        if actual != spec.get("sha256", spec.get("git_blob_sha1")):
            raise ValueError(f"Encoder file differs from pinned revision: {name}")
        hashes[name] = digest
    return {
        "method": "public_revision_file_hashes_v1",
        "repository": repository,
        "revision": revision,
        "inventory_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "files_sha256": hashes,
    }
