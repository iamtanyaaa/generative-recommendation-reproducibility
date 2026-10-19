"""Explicit public downloads, local delivery, and source identity."""

import gzip
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


def checksum(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def manifest_path(root):
    """New artifacts use manifest.json; notebooks may use a dataset suffix."""
    root = Path(root)
    canonical = root / "manifest.json"
    if canonical.is_file():
        return canonical
    candidates = [
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() == ".json" and "manifest" in p.name.lower()
    ]
    if len(candidates) != 1:
        raise ValueError(f"{root}: expected one manifest JSON, found {len(candidates)}")
    return candidates[0]


def acquire(recipe, raw_dir, *, download=False, source_uri=None, roles=None):
    root = Path(raw_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "sources.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    result = {}
    for source in recipe.sources:
        if roles is not None and source.role not in roles:
            continue
        path = (root / source.path).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Source escapes raw directory")
        expected = source.sha256 or lock.get(source.path, {}).get("sha256")
        if not path.exists():
            if not download or not source.url:
                raise FileNotFoundError(
                    f"{path}; deliver this file or use download for official public sources"
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".download-")
            try:
                with (
                    os.fdopen(fd, "wb") as out,
                    urlopen(
                        Request(source.url, headers={"User-Agent": "sidrec-reproducibility/1"}),
                        timeout=120,
                    ) as response,
                ):
                    if source.url.endswith(".gz") and not source.path.endswith(".gz"):
                        with gzip.GzipFile(fileobj=response) as decoded:
                            shutil.copyfileobj(decoded, out, length=1024 * 1024)
                    else:
                        shutil.copyfileobj(response, out, length=1024 * 1024)
                if expected and checksum(temporary) != expected:
                    raise ValueError(f"Source checksum mismatch: {source.path}")
                if path.exists():
                    raise FileExistsError(path)
                Path(temporary).rename(path)
            finally:
                Path(temporary).unlink(missing_ok=True)
        digest = checksum(path)
        if expected and digest != expected:
            raise ValueError(f"Source checksum mismatch: {source.path}")
        entry = {
            "path": source.path,
            "role": source.role,
            "sha256": digest,
            "bytes": path.stat().st_size,
            "official_url": source.url or None,
            "delivery_uri": source_uri.rstrip("/") + "/" + source.path if source_uri else None,
        }
        result[source.path] = entry
    # Local deliveries need not be writable. Public download caches receive a lock.
    if download:
        write_json(lock_path, lock | result)
    return result
