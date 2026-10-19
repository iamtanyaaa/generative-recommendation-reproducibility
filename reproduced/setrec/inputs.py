"""Export the native Toys inputs from the immutable public author release."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

REPOSITORY = "https://github.com/Linxyhaha/SETRec.git"
REVISION = "2ed9a75ad1ad3784c61bba3c68cbedbe3cfce2d7"
FILES = (
    "training_dict.npy",
    "validation_dict.npy",
    "testing_dict.npy",
    "SASRec_item_embed.pkl",
    "toys.emb-t5-tdcb.npy",
)


def export_inputs(repository: Path, output: Path) -> dict:
    """Read committed blobs, never uncommitted working-tree files or pickle objects."""
    commit = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", f"{REVISION}^{{commit}}"], text=True
    ).strip()
    if commit != REVISION:
        raise ValueError("Expected the pinned SETRec commit")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"repository": REPOSITORY, "revision": REVISION, "files": {}}
    try:
        for name in FILES:
            source = f"{REVISION}:data/toys/{name}"
            blob = subprocess.check_output(
                ["git", "-C", str(repository), "rev-parse", source], text=True
            ).strip()
            path = output / name
            with path.open("wb") as stream:
                subprocess.run(
                    ["git", "-C", str(repository), "show", source], stdout=stream, check=True
                )
            digest = hashlib.sha256()
            git_digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                    git_digest.update(chunk)
            if git_digest.hexdigest() != blob:
                raise ValueError(f"Git blob verification failed: {name}")
            manifest["files"][name] = {
                "source": source,
                "git_blob": blob,
                "size_bytes": path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        (output / "release.json").write_text(json.dumps(manifest, indent=2) + "\n")
    except BaseException:
        # This directory was created by this call; never remove an existing user's directory.
        for path in output.iterdir():
            path.unlink()
        output.rmdir()
        raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source-checkout", type=Path, help="Reuse an existing author Git checkout"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.output_dir.resolve().is_relative_to(root):
        parser.error("Store downloaded data outside the source checkout")
    if args.output_dir.exists():
        parser.error("Use a new output directory")
    if args.source_checkout:
        export_inputs(args.source_checkout, args.output_dir)
        return
    with tempfile.TemporaryDirectory(prefix="setrec-release-") as temporary:
        repository = Path(temporary)
        subprocess.run(["git", "init", "--quiet", str(repository)], check=True)
        subprocess.run(
            ["git", "-C", str(repository), "remote", "add", "origin", REPOSITORY], check=True
        )
        subprocess.run(
            ["git", "-C", str(repository), "config", "remote.origin.promisor", "true"], check=True
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "config",
                "remote.origin.partialclonefilter",
                "blob:none",
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(repository),
                "fetch",
                "--depth=1",
                "--filter=blob:none",
                "origin",
                REVISION,
            ],
            check=True,
        )
        export_inputs(repository, args.output_dir)


if __name__ == "__main__":
    main()
