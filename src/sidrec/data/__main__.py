"""Prepare dataset-specific Parquet artifacts and full native metadata."""

import argparse
import json
import logging
from pathlib import Path

import polars as pl

from .artifacts import run_pipeline, validate_artifact
from .config import load_recipe
from .metadata import attach_metadata
from .sources import acquire


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ["prepare", "download"]:
        sub = commands.add_parser(command)
        sub.add_argument("--dataset", required=True, help="Dataset name or recipe TOML")
        sub.add_argument("--configs", help="Override the bundled dataset recipe directory")
        sub.add_argument("--raw-dir", required=True, type=Path)
        sub.add_argument(
            "--source-uri", help="Optional provenance label; never used to fetch files"
        )
        if command == "prepare":
            sub.add_argument("--output", required=True, type=Path)
            sub.add_argument(
                "--download", action="store_true", help="Download missing official public sources"
            )
    sub = commands.add_parser("validate")
    sub.add_argument("artifact", type=Path)
    sub = commands.add_parser(
        "metadata", help="Attach full native metadata without rewriting interactions"
    )
    sub.add_argument("--dataset", required=True)
    sub.add_argument("--configs", help="Override the bundled dataset recipe directory")
    sub.add_argument("--artifact", required=True, type=Path)
    sub.add_argument("--raw-dir", required=True, type=Path)
    sub.add_argument("--output", required=True, type=Path)
    sub.add_argument("--download", action="store_true")
    sub.add_argument("--source-uri")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        if args.command in {"prepare", "download"}:
            recipe = load_recipe(args.dataset, args.configs)
            if args.command == "download":
                result = acquire(recipe, args.raw_dir, download=True, source_uri=args.source_uri)
            else:
                result = run_pipeline(
                    recipe,
                    raw_dir=args.raw_dir,
                    output=args.output,
                    download=args.download,
                    source_uri=args.source_uri,
                )
        elif args.command == "metadata":
            result = attach_metadata(
                load_recipe(args.dataset, args.configs),
                artifact=args.artifact,
                raw_dir=args.raw_dir,
                output=args.output,
                download=args.download,
                source_uri=args.source_uri,
            )
        elif args.command == "validate":
            result = validate_artifact(args.artifact)
    except (ValueError, OSError, KeyError, TypeError, pl.exceptions.PolarsError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
