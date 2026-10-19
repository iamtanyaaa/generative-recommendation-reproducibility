"""One entrypoint, explicit dataset recipes, independent artifact directories."""

import argparse
import logging
from pathlib import Path

from .artifacts import run_pipeline
from .config import DATASETS, load_recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--configs", help="Override the bundled dataset recipe directory")
    parser.add_argument("--source-uri")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.output.exists():
        raise FileExistsError(args.output)
    for name in args.datasets:
        run_pipeline(
            load_recipe(name, args.configs),
            raw_dir=args.raw_dir / name,
            output=args.output / name,
            download=args.download,
            source_uri=args.source_uri.rstrip("/") + "/" + name if args.source_uri else None,
        )


if __name__ == "__main__":
    main()
