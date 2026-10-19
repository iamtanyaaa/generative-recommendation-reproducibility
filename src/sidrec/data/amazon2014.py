"""Inspect local Amazon-2014 archives without filtering, splitting or encoding them."""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from sidrec.paths import ROOT

TEXT_FIELDS = ("title", "price", "brand", "feature", "categories", "description")


def read_records(path: Path) -> Iterator[dict]:
    """Read JSON or legacy Python-literal dictionaries, preserving source order/text."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    record = ast.literal_eval(line)
                if not isinstance(record, dict):
                    raise ValueError("Expected a record dictionary")
            except (ValueError, SyntaxError) as error:
                raise ValueError(f"{path.name}:{number}: invalid record") from error
            yield record


def inspect(reviews: Path, metadata: Path) -> dict:
    """Report raw counts, duplicates, timestamp ties and catalog metadata coverage."""
    users: Counter[str] = Counter()
    items: Counter[str] = Counter()
    pairs: set[tuple[str, str]] = set()
    timestamps: dict[str, set[int]] = defaultdict(set)
    duplicate_events = timestamp_ties = 0
    minimum_time = maximum_time = None
    for row in read_records(reviews):
        user, item, timestamp = row["reviewerID"], row["asin"], row["unixReviewTime"]
        if not all(isinstance(value, str) and value for value in (user, item)):
            raise ValueError("Reviews require nonempty string user/item IDs")
        if type(timestamp) is not int:
            raise ValueError("unixReviewTime must be an integer timestamp")
        users[user] += 1
        items[item] += 1
        duplicate_events += (user, item) in pairs
        pairs.add((user, item))
        timestamp_ties += timestamp in timestamps[user]
        timestamps[user].add(timestamp)
        minimum_time = timestamp if minimum_time is None else min(minimum_time, timestamp)
        maximum_time = timestamp if maximum_time is None else max(maximum_time, timestamp)
    if not users:
        raise ValueError("Reviews archive is empty")

    metadata_ids: set[str] = set()
    matched: set[str] = set()
    field_items: dict[str, set[str]] = {field: set() for field in TEXT_FIELDS}
    metadata_rows = duplicate_metadata = 0
    for row in read_records(metadata):
        item = row["asin"]
        if not isinstance(item, str) or not item:
            raise ValueError("Metadata requires nonempty string item IDs")
        metadata_rows += 1
        duplicate_metadata += item in metadata_ids
        metadata_ids.add(item)
        if item in items:
            matched.add(item)
            for field, covered in field_items.items():
                # Count unique items with a present field, not nonempty field values.
                if field in row:
                    covered.add(item)
    return {
        "users": len(users),
        "items": len(items),
        "interactions": sum(users.values()),
        "min_user_interactions": min(users.values()),
        "min_item_interactions": min(items.values()),
        "duplicate_user_item_events": duplicate_events,
        "additional_timestamp_ties_within_users": timestamp_ties,
        "timestamp_min": minimum_time,
        "timestamp_max": maximum_time,
        "metadata_records": metadata_rows,
        "metadata_unique_items": len(metadata_ids),
        "duplicate_metadata_rows": duplicate_metadata,
        "missing_item_metadata": len(items.keys() - matched),
        "metadata_field_presence": {field: len(covered) for field, covered in field_items.items()},
    }


def verify(directory: Path, manifest: dict) -> dict:
    """Verify the pinned archive bytes, then compare raw counts with the manifest."""
    if manifest["format"] != "sidrec_amazon2014_sources_v1":
        raise ValueError("Unsupported source manifest")
    inputs = {}
    for name in ("reviews", "metadata"):
        expected = manifest["files"][name]
        path = directory / expected["filename"]
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Source filenames must stay inside the input directory")
        size = path.stat().st_size
        if size != expected["size_bytes"]:
            raise ValueError(f"{name}: size differs from the pinned input")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected["sha256"]:
            raise ValueError(f"{name}: SHA256 differs from the pinned input")
        inputs[name] = {"filename": expected["filename"], "size_bytes": size, "sha256": digest}
    stats = inspect(
        directory / inputs["reviews"]["filename"], directory / inputs["metadata"]["filename"]
    )
    differences = {
        key: {"expected": expected, "actual": stats.get(key)}
        for key, expected in manifest["expected_stats"].items()
        if stats.get(key) != expected
    }
    if differences:
        raise ValueError(f"Dataset counts differ: {differences}")
    return {
        "dataset": manifest["dataset"],
        "source": manifest["source"],
        "inputs": inputs,
        "stats": stats,
        "status": "verified_raw_inputs",
    }


def main() -> None:
    """Write an external audit report; never download files or modify the inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkout = ROOT
    if args.output.resolve().is_relative_to(checkout):
        parser.error("Write the audit report outside the code checkout")
    if args.output.exists():
        parser.error("Use a new output file")
    result = verify(args.input_dir, json.loads(args.manifest.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
