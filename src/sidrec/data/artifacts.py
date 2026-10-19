"""Atomic Parquet artifacts, manifests and model-independent verification."""

import importlib.metadata
import json
import logging
import platform
import shutil
import tempfile
from pathlib import Path

import polars as pl

from sidrec.paths import ROOT

from .config import recipe_from_dict
from .metadata import prepare_metadata, validate_metadata
from .preprocessing import EVENT_COLUMNS, SPLITS, YAMBDA_BOUNDS, prepare
from .readers import read_events
from .sources import acquire, checksum, manifest_path, write_json

FORMAT_VERSION = "sidrec-events-v2"


def split_stats(frame):
    return frame.select(
        pl.len().alias("events"),
        pl.col("uid").n_unique().alias("users"),
        pl.col("item_id").n_unique().alias("items"),
        pl.col("timestamp").min().alias("min_timestamp"),
        pl.col("timestamp").max().alias("max_timestamp"),
    ).row(0, named=True)


def run_pipeline(recipe, *, raw_dir, output, download=False, source_uri=None):
    root, output = Path(raw_dir).resolve(), Path(output).resolve()
    checkout = ROOT
    if output.exists():
        raise FileExistsError(f"Refuse to overwrite {output}")
    if (
        output.is_relative_to(root)
        or root.is_relative_to(output)
        or output.is_relative_to(checkout)
    ):
        raise ValueError("Output must be outside raw inputs and code checkout")
    sources = acquire(recipe, root, download=download, source_uri=source_uri)
    frames, reader_stats = {}, {}
    for source in recipe.sources:
        if source.role != "metadata":
            logging.info("Reading %s", source.path)
            frames[source.role], reader_stats[source.path] = read_events(
                root / source.path, source, recipe
            )
    parts, items, users, bounds, stages = prepare(frames, recipe)
    del frames
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        for name, frame in parts.items():
            frame.write_parquet(staging / (name + ".parquet"), compression="zstd")
        items.write_parquet(staging / "item_mapping.parquet", compression="zstd")
        metadata = None
        if any(s.role == "metadata" for s in recipe.sources):
            metadata = prepare_metadata(
                recipe,
                root,
                staging,
                mapping_file=staging / "item_mapping.parquet",
                sources=sources,
            )
        files = {
            p.name: {"sha256": checksum(p), "bytes": p.stat().st_size} for p in staging.iterdir()
        }
        stats = {name: split_stats(frame) for name, frame in parts.items()}
        used_items = set().union(*(set(f["item_id"].unique()) for f in parts.values()))
        used_users = set().union(*(set(f["uid"].unique()) for f in parts.values()))
        warm_items = set(parts["train"]["item_id"].unique())
        catalog_stats = {
            "users": len(used_users),
            "items": len(used_items),
            "catalog_items": items.height,
            "unused_catalog_items": items.height - len(used_items),
            "warm_items": len(warm_items),
            "cold_items": len(used_items - warm_items),
            "events": sum(f.height for f in parts.values()),
        }
        manifest = {
            "format_version": FORMAT_VERSION,
            "dataset": recipe.name,
            "recipe": recipe.snapshot(),
            "timestamp_unit": recipe.timestamp_unit,
            "timestamp_origin": recipe.timestamp_origin,
            "ids": {
                "uid": "original" if recipe.original_users else "sorted original IDs from 1",
                "item_id": "sorted pre-split catalog from 1; 0 reserved for padding",
                "unused_catalog_ids_allowed": True,
            },
            "boundaries": bounds,
            "stages": stages,
            "reader_stats": reader_stats,
            "stats": stats,
            "catalog_stats": catalog_stats,
            "sources": sources,
            "files": files,
            "implementation": {
                "python": platform.python_version(),
                "dependencies": {n: importlib.metadata.version(n) for n in ["polars", "pyarrow"]},
                "source_sha256": {
                    p.name: checksum(p) for p in sorted(Path(__file__).parent.glob("*.py"))
                },
            },
        }
        if metadata is not None:
            manifest["metadata"] = metadata
        # Detect mutation of local inputs during preprocessing.
        for relative, entry in sources.items():
            if checksum(root / relative) != entry["sha256"]:
                raise ValueError(f"Source changed during preprocessing: {relative}")
        write_json(staging / "manifest.json", manifest)
        validate_artifact(staging)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_artifact(path, *, reference_lock=None):
    path = Path(path)
    saved = json.loads(manifest_path(path).read_text())
    if saved.get("format_version") != FORMAT_VERSION:
        from .notebook_artifacts import load_verified_notebook

        return load_verified_notebook(path, reference_lock)
    manifest = validate_artifact(path)
    return {name: pl.read_parquet(path / (name + ".parquet")) for name in SPLITS}, manifest


def validate_artifact(path):
    path = Path(path)
    m = json.loads(manifest_path(path).read_text())
    if m.get("format_version") != FORMAT_VERSION:
        from .notebook_artifacts import load_verified_notebook

        _, manifest = load_verified_notebook(path)
        return manifest
    recipe = recipe_from_dict(m["recipe"])
    required = {s + ".parquet" for s in SPLITS} | {"item_mapping.parquet"}
    if "metadata" in m:
        required.add("item_metadata.parquet")
    elif any(s.role == "metadata" for s in recipe.sources):
        raise ValueError("Recipe metadata is missing")
    # Earlier manifests can list auxiliary files absent from local exports.
    # Required events, item mapping and item content still receive full validation.
    optional = {"user_mapping.parquet", "metadata.json"}
    present = {p.name for p in path.iterdir()}
    declared = set(m["files"])
    missing = declared - present
    if (
        declared - optional != required
        or required - present
        or missing - optional
        or present != (declared - missing) | {"manifest.json"}
    ):
        raise ValueError("Unexpected artifact inventory")
    m["files"] = {name: entry for name, entry in m["files"].items() if name in present}
    for name, expected in m["files"].items():
        p = path / name
        if checksum(p) != expected["sha256"] or p.stat().st_size != expected["bytes"]:
            raise ValueError(f"Checksum mismatch: {name}")
    if (
        m["dataset"] != recipe.name
        or m["timestamp_unit"] != recipe.timestamp_unit
        or m["timestamp_origin"] != recipe.timestamp_origin
    ):
        raise ValueError("Manifest identity/unit mismatch")
    items = pl.read_parquet(path / "item_mapping.parquet")
    if items.columns != ["item_id", "raw_item_id"] and items.columns != ["raw_item_id", "item_id"]:
        raise ValueError("Invalid item mapping columns")
    if any(items[c].null_count() or items[c].n_unique() != items.height for c in items.columns):
        raise ValueError("Item mapping must be bijective")
    if items["item_id"].sort().to_list() != list(range(1, items.height + 1)):
        raise ValueError("Item IDs must be contiguous from 1")
    users = (
        pl.read_parquet(path / "user_mapping.parquet")
        if (path / "user_mapping.parquet").exists()
        else None
    )
    if users is not None:
        if set(users.columns) != {"raw_user_id", "uid"} or any(
            users[c].null_count() or users[c].n_unique() != users.height for c in users.columns
        ):
            raise ValueError("User mapping must be bijective")
        if users["uid"].sort().to_list() != list(range(1, users.height + 1)):
            raise ValueError("User IDs must be contiguous from 1")
    training = pl.read_parquet(path / "train.parquet")
    known_users = training.select("uid").unique()
    if recipe.protocol == "yambda_official" and m["boundaries"] != YAMBDA_BOUNDS:
        raise ValueError("Yambda boundaries differ from author code")
    if recipe.protocol == "author_splits" and m["boundaries"] != {
        "validation_start": 1628643414042,
        "test_start": 1658002729837,
    }:
        raise ValueError("Amazon boundaries differ from released splits")
    used_items, used_users = set(), set()
    for split in SPLITS:
        f = training if split == "train" else pl.read_parquet(path / (split + ".parquet"))
        if f.columns != EVENT_COLUMNS or any(
            f[c].dtype != pl.Int64 or f[c].null_count() for c in EVENT_COLUMNS
        ):
            raise ValueError("Invalid event schema")
        if not f.height or f.join(items.select("item_id"), on="item_id", how="anti").height:
            raise ValueError("Empty split or unmapped item")
        if users is not None and f.join(users.select("uid"), on="uid", how="anti").height:
            raise ValueError("Unmapped user")
        if not recipe.original_users and f["uid"].min() < 1:
            raise ValueError("Mapped user IDs must be positive")
        if recipe.cold_users == "drop" and f.join(known_users, on="uid", how="anti").height:
            raise ValueError("Cold users remain")
        if not f.select("uid", "timestamp").equals(
            f.select("uid", "timestamp").sort(["uid", "timestamp"])
        ):
            raise ValueError("Events must be ordered by user and timestamp")
        if split_stats(f) != m["stats"][split]:
            raise ValueError(f"Statistics mismatch: {split}")
        used_items.update(f["item_id"].unique())
        used_users.update(f["uid"].unique())
        b = m["boundaries"]
        if recipe.protocol == "yambda_official":
            valid = {
                "train": pl.col("timestamp") < b["train_end"],
                "validation": (pl.col("timestamp") >= b["validation_start"])
                & (pl.col("timestamp") < b["validation_end"]),
                "test": pl.col("timestamp") >= b["test_start"],
            }[split]
        else:
            valid = {
                "train": pl.col("timestamp") < b["validation_start"],
                "validation": (pl.col("timestamp") >= b["validation_start"])
                & (pl.col("timestamp") < b["test_start"]),
                "test": pl.col("timestamp") >= b["test_start"],
            }[split]
        if f.filter(~valid).height:
            raise ValueError(f"Out-of-period events in {split}")
    stage = m["stages"]
    removed = sum(x["cold_user_events_removed"] for x in stage["cold_filtering"].values())
    if stage["after_core"] - stage["gap_events_removed"] - removed != sum(
        x["events"] for x in m["stats"].values()
    ):
        raise ValueError("Stage accounting mismatch")
    warm_items = set(training["item_id"].unique())
    catalog_stats = {
        "users": len(used_users),
        "items": len(used_items),
        "catalog_items": items.height,
        "unused_catalog_items": items.height - len(used_items),
        "warm_items": len(warm_items),
        "cold_items": len(used_items - warm_items),
        "events": sum(x["events"] for x in m["stats"].values()),
    }
    if catalog_stats != m["catalog_stats"]:
        raise ValueError("Catalog statistics mismatch")
    if (
        "metadata" in m
        and validate_metadata(path, dataset=m["dataset"], report=m["metadata"]) != m["metadata"]
    ):
        raise ValueError("Manifest metadata mismatch")
    return m
