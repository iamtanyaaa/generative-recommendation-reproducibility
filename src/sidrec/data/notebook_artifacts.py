"""Read existing Yambda/Video Games notebook layouts without changing IDs.

Validate schemas, mapping coverage, saved counts, temporal bounds and metadata.
An explicitly supplied checksum lock is optional; no repository registry is needed.
"""

import json
from pathlib import Path

import polars as pl

from sidrec.paths import ROOT

from .config import load_recipe
from .preprocessing import EVENT_COLUMNS, SPLITS, YAMBDA_BOUNDS
from .sources import checksum, manifest_path


def load_verified_notebook(path, reference_lock=None):
    root = Path(path)
    original = json.loads(manifest_path(root).read_text())
    name = original.get("dataset")
    if name not in {"yambda-50m", "amazon-2023-video-games"}:
        raise ValueError("Unsupported notebook dataset; expected Yambda or Video Games")
    config_root = ROOT / "configs"
    lock = reference_lock
    if lock is not None and lock["dataset"] != name:
        raise ValueError("Reference lock belongs to another dataset")
    for filename, expected in (lock["files"] if lock is not None else {}).items():
        p = (root / filename).resolve()
        if not p.is_relative_to(root.resolve()) or checksum(p) != expected["sha256"]:
            raise ValueError(f"Published notebook checksum mismatch: {filename}")
    recipe = load_recipe(config_root / "datasets" / (name + ".toml"))
    if original.get("timestamp_unit", recipe.timestamp_unit) != recipe.timestamp_unit:
        raise ValueError("Notebook timestamp unit differs from the dataset contract")
    parts = {}
    items = pl.read_parquet(root / "item_mapping.parquet")
    if set(items.columns) != {"raw_item_id", "item_id"} or any(
        items[c].null_count() or items[c].n_unique() != items.height for c in items.columns
    ):
        raise ValueError("Invalid notebook item mapping")
    if items["item_id"].cast(pl.Int64).sort().to_list() != list(range(1, items.height + 1)):
        raise ValueError("Notebook item IDs must start at 1 and be contiguous")
    catalog = items.select(pl.col("item_id").cast(pl.Int64))
    for split in SPLITS:
        filename = lock["split_files"][split] if lock is not None else split + ".parquet"
        if split == "validation" and not (root / filename).exists():
            filename = "val.parquet"
        f = pl.read_parquet(root / filename)
        if set(f.columns) != set(EVENT_COLUMNS) or any(
            not f[c].dtype.is_integer() or f[c].null_count() for c in EVENT_COLUMNS
        ):
            raise ValueError("Invalid notebook event schema")
        f = f.select(EVENT_COLUMNS).cast({c: pl.Int64 for c in EVENT_COLUMNS})
        if not f.height or (not recipe.original_users and f["uid"].min() < 1):
            raise ValueError("Notebook splits need events with positive mapped user IDs")
        if f.join(catalog, on="item_id", how="anti").height:
            raise ValueError("Unmapped notebook item")
        if not f.select("uid", "timestamp").equals(
            f.select("uid", "timestamp").sort(["uid", "timestamp"])
        ):
            raise ValueError("Unordered notebook events")
        if recipe.protocol == "yambda_official":
            b = YAMBDA_BOUNDS
            valid = {
                "train": pl.col("timestamp") < b["train_end"],
                "validation": (pl.col("timestamp") >= b["validation_start"])
                & (pl.col("timestamp") < b["validation_end"]),
                "test": pl.col("timestamp") >= b["test_start"],
            }[split]
        else:
            valid = {
                "train": pl.col("timestamp") < 1628643414042,
                "validation": (pl.col("timestamp") >= 1628643414042)
                & (pl.col("timestamp") < 1658002729837),
                "test": pl.col("timestamp") >= 1658002729837,
            }[split]
        if f.filter(~valid).height:
            raise ValueError("Notebook event outside its period")
        parts[split] = f
    if recipe.cold_users == "drop":
        known = parts["train"].select("uid").unique()
        if any(f.join(known, on="uid", how="anti").height for f in parts.values()):
            raise ValueError("Notebook cold users remain")
    manifest = {
        "format_version": "verified-notebook" if lock is not None else "notebook-events",
        "dataset": name,
        "recipe": recipe.snapshot(),
        "timestamp_unit": recipe.timestamp_unit,
        "timestamp_origin": recipe.timestamp_origin,
        "files": lock["files"] if lock is not None else {},
        "sources": lock.get("sources", {}) if lock is not None else {},
        "ids": {
            "uid": "original" if recipe.original_users else "sorted original IDs from 1",
            "item_id": "sorted pre-split catalog from 1; 0 reserved for padding",
        },
        "original_manifest": original,
    }
    if lock is not None:
        manifest["verification"] = {
            "reference_lock": lock,
            "source_reconstruction": lock["reproduction_job"],
        }
    manifest["stats"] = {
        name: f.select(
            pl.len().alias("events"),
            pl.col("uid").n_unique().alias("users"),
            pl.col("item_id").n_unique().alias("items"),
            pl.col("timestamp").min().alias("min_timestamp"),
            pl.col("timestamp").max().alias("max_timestamp"),
        ).row(0, named=True)
        for name, f in parts.items()
    }
    for entry in original.get("counts", []):
        split = "validation" if entry["split"] == "val" else entry["split"]
        for key in ["events", "users", "items", "min_timestamp", "max_timestamp"]:
            if key in entry and entry[key] != manifest["stats"][split][key]:
                raise ValueError("Notebook statistics differ from saved manifest")
    for split, count in original.get("events", {}).items():
        split = "validation" if split == "val" else split
        if count != manifest["stats"][split]["events"]:
            raise ValueError("Notebook event count differs from saved manifest")
    used_items = set().union(*(set(f["item_id"].unique()) for f in parts.values()))
    used_users = set().union(*(set(f["uid"].unique()) for f in parts.values()))
    warm_items = set(parts["train"]["item_id"].unique())
    manifest["catalog_stats"] = {
        "users": len(used_users),
        "items": len(used_items),
        "catalog_items": items.height,
        "unused_catalog_items": items.height - len(used_items),
        "warm_items": len(warm_items),
        "cold_items": len(used_items - warm_items),
        "events": sum(f.height for f in parts.values()),
    }
    manifest["boundaries"] = (
        dict(YAMBDA_BOUNDS)
        if recipe.protocol == "yambda_official"
        else {"validation_start": 1628643414042, "test_start": 1658002729837}
    )
    if (root / "item_metadata.parquet").exists():
        from .metadata import validate_metadata

        manifest["metadata"] = validate_metadata(root, dataset=name)
    return parts, manifest
