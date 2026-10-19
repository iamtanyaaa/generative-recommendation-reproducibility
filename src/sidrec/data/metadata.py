"""Full native item content, keyed by raw IDs; no interaction filtering.

JSON records are retained losslessly in metadata_json to avoid discarding fields
or forcing heterogeneous nested structures into an inferred Arrow schema.
Native Parquet vectors retain all columns, with only the raw ID column renamed.
"""

import ast
import gzip
import json
import shutil
import tempfile
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .sources import acquire, checksum, manifest_path, write_json

METADATA_VERSION = "sidrec-metadata-v1"


def item_content(root):
    """Lazy catalog left join; full raw content remains unchanged on disk.

    Collect the result when needed, or project desired content columns first.
    Extra native rows do not enter model catalogs; missing rows remain explicit.
    """
    root = Path(root)
    items = pl.scan_parquet(root / "item_mapping.parquet").with_columns(
        pl.col("raw_item_id").cast(pl.String).alias("_metadata_raw_id")
    )
    content = (
        pl.scan_parquet(root / "item_metadata.parquet")
        .with_columns(
            pl.col("raw_item_id").cast(pl.String).alias("_metadata_raw_id"),
            pl.lit(True).alias("_content_present"),
        )
        .drop("raw_item_id")
    )
    return (
        items.join(content, on="_metadata_raw_id", how="left", validate="1:1")
        .with_columns(pl.col("_content_present").is_null().alias("metadata_missing"))
        .drop("_metadata_raw_id", "_content_present")
        .sort("item_id")
    )


def write_full_metadata(path, source, recipe, output):
    """Stream conversion without filtering, remapping or dropping missing fields."""
    path, output = Path(path), Path(output)
    field = source.id_field or recipe.item_field
    writer = None
    try:
        if source.format == "parquet":
            original = pq.ParquetFile(path)
            names = original.schema_arrow.names
            if field not in names or ("raw_item_id" in names and field != "raw_item_id"):
                raise ValueError("Invalid native metadata ID column")
            if field != "item_id" and "item_id" in names:
                raise ValueError("Native metadata must not contain internal item_id")
            columns = ["raw_item_id" if c == field else c for c in names]
            for batch in original.iter_batches(batch_size=32768):
                table = pa.Table.from_batches([batch]).rename_columns(columns)
                if writer is None:
                    writer = pq.ParquetWriter(output, table.schema, compression="zstd")
                writer.write_table(table)
        elif source.format in {"jsonl", "python_literal"}:
            schema = pa.schema([("raw_item_id", pa.string()), ("metadata_json", pa.large_string())])
            writer = pq.ParquetWriter(output, schema, compression="zstd")
            opener = gzip.open if path.suffix == ".gz" else open
            rows = []
            with opener(path, "rt", encoding="utf-8") as handle:
                for line, text in enumerate(handle, 1):
                    try:
                        record = (
                            ast.literal_eval(text)
                            if source.format == "python_literal"
                            else json.loads(text)
                        )
                        raw_id = record[field]
                        if not isinstance(raw_id, str) or not raw_id.strip():
                            raise ValueError("Expected a nonempty native string ID")
                        rows.append(
                            {
                                "raw_item_id": raw_id,
                                "metadata_json": json.dumps(
                                    record, ensure_ascii=False, allow_nan=False
                                ),
                            }
                        )
                    except (ValueError, TypeError, KeyError, SyntaxError) as exc:
                        raise ValueError(f"{path}: invalid metadata row {line}") from exc
                    if len(rows) == 8192:
                        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                        rows.clear()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        else:
            raise ValueError("Unsupported metadata format")
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError("Empty native metadata")


def mapping_coverage(root):
    """Check the full bijection and item coverage of every saved split."""
    from .preprocessing import SPLITS

    root = Path(root)
    items = pl.read_parquet(root / "item_mapping.parquet")
    if set(items.columns) != {"raw_item_id", "item_id"} or any(
        items[c].null_count() or items[c].n_unique() != items.height for c in items.columns
    ):
        raise ValueError("Item mapping must be a bijection")
    if items["item_id"].cast(pl.Int64).sort().to_list() != list(range(1, items.height + 1)):
        raise ValueError("Item IDs must be contiguous from 1")
    if (
        items["raw_item_id"].dtype == pl.String
        and items.filter(pl.col("raw_item_id").str.strip_chars() == "").height
    ):
        raise ValueError("Empty raw item ID")
    catalog = items.select(pl.col("item_id").cast(pl.Int64))
    used = set()
    splits = {}
    for name in SPLITS:
        from .preprocessing import EVENT_COLUMNS

        source = root / (name + ".parquet")
        if name == "validation" and not source.exists():
            source = root / "val.parquet"
        f = pl.read_parquet(source).select(EVENT_COLUMNS).cast({c: pl.Int64 for c in EVENT_COLUMNS})
        missing = f.join(catalog, on="item_id", how="anti").height
        if missing:
            raise ValueError(f"{name}: {missing} events have no item mapping")
        used.update(f["item_id"].unique())
        splits[name] = {
            "events": f.height,
            "items": f["item_id"].n_unique(),
            "unmapped_events": missing,
        }
    return {
        "bijective": True,
        "catalog_items": items.height,
        "used_items": len(used),
        "unused_catalog_items": items.height - len(used),
        "splits": splits,
    }


def content_coverage(metadata_file, mapping_file):
    # Project only IDs: the 13.8GB audio vectors are never materialized in RAM.
    native = pl.scan_parquet(metadata_file)
    if "item_id" in native.collect_schema() or "raw_item_id" not in native.collect_schema():
        raise ValueError("Metadata must use raw_item_id, not internal item_id")
    ids = native.select(pl.col("raw_item_id").cast(pl.String)).collect()
    if (
        not ids.height
        or ids["raw_item_id"].null_count()
        or ids["raw_item_id"].n_unique() != ids.height
    ):
        raise ValueError("Native metadata IDs must be unique and nonnull")
    if ids.filter(pl.col("raw_item_id").str.strip_chars() == "").height:
        raise ValueError("Empty metadata ID")
    items = pl.read_parquet(mapping_file).select(pl.col("raw_item_id").cast(pl.String))
    matched = items.join(ids, on="raw_item_id", how="semi").height
    return {
        "source_rows": ids.height,
        "catalog_items": items.height,
        "matched_items": matched,
        "missing_items": items.height - matched,
        "extra_source_items": ids.height - matched,
        "missing_policy": "keep interactions and mapping; missing content is not a zero vector",
    }


def prepare_metadata(recipe, raw_dir, destination, *, mapping_file, sources):
    selected = [s for s in recipe.sources if s.role == "metadata"]
    if len(selected) != 1:
        raise ValueError("Recipe must specify one full metadata source")
    source = selected[0]
    destination = Path(destination)
    target = destination / "item_metadata.parquet"
    write_full_metadata(Path(raw_dir) / source.path, source, recipe, target)
    coverage = content_coverage(target, mapping_file)
    report = {
        "format_version": METADATA_VERSION,
        "dataset": recipe.name,
        "key": "raw_item_id",
        "native_id_field": source.id_field or recipe.item_field,
        "policy": "all native rows and fields; no split/core/cold-item filtering",
        "representation": "native_parquet" if source.format == "parquet" else "full_record_json",
        "source": sources[source.path],
        "source_spec": vars(source),
        "coverage": coverage,
        "mapping_sha256": checksum(mapping_file),
        "file": {"name": target.name, "sha256": checksum(target), "bytes": target.stat().st_size},
    }
    if checksum(Path(raw_dir) / source.path) != sources[source.path]["sha256"]:
        raise ValueError("Metadata source changed during conversion")
    return report


def validate_metadata(root, *, mapping_file=None, dataset=None, report=None):
    root = Path(root)
    mapping_file = Path(mapping_file) if mapping_file is not None else root / "item_mapping.parquet"
    if report is None:
        report = json.loads(manifest_path(root).read_text()).get("metadata")
    if report is None and (root / "metadata.json").exists():
        report = json.loads((root / "metadata.json").read_text())
    if report is None:
        # Notebook manifests originally had no content provenance. The remaining
        # raw-ID content can still be checked structurally against the mapping.
        target = root / "item_metadata.parquet"
        return {
            "format_version": METADATA_VERSION,
            "dataset": dataset,
            "key": "raw_item_id",
            "coverage": content_coverage(target, mapping_file),
            "mapping_sha256": checksum(mapping_file),
            "file": {
                "name": target.name,
                "sha256": checksum(target),
                "bytes": target.stat().st_size,
            },
        }
    if report["format_version"] != METADATA_VERSION or report["key"] != "raw_item_id":
        raise ValueError("Unknown metadata contract")
    if dataset is not None and report["dataset"] != dataset:
        raise ValueError("Metadata belongs to another dataset")
    if checksum(mapping_file) != report["mapping_sha256"]:
        raise ValueError("Metadata is linked to a different item mapping")
    entry = report["file"]
    if entry["name"] != "item_metadata.parquet":
        raise ValueError("Invalid metadata filename")
    target = root / entry["name"]
    if checksum(target) != entry["sha256"] or target.stat().st_size != entry["bytes"]:
        raise ValueError("Metadata checksum mismatch")
    if content_coverage(target, mapping_file) != report["coverage"]:
        raise ValueError("Metadata coverage mismatch")
    return report


def attach_metadata(recipe, *, artifact, raw_dir, output, download=False, source_uri=None):
    """Produce only new content files and updated v2 manifest for an existing dataset.

    Event files/mappings are read and verified, never copied or rewritten.
    The caller can merge this delta into a copy of the prepared dataset.
    """
    from .artifacts import FORMAT_VERSION, validate_artifact

    artifact, output = Path(artifact).resolve(), Path(output).resolve()
    if (
        output.exists()
        or output.is_relative_to(artifact)
        or output.is_relative_to(Path(raw_dir).resolve())
    ):
        raise ValueError("Metadata output must be a new directory outside inputs")
    manifest = validate_artifact(artifact)
    if manifest["dataset"] != recipe.name:
        raise ValueError("Artifact belongs to another dataset")
    coverage = mapping_coverage(artifact)
    sources = acquire(recipe, raw_dir, download=download, source_uri=source_uri, roles={"metadata"})
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        report = prepare_metadata(
            recipe,
            raw_dir,
            staging,
            mapping_file=artifact / "item_mapping.parquet",
            sources=sources,
        )
        validate_metadata(
            staging,
            mapping_file=artifact / "item_mapping.parquet",
            dataset=recipe.name,
            report=report,
        )
        # Keep provenance in the dataset's own manifest, including notebook layouts.
        original = (
            manifest
            if manifest["format_version"] == FORMAT_VERSION
            else json.loads(manifest_path(artifact).read_text())
        )
        original["metadata"] = report
        p = staging / "item_metadata.parquet"
        original.setdefault("files", {})[p.name] = {
            "sha256": checksum(p),
            "bytes": p.stat().st_size,
        }
        original["files"].pop("metadata.json", None)
        write_json(staging / manifest_path(artifact).name, original)
        staging.rename(output)
        return {
            "dataset": recipe.name,
            "mapping_verification": coverage,
            "metadata": report,
            "unchanged_files": {
                p.name: checksum(p)
                for p in artifact.iterdir()
                if p.name
                in {
                    "item_mapping.parquet",
                    "user_mapping.parquet",
                    "train.parquet",
                    "validation.parquet",
                    "test.parquet",
                }
            },
        }
    finally:
        if staging.exists():
            shutil.rmtree(staging)
