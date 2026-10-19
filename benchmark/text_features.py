"""Frozen dataset-specific text features; learned SID transforms remain phase-specific."""

from __future__ import annotations

import argparse
import html
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from sidrec.data.sources import checksum
from sidrec.experiments.encoder_identity import MANIFEST as ENCODER_INVENTORY
from sidrec.experiments.encoder_identity import verify_encoder

ENCODER = "sentence-transformers/sentence-t5-base"
REVISION = "fc5d4628481afbbaaacd7af6bb07cf9d3865f781"
RECIPE = "product_title_brand_categories_description_v1"
YELP_RECIPE = "business_name_categories_city_state_attributes_v1"


def recipe_for_dataset(dataset: str) -> str:
    return YELP_RECIPE if dataset == "yelp" else RECIPE


def dataset_name(data: Path) -> str:
    from sidrec.data.sources import manifest_path

    if not list(data.glob("*manifest*.json")):
        return ""
    path = manifest_path(data)
    return json.loads(path.read_text())["dataset"] if path.exists() else ""


def yelp_text(record: dict) -> str:
    """Business descriptors only; exclude ratings, review counts, reviews and IDs."""
    import ast

    def values(value):
        if isinstance(value, str):
            value = " ".join(html.unescape(value).split())
            if value.startswith("{"):
                try:
                    parsed = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    pass
                else:
                    if isinstance(parsed, dict):
                        return values(parsed)
            return value if value not in {"", "None", "null"} else ""
        if isinstance(value, dict):
            return "; ".join(
                f"{key}: {text}" for key in sorted(value) if (text := values(value[key]))
            )
        if isinstance(value, (list, tuple)):
            return "; ".join(text for part in value if (text := values(part)))
        return str(value) if isinstance(value, (bool, int, float)) else ""

    fields = [
        f"{key}: {text}"
        for key in ("name", "categories", "city", "state", "attributes")
        if (text := values(record.get(key)))
    ]
    if not fields:
        raise ValueError("Catalog item has no usable business text")
    return ". ".join(fields)


def product_text(record: dict) -> str:
    """Stable field order, no IDs, review text, ratings or label-derived features."""

    def strings(value):
        if isinstance(value, str):
            return [value]
        if isinstance(value, (list, tuple)):
            return [text for part in value for text in strings(part)]
        return []

    fields = []
    for key in ("title", "brand", "categories", "description"):
        values = []
        for value in strings(record.get(key)):
            value = " ".join(re.sub(r"<[^>]*>", " ", html.unescape(value)).split())
            if value and value not in values:
                values.append(value)
        if values:
            fields.append(f"{key}: " + "; ".join(values))
    if not fields:
        raise ValueError("Catalog item has no usable product text")
    return ". ".join(fields)


def identity(data: Path) -> dict:
    return {
        name: checksum(data / name) for name in ("item_mapping.parquet", "item_metadata.parquet")
    }


def catalog_texts(data: Path) -> tuple[list[int], list[str]]:
    builder = yelp_text if dataset_name(data) == "yelp" else product_text
    mapping = pq.read_table(data / "item_mapping.parquet").to_pydict()
    pairs = sorted(zip(mapping["item_id"], map(str, mapping["raw_item_id"])))
    ids, raw = zip(*pairs)
    if len(set(ids)) != len(ids) or len(set(raw)) != len(raw):
        raise ValueError("Item mapping must be bijective")
    wanted, records = set(raw), {}
    metadata = pq.ParquetFile(data / "item_metadata.parquet")
    for batch in metadata.iter_batches(batch_size=8192):
        for row in batch.to_pylist():
            key = str(row["raw_item_id"])
            if key not in wanted:
                continue
            if key in records:
                raise ValueError("Duplicate product metadata ID")
            record = json.loads(row["metadata_json"]) if "metadata_json" in row else row
            records[key] = builder(record)
    if wanted - records.keys():
        raise ValueError(f"Missing product metadata for {len(wanted - records.keys())} items")
    return list(ids), [records[key] for key in raw]


def build(data: Path, output: Path, encoder: Path, device: str) -> dict:
    checkout = Path(__file__).resolve().parents[1]
    if output.exists() or output.is_relative_to(data) or output.is_relative_to(checkout):
        raise ValueError("Use a new feature directory outside inputs and checkout")
    ids, texts = catalog_texts(data)
    verified = verify_encoder(encoder, ENCODER, REVISION)
    snapshot = verified["files_sha256"]
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(encoder), device=device, local_files_only=True)
    model.float().eval()
    model.max_seq_length = 256
    values = model.encode(
        texts,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    if values.shape != (len(ids), 768) or not np.isfinite(values).all():
        raise ValueError("Shared encoder must return finite 768-D features")
    if verify_encoder(encoder, ENCODER, REVISION) != verified:
        raise ValueError("Encoder snapshot changed during feature generation")
    output.mkdir(parents=True)
    np.save(output / "vectors.npy", values)
    np.save(output / "item_ids.npy", np.asarray(ids, dtype=np.int64))
    report = {
        "version": 2,
        "encoder_verification": verified,
        "encoder": ENCODER,
        "revision": REVISION,
        "encoder_snapshot_sha256": snapshot,
        "recipe": recipe_for_dataset(dataset_name(data)),
        "inputs": identity(data),
        "items": len(ids),
        "dimension": 768,
        "max_length": 256,
        "normalized": True,
        "dtype": "float32",
        "fit_scope": "frozen_item_metadata_only_no_interactions",
        "files": {name: checksum(output / name) for name in ("vectors.npy", "item_ids.npy")},
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def read(data: Path, cache: Path, catalog: np.ndarray, settings: dict):
    report = json.loads((cache / "manifest.json").read_text())
    if (
        report.get("version") not in (1, 2)
        or report["inputs"] != identity(data)
        or report["recipe"] != recipe_for_dataset(dataset_name(data))
        or report["recipe"] != settings.get("recipe", RECIPE)
        or report["encoder"] != settings["encoder"]
        or report["revision"] != settings["revision"]
    ):
        raise ValueError("Text cache identity differs from prepared metadata or encoder policy")
    if report["version"] == 1:
        warnings.warn(
            "Legacy text cache: encoder origin was not verified; existing bytes are unchanged",
            UserWarning,
            stacklevel=2,
        )
    else:
        proof = report.get("encoder_verification", {})
        if (
            proof.get("method") != "public_revision_file_hashes_v1"
            or proof.get("repository") != report["encoder"]
            or proof.get("revision") != report["revision"]
            or proof.get("inventory_sha256") != checksum(ENCODER_INVENTORY)
            or not proof.get("files_sha256")
            or proof.get("files_sha256") != report["encoder_snapshot_sha256"]
        ):
            raise ValueError("Text cache encoder verification is missing or inconsistent")
    for name, digest in report["files"].items():
        if checksum(cache / name) != digest:
            raise ValueError(f"Text cache checksum mismatch: {name}")
    ids = np.load(cache / "item_ids.npy", allow_pickle=False)
    values = np.load(cache / "vectors.npy", mmap_mode="r", allow_pickle=False)
    if (
        ids.ndim != 1
        or not len(ids)
        or np.any(np.diff(ids) <= 0)
        or values.shape != (len(ids), settings["input_dim"])
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError("Text cache has invalid ID order, shape or vectors")
    positions = np.searchsorted(ids, catalog)
    if np.any(positions >= len(ids)) or not np.array_equal(ids[positions], catalog):
        raise ValueError("Text cache does not cover the fitting catalog")
    return values[positions], {
        "source": (
            "shared_frozen_business_text"
            if settings.get("recipe") == YELP_RECIPE
            else "shared_frozen_product_text"
        ),
        "encoder_origin_verified_at_build": report["version"] == 2,
        "cache_manifest_sha256": checksum(cache / "manifest.json"),
        "dimension": settings["input_dim"],
        "items": len(catalog),
        "imputed_items": 0,
    }


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(arguments)
    from sidrec.data.artifacts import validate_artifact

    validate_artifact(args.data.resolve())
    build(args.data.resolve(), args.output.resolve(), args.encoder.resolve(), args.device)
