"""Audit prepared audio against train item IDs without materializing the vector table."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .data import split_path


def audit_audio(
    root: Path,
    *,
    column: str = "normalized_embed",
    dimension: int = 128,
    output: Path | None = None,
    fit_splits: tuple[str, ...] = ("train",),
    missing_policy: str = "fail_if_missing",
) -> dict:
    """Audit fitting items; optionally fill absent content from known fitting items."""
    import numpy as np
    import pyarrow.parquet as pq

    if fit_splits not in {("train",), ("train", "validation")}:
        raise ValueError("Audio fitting may use train or train+validation, never test")
    if missing_policy not in {"fail_if_missing", "fit_catalog_mean"}:
        raise ValueError("Unknown missing audio policy")
    if dimension < 1:
        raise ValueError("Audio dimension must be positive")
    mapping = pq.read_table(root / "item_mapping.parquet", columns=["item_id", "raw_item_id"])
    internal = mapping["item_id"].to_pylist()
    raw = [
        str(value) if value is not None else None for value in mapping["raw_item_id"].to_pylist()
    ]
    if (
        any(value is None for value in raw)
        or len(set(raw)) != len(raw)
        or len(set(internal)) != len(internal)
        or any(not isinstance(value, int) or value < 1 for value in internal)
    ):
        raise ValueError("Item mapping must be bijective with positive internal IDs")
    lookup = dict(zip(internal, raw))
    train_ids = set()
    for split in fit_splits:
        for batch in pq.ParquetFile(split_path(root, split)).iter_batches(columns=["item_id"]):
            train_ids.update(batch.column(0).to_pylist())
    if not train_ids or train_ids - lookup.keys():
        raise ValueError("Train catalog is empty or contains unmapped item IDs")
    wanted = {lookup[item] for item in train_ids}
    aligned = None
    if output is not None:
        output = output.resolve()
        checkout = Path(__file__).resolve().parents[1]
        if (
            output.exists()
            or output.is_relative_to(root.resolve())
            or output.is_relative_to(checkout)
        ):
            raise ValueError("Audio cache must be new and outside inputs and checkout")
        output.parent.mkdir(parents=True, exist_ok=True)
        aligned = np.lib.format.open_memmap(
            output, mode="w+", dtype=np.float32, shape=(len(train_ids), dimension)
        )
        positions = {lookup[item]: row for row, item in enumerate(sorted(train_ids))}
    metadata = pq.ParquetFile(root / "item_metadata.parquet")
    if not {"raw_item_id", column}.issubset(metadata.schema_arrow.names):
        raise ValueError(f"Prepared metadata requires raw_item_id and {column}")
    found, usable = set(), set()
    lengths = Counter()
    invalid = null_vectors = metadata_rows = 0
    vector_sum = np.zeros(dimension, dtype=np.float64)
    min_norm, max_norm, norm_sum = float("inf"), 0.0, 0.0
    for batch in metadata.iter_batches(batch_size=8192, columns=["raw_item_id", column]):
        metadata_rows += batch.num_rows
        ids, vectors = (batch.column(i).to_pylist() for i in (0, 1))
        for item, vector in zip(ids, vectors):
            item = str(item) if item is not None else None
            if item not in wanted:
                continue
            if item in found:
                raise ValueError("Duplicate raw item ID in train audio metadata")
            found.add(item)
            if vector is None:
                null_vectors += 1
                continue
            lengths[len(vector)] += 1
            if len(vector) != dimension or any(value is None for value in vector):
                invalid += 1
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                values = np.asarray(vector, dtype=np.float32)
            if not np.isfinite(values).all():
                invalid += 1
                continue
            norm = float(np.linalg.norm(values.astype(np.float64)))
            min_norm, max_norm = min(min_norm, norm), max(max_norm, norm)
            norm_sum += norm
            vector_sum += values
            usable.add(item)
            if aligned is not None:
                aligned[positions[item]] = values
    imputed = 0
    missing = wanted - usable
    if aligned is not None:
        if invalid or (missing and (missing_policy == "fail_if_missing" or not usable)):
            del aligned
            output.unlink()
            raise ValueError(
                "Audio cache incomplete or invalid: requires valid known vectors and an explicit missing policy"
            )
        if missing:
            mean = (vector_sum / len(usable)).astype(np.float32)
            for item in missing:
                aligned[positions[item]] = mean
            imputed = len(missing)
        aligned.flush()
        del aligned
    return {
        "source": "prepared_item_metadata",
        "fit_splits": list(fit_splits),
        "column": column,
        "dimension": dimension,
        "dtype": "float32",
        "metadata_rows": metadata_rows,
        "train_items": len(wanted),
        "matched_train_items": len(found),
        "valid_train_vectors": len(usable),
        "absent_train_items": len(wanted - found),
        "null_train_vectors": null_vectors,
        "invalid_train_vectors": invalid,
        "missing_train_items": len(wanted - usable),
        "observed_lengths": dict(sorted(lengths.items())),
        "finite": invalid == 0,
        "all_vector_lengths_checked": invalid == 0 and len(wanted) == len(found) == len(usable),
        "norm": {
            "min": min_norm if usable else None,
            "max": max_norm if usable else None,
            "mean": norm_sum / len(usable) if usable else None,
        },
        "missing_policy": missing_policy,
        "imputed_items": imputed,
        "mean_support_items": len(usable),
        "mean_fit_splits": list(fit_splits),
        "cache_written": output is not None,
    }


def prepare_features(profile, root, output, *, fit_splits=("train",), cache=None):
    """Return phase-aligned content without changing prepared interactions."""
    import json

    import numpy as np

    if profile["features"].get("source", "shared_author_audio_vectors") not in {
        "shared_product_text",
        "shared_business_text",
    }:
        report = audit_audio(
            root,
            column=profile["features"]["column"],
            dimension=profile["features"]["input_dim"],
            output=output / "audio.npy",
            fit_splits=fit_splits,
            missing_policy=profile["features"].get("missing_content", "fail_if_missing"),
        )
        vectors = np.load(output / "audio.npy", mmap_mode="r")
    else:
        if cache is None:
            raise ValueError("Text training requires --features from prepare-features")
        from .text_features import read
        from .training_data import TrainingData

        catalog = TrainingData(root, 1, dense=True, fit_splits=fit_splits).catalog
        vectors, report = read(root, cache, catalog, profile["features"])
        expected = profile.get("feature_cache_sha256")
        if expected and expected != report["cache_manifest_sha256"]:
            raise ValueError("Refit feature cache differs from validation selection")
        profile["feature_cache_sha256"] = report["cache_manifest_sha256"]
        report["fit_splits"] = list(fit_splits)
    (output / "feature_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return vectors, report
