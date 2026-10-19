"""Import or encode item features independently of SETRec training."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from sidrec.data.sid_repro import read_jsonl
from sidrec.experiments.local import checksum


def save_embeddings(path: Path, vectors: np.ndarray, item_ids: list[str], metadata: dict) -> None:
    """Save a float32 matrix, explicit catalog order and its provenance together."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(vectors) != len(item_ids) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite [catalog, dimension] embeddings")
    np.savez_compressed(
        path,
        embeddings=vectors,
        item_ids=np.asarray(item_ids),
        metadata=json.dumps({**metadata, "dimension": vectors.shape[1]}),
    )


def load_embeddings(
    path: Path, item_ids: list[str], *, data_sha256: str | None = None
) -> torch.Tensor:
    """Align by item identity; CF features must originate from this training split."""
    with np.load(path, allow_pickle=False) as artifact:
        ids = artifact["item_ids"].tolist()
        vectors = artifact["embeddings"]
        metadata = json.loads(str(artifact["metadata"]))
    if (
        len(set(ids)) != len(ids)
        or set(ids) != set(item_ids)
        or vectors.ndim != 2
        or len(vectors) != len(ids)
    ):
        raise ValueError("Embedding catalog and prepared data differ")
    if data_sha256 is not None and metadata.get("data_sha256") != data_sha256:
        raise ValueError("CF features come from a different prepared split")
    if not np.isfinite(vectors).all() or not vectors.shape[1]:
        raise ValueError("Expected finite, nonempty embedding vectors")
    lookup = {item: row for row, item in enumerate(ids)}
    return torch.from_numpy(vectors[[lookup[item] for item in item_ids]].astype(np.float32))


def import_features(
    cf_path: Path, semantic_path: Path, data: dict, data_hash: str, output: Path
) -> None:
    """Convert trusted native CF pickle and semantic NPY in their original row order.

    The caller supplies features from the same native dataset. This conversion
    records that assumption; shape checks cannot prove their training provenance.
    """
    with cf_path.open("rb") as stream:
        cf = pickle.load(stream)
    if isinstance(cf, torch.Tensor):
        cf = cf.detach().cpu().numpy()
    save_embeddings(
        output / "cf_embeddings.npz",
        cf,
        data["item_ids"],
        {
            "kind": "imported_cf",
            "data_sha256": data_hash,
            "source_sha256": checksum(cf_path),
            "row_order": "native_zero_based",
            "training_provenance": "caller_supplied_native_artifact",
        },
    )
    save_embeddings(
        output / "semantic_embeddings.npz",
        np.load(semantic_path, allow_pickle=False),
        data["item_ids"],
        {
            "kind": "imported_semantics",
            "source_sha256": checksum(semantic_path),
            "row_order": "native_zero_based",
            "encoder": "not_inferred",
        },
    )


def item_texts(path: Path, item_ids: list[str], text_format: str) -> list[str]:
    """Use supplied TD-C-B texts, explicit JSONL texts, or native Amazon-2023 prompts."""
    if text_format == "native_tdcb":
        mapping = np.load(path, allow_pickle=True).item()["recid2combine"]
        if set(mapping) != set(range(len(item_ids))):
            raise ValueError("Native texts must contain every zero-based catalog row")
        return [str(mapping[index]) for index in range(len(item_ids))]

    def clean(value: object) -> str:
        return "" if value is None else str(value).strip()

    texts = {}
    wanted = set(item_ids)
    for record in read_jsonl(path):
        if text_format == "jsonl":
            item, text = str(record["item_id"]), record["text"]
        elif text_format == "amazon23_metadata":
            item = str(record.get("parent_asin") or record.get("asin"))
            if item not in wanted:
                continue
            parts = []
            title = clean(record.get("title"))
            description = record.get("description") or ""
            description = (
                " ".join(clean(part) for part in description)
                if isinstance(description, list)
                else clean(description)
            )
            categories = record.get("categories") or []
            brand = clean(record.get("store"))
            if title:
                parts.append(f"The item title is {title}.")
            if description:
                description = description.strip()
                parts.append(description if description.endswith(".") else description + ".")
            if isinstance(categories, list):
                joined = " , ".join(clean(category) for category in categories if clean(category))
                if joined:
                    parts.append(f"It has the categories of {joined}.")
            if brand:
                parts.append(f"The brand of this item is {brand}.")
            text = " ".join(parts).strip()
        else:
            raise ValueError("Unknown semantics.text_format")
        if item in wanted:
            if item in texts or not isinstance(text, str):
                raise ValueError("Duplicate item or non-string text")
            texts[item] = text
    if set(texts) != wanted:
        raise ValueError("Missing item texts; provide the complete catalog")
    return [texts[item] for item in item_ids]


def build_embeddings(
    source: Path, encoder: Path, data: dict, settings: dict, output: Path, device: str
) -> None:
    """Run an already-local SentenceTransformer; never download weights implicitly."""
    from sentence_transformers import SentenceTransformer

    texts = item_texts(source, data["item_ids"], settings["text_format"])
    model = SentenceTransformer(str(encoder), local_files_only=True, device=device)
    # None preserves the saved sentence-T5 max length, as in SID-Repro.
    if settings["max_length"] is not None:
        model.max_seq_length = settings["max_length"]
    vectors = model.encode(
        texts,
        batch_size=settings["batch_size"],
        convert_to_numpy=True,
        normalize_embeddings=settings["normalize_embeddings"],
        show_progress_bar=True,
    )
    save_embeddings(
        output / "semantic_embeddings.npz",
        vectors,
        data["item_ids"],
        {
            "kind": "semantic",
            "encoder": settings["encoder"],
            "revision": f"sha256:{checksum(encoder)}",
            "text_format": settings["text_format"],
            "text_sha256": checksum(source),
            "pooling": "saved_sentence_transformer_modules",
            "max_length": model.max_seq_length,
            "normalization": settings["normalize_embeddings"],
        },
    )
