"""Explicit Amazon-2014 leave-one-out profile and tensor batches for TIGER."""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def records(path: Path):
    """Read local Amazon JSONL (optionally gzip), including legacy literal metadata."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield ast.literal_eval(line)


def digest(path: Path) -> str:
    """Hash an input without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_sids(path: Path, positions: int, size: int) -> tuple[list[str], torch.Tensor]:
    """Read unique item IDs and unique local SID tuples, with strict vocabulary checks."""
    with np.load(path, allow_pickle=False) as artifact:
        ids, codes = artifact["item_ids"], artifact["sids"]
    if ids.ndim != 1 or ids.dtype.kind not in ("U", "S") or len(ids) == 0:
        raise ValueError("item_ids must be a nonempty string vector")
    if codes.shape != (len(ids), positions) or codes.dtype.kind not in ("i", "u"):
        raise ValueError("SID shape/dtype mismatch")
    if (codes < 0).any() or (codes >= size).any():
        raise ValueError("SID codes outside vocabulary")
    item_ids = ids.astype(str).tolist()
    if len(set(item_ids)) != len(ids) or len(np.unique(codes, axis=0)) != len(ids):
        raise ValueError("Item IDs and final SIDs must both be unique")
    return item_ids, torch.from_numpy(codes.astype(np.int64))


def collate(rows: list[tuple]) -> dict[str, torch.Tensor]:
    """Right-pad encoder inputs; labels contain the SID followed by EOS."""
    inputs, labels, targets = zip(*rows)
    tokens = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=0)
    return {
        "input_ids": tokens,
        "attention_mask": tokens.ne(0),
        "labels": torch.stack(labels),
        "targets": torch.tensor(targets),
    }


def implementation_hashes() -> dict[str, str]:
    """Identify the actual local implementation, independent of Git commits."""
    return {path.name: digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))}


def preference_texts(rows, catalog: set[str], fields: list[str]) -> dict[str, str]:
    """Literal published meta_map string-field and carry-forward behavior.

    Numeric price and list categories are ignored by that source. Missing string
    attributes retain the previous item's value. Keep this explicit for parity.
    """
    import html
    import re

    attributes: dict[str, str] = {}
    texts = {}
    for row in rows:
        item = str(row["asin"])
        if item not in catalog:
            continue
        for field in fields:
            value = row.get(field)
            if isinstance(value, str):
                value = html.unescape(value).strip()
                value = re.sub(r"<[^>]+>", "", value)
                value = re.sub(r"[\n\t]", " ", value)
                value = re.sub(r" +", " ", value)
                attributes[field] = re.sub(r"[^\x00-\x7F]", " ", value) + " "
            elif isinstance(value, dict):
                raise ValueError(
                    "Dictionary metadata needs the source's dataset-specific flattening"
                )
        texts[item] = ", ".join(f"{key.capitalize()}: {value}" for key, value in attributes.items())
    return texts


def prepare_preference(
    reviews: Path, metadata: Path, output: Path, settings: dict, expected: dict
) -> dict:
    """Source 5-core, first-encounter IDs, recent 20 items BEFORE prefix construction."""
    from collections import Counter

    users: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for index, row in enumerate(records(reviews)):
        if float(row["overall"]) > 0:
            users[str(row["reviewerID"])].append(
                (int(row["unixReviewTime"]), index, str(row["asin"]))
            )
    users = {user: sorted(events, key=lambda event: event[0]) for user, events in users.items()}
    while True:
        counts = Counter(item for events in users.values() for _, _, item in events)
        filtered = {
            user: [event for event in events if counts[event[2]] >= settings["min_reviews"]]
            for user, events in users.items()
            if len(events) >= settings["min_reviews"]
        }
        filtered = {
            user: events
            for user, events in filtered.items()
            if len(events) >= settings["min_reviews"]
        }
        if filtered == users:
            break
        users = filtered
    item_ids = list(dict.fromkeys(item for events in users.values() for _, _, item in events))
    stats = {
        "users": len(users),
        "items": len(item_ids),
        "interactions": sum(map(len, users.values())),
    }
    if not users or (
        settings["require_paper_counts"]
        and any(stats[key] != expected[key] for key in ("users", "items"))
    ):
        raise ValueError(f"Preference Discerning dataset counts mismatch: {stats}")
    # Amazon_meta deduplicates metadata by ASIN before meta_map, retaining encounter order.
    catalog = set(item_ids)
    meta = {str(row["asin"]): row for row in records(metadata) if str(row["asin"]) in catalog}
    texts = preference_texts(meta.values(), catalog, settings["text_fields"])
    if set(texts) != set(item_ids):
        raise ValueError("Metadata missing for catalog items")
    output.mkdir(parents=True, exist_ok=True)
    (output / "catalog.json").write_text(
        json.dumps({"item_ids": item_ids, "texts": [texts[item] for item in item_ids]})
    )
    counts = {}
    for split in ("train", "validation", "test"):
        counts[split] = 0
        with (output / f"{split}.jsonl").open("w") as stream:
            for user, events in users.items():
                sequence = [item for _, _, item in events][-settings["max_history"] :]
                indices = {
                    "train": range(len(sequence) - 2),
                    "validation": [len(sequence) - 2],
                    "test": [len(sequence) - 1],
                }[split]
                for index in indices:
                    stream.write(
                        json.dumps(
                            {
                                "user_id": user,
                                "history_item_ids": sequence[:index],
                                "target_item_id": sequence[index],
                            }
                        )
                        + "\n"
                    )
                    counts[split] += 1
    manifest = {
        "profile": "tiger_preference_discerning",
        "settings": settings,
        "stats": stats,
        "examples": counts,
        "reviews_sha256": digest(reviews),
        "metadata_sha256": digest(metadata),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


class PreferenceExamples(Dataset):
    """Source fixed context 258, EOS in input and label, no user tokens."""

    def __init__(self, path: Path, item_ids: list[str], sids: torch.Tensor, context_length: int):
        index = {item: row for row, item in enumerate(item_ids)}
        self.tokens = sids + torch.tensor([1, 257, 513, 769])
        self.rows = [
            (tuple(index[item] for item in row["history_item_ids"]), index[row["target_item_id"]])
            for row in records(path)
        ]
        self.context_length = context_length
        if not self.rows:
            raise ValueError(f"Empty examples: {path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        history, target = self.rows[index]
        tokens = self.tokens[list(history)].flatten()
        tokens = torch.cat([tokens[-(self.context_length - 1) :], torch.tensor([1025])])
        tokens = torch.nn.functional.pad(tokens, (0, self.context_length - len(tokens)))
        labels = torch.cat([self.tokens[target], torch.tensor([1025])])
        return tokens, labels, target
