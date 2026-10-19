"""Prepare encoder embeddings and fitted SID artifacts for TIGER."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from sidrec.experiments.huggingface import download_model

from .data import digest, implementation_hashes
from .trainer import restore, save_checkpoint


def embed(
    catalog_path: Path, encoder_path: Path | None, output: Path, config: dict, device: str
) -> Path:
    """Encode with a downloaded pinned Sentence-T5 or an explicit local artifact."""
    from sentence_transformers import SentenceTransformer

    catalog = json.loads(catalog_path.read_text())
    settings = config["semantics"]
    local_override = encoder_path is not None
    if encoder_path is None:
        encoder_path = download_model(settings["encoder"], settings["revision"])
    model = SentenceTransformer(str(encoder_path), device=device, local_files_only=True).float()
    model.max_seq_length = settings["max_length"]
    vectors = model.encode(
        catalog["texts"],
        batch_size=settings["batch_size"],
        normalize_embeddings=settings["normalize"],
        convert_to_numpy=True,
    ).astype(np.float32)
    if vectors.shape != (len(catalog["item_ids"]), config["rqvae"]["input_dim"]):
        raise ValueError("Encoder dimension does not match RQ-VAE input")
    path = output / "embeddings.npz"
    np.savez(path, item_ids=np.asarray(catalog["item_ids"]), embeddings=vectors)
    metadata = {
        "settings": settings,
        "compute_dtype": "float32",
        "storage_dtype": str(vectors.dtype),
        "source": "local_override" if local_override else "pinned_hub_snapshot",
        "catalog_sha256": digest(catalog_path),
        "artifact_sha256": digest(path),
        "encoder_files": {
            p.relative_to(encoder_path).as_posix(): digest(p)
            for p in sorted(encoder_path.rglob("*"))
            if p.is_file() and p.relative_to(encoder_path).parts[:2] != (".cache", "huggingface")
        },
    }
    (output / "embeddings.json").write_text(json.dumps(metadata, indent=2))
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return path


def build_preference_sids(
    path: Path,
    output: Path,
    config: dict,
    device: torch.device,
    report,
    checkpoint: Path | None = None,
) -> Path:
    """FP32 source RQ training; full-catalog StandardScaler, 95:5 holdout, final epoch."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    from .tokenizer import PreferenceRQVAE, preference_catalog_codes

    with np.load(path, allow_pickle=False) as artifact:
        ids, values = artifact["item_ids"], artifact["embeddings"]
    if (
        values.dtype != np.float32
        or values.shape != (len(ids), config["rqvae"]["input_dim"])
        or not np.isfinite(values).all()
        or len(set(ids.tolist())) != len(ids)
    ):
        raise ValueError("Fresh finite FP32 embeddings and unique item IDs required")
    scaler = StandardScaler()
    values = scaler.fit_transform(values)
    embeddings = torch.from_numpy(values).to(device)
    model = PreferenceRQVAE(**config["rqvae"]).to(device)
    settings = config["rqvae_training"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    identity = {
        "stage": "rqvae_preference",
        "config": config,
        "implementation": implementation_hashes(),
        "embedding_sha256": digest(path),
    }
    start = restore(checkpoint, model, optimizer, identity)
    if checkpoint is None:
        model.initialize(embeddings, config["seed"])
    if start > settings["epochs"]:
        raise ValueError("RQ checkpoint exceeds configured epochs")
    train_ids, val_ids = train_test_split(np.arange(len(ids)), test_size=0.05, random_state=42)
    loaders = {
        "train": DataLoader(
            TensorDataset(embeddings[train_ids]), batch_size=settings["batch_size"], shuffle=True
        ),
        "validation": DataLoader(
            TensorDataset(embeddings[val_ids]), batch_size=settings["batch_size"], shuffle=False
        ),
    }
    for epoch in range(start, settings["epochs"]):
        model.train()
        total = 0.0
        for (batch,) in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = model(batch)["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite Preference RQ-VAE loss")
            loss.backward()
            optimizer.step()
            total += loss.item()
        if (epoch + 1) % settings["checkpoint_every"] == 0 or epoch + 1 == settings["epochs"]:
            report("rqvae/train_loss", total / len(loaders["train"]), epoch + 1)
            # Source validates without model.eval(), so dropout stays active.
            with torch.no_grad():
                losses = [model(batch)["loss"].item() for (batch,) in loaders["validation"]]
            report("rqvae/validation_loss", sum(losses) / len(losses), epoch + 1)
            save_checkpoint(output / "rqvae.pt", model, optimizer, epoch + 1, identity)
    if start == settings["epochs"]:
        # Keep a self-contained model artifact beside the new SID file.
        save_checkpoint(output / "rqvae.pt", model, optimizer, start, identity)
    codes = preference_catalog_codes(model, embeddings)
    sid_path = output / "sids.npz"
    np.savez(
        sid_path,
        item_ids=ids,
        sids=codes.numpy(),
        standardizer_mean=scaler.mean_,
        standardizer_scale=scaler.scale_,
    )
    usage = [len(codes[:, level].unique()) / 256 for level in range(3)]
    metadata = {
        "profile": config["profile"],
        "embedding_sha256": digest(path),
        "rqvae_checkpoint_sha256": digest(output / "rqvae.pt"),
        "sid_sha256": digest(sid_path),
        "codebook_usage": usage,
        "maximum_collision_suffix": codes[:, -1].max().item(),
        "colliding_items": len(ids) - len(codes[:, :-1].unique(dim=0)),
        "suffix_base": 1,
        "offsets": [1, 257, 513, 769],
    }
    (output / "sids.json").write_text(json.dumps(metadata, indent=2))
    for level, value in enumerate(usage):
        report(f"rqvae/usage_level_{level + 1}", value, settings["epochs"])
    return sid_path
