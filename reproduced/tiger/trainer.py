"""TIGER training, checkpoint/resume and native evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from sidrec.experiments.local import save_selected_metrics

from .data import collate, digest, implementation_hashes, load_sids


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    completed: int,
    identity: dict,
    selection: dict | None = None,
    training_state: dict | None = None,
) -> None:
    """Save only at completed optimizer steps/epochs, including the sampler RNG."""
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "completed": completed,
        "identity": identity,
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "selection": selection,
        "training_state": training_state,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore(path: Path | None, model, optimizer, identity: dict) -> int:
    """Resume only matching inputs/configuration; restore RNG after model construction."""
    if path is None:
        return 0
    state = torch.load(path, map_location="cpu", weights_only=True)
    saved_identity = state["identity"]
    if saved_identity != identity:
        # This one recorded package move changed paths/imports, not model semantics.
        # Both complete source fingerprints must match; all input/config guards remain.
        migration = json.loads((Path(__file__).parent.parent / "sources.json").read_text())[
            "tiger"
        ]["layout_migration"]
        old_implementation = saved_identity.get("implementation")
        new_implementation = identity.get("implementation")
        compatible_layout = (
            old_implementation in migration["previous_layouts"]
            and new_implementation == migration["after"]
            and new_implementation == implementation_hashes()
        )
        if (
            not compatible_layout
            or {**saved_identity, "implementation": new_implementation} != identity
        ):
            raise ValueError("Checkpoint input hashes or configuration do not match this run")
    model.load_state_dict(state["model"])
    if optimizer is not None:
        if state["optimizer"] is None:
            raise ValueError(
                "Resume training from decoder.pt, not the selected evaluation checkpoint"
            )
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if state["cuda_rng"]:
            if not torch.cuda.is_available():
                raise ValueError("Exact training resume requires the original CUDA device type")
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["completed"]


def train_preference(
    sid_path: Path,
    data_dir: Path,
    output: Path,
    config: dict,
    device: torch.device,
    report,
    checkpoint: Path | None,
    evaluation_only: bool,
) -> dict:
    """Preference Discerning baseline: shuffled epochs, AdamW/cosine, best NDCG@10."""
    import shutil

    from torch.utils.data import DataLoader
    from transformers import get_scheduler

    from .data import PreferenceExamples
    from .evaluator import evaluate_preference
    from .model import create_preference_model

    item_ids, sids = load_sids(sid_path, 4, 256)
    if (sids[:, -1] < 1).any():
        raise ValueError("Preference SIDs require one-based suffixes; legacy SID cache rejected")
    metadata = json.loads(sid_path.with_suffix(".json").read_text())
    if metadata["profile"] != config["profile"] or metadata["sid_sha256"] != digest(sid_path):
        raise ValueError("SID profile/hash mismatch")
    rq_path = sid_path.parent / "rqvae.pt"
    if digest(rq_path) != metadata["rqvae_checkpoint_sha256"]:
        raise ValueError("RQ checkpoint does not match the supplied SID tokenizer")
    rq_state = torch.load(rq_path, map_location="cpu", weights_only=True)
    codebooks = torch.stack([rq_state["model"][f"codebooks.{i}"] for i in range(3)])
    manifest = json.loads((data_dir / "manifest.json").read_text())
    catalog = json.loads((data_dir / "catalog.json").read_text())
    if (
        manifest["profile"] != config["profile"]
        or manifest["settings"] != config["data"]
        or catalog["item_ids"] != item_ids
    ):
        raise ValueError("Prepared data/catalog does not match this Preference profile")
    model = create_preference_model(config["model"], codebooks).to(device)
    settings = config["training"]
    identity = {
        "stage": "decoder_preference",
        "implementation": implementation_hashes(),
        "config": {
            key: value for key, value in config.items() if key not in ("device", "clearml_project")
        },
        "sid_sha256": digest(sid_path),
        "rqvae_sha256": digest(rq_path),
        "data_hashes": {
            split: digest(data_dir / f"{split}.jsonl") for split in ("train", "validation", "test")
        },
    }
    examples = {
        split: PreferenceExamples(
            data_dir / f"{split}.jsonl", item_ids, sids, config["data"]["context_length"]
        )
        for split in ("train", "validation", "test")
    }
    loader = DataLoader(
        examples["train"], batch_size=settings["batch_size"], shuffle=True, collate_fn=collate
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    scheduler = get_scheduler(
        "cosine",
        optimizer,
        num_warmup_steps=settings["warmup_steps"],
        num_training_steps=config["dataset"]["training_steps"],
    )
    use_amp = settings["use_amp"] and device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    global_step = restore(checkpoint, model, None if evaluation_only else optimizer, identity)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
    selected = state["selection"] if state else None
    epoch_start = state["training_state"]["completed_epochs"] if state else 0
    if state and not evaluation_only:
        scheduler.load_state_dict(state["training_state"]["scheduler"])
        scaler.load_state_dict(state["training_state"]["scaler"])
    selected_path = checkpoint if evaluation_only else output / "best.pt"
    if checkpoint and not evaluation_only:
        shutil.copyfile(checkpoint, selected_path)
    report("model/parameters", sum(p.numel() for p in model.parameters()), global_step)
    model.train()
    # Literal upstream: hf_encoder is non-null even though instruct_tune=False.
    # It sets the random TIGER encoder to eval until evaluate() restores model.train().
    if epoch_start < settings["eval_every_epochs"]:
        model.encoder.eval()
    max_epochs = math.ceil(config["dataset"]["training_steps"] / len(loader))
    completed_epochs = epoch_start
    if not evaluation_only:
        for epoch in range(epoch_start, max_epochs):
            losses = []
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    enabled=use_amp,
                    dtype=torch.bfloat16 if use_bf16 else torch.float16,
                ):
                    loss = model(
                        **{
                            key: value.to(device)
                            for key, value in batch.items()
                            if key != "targets"
                        }
                    ).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite Preference decoder loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                global_step += 1
                losses.append(loss.item())
            completed_epochs = epoch + 1
            report("train/loss", sum(losses) / len(losses), global_step)
            report("train/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            if completed_epochs % settings["eval_every_epochs"] == 0:
                metrics = evaluate_preference(
                    model,
                    examples["validation"],
                    sids,
                    config["evaluation"],
                    device,
                    use_amp,
                    use_bf16,
                )
                for key, value in metrics.items():
                    title = (
                        "diagnostics"
                        if key.startswith("user_weighted_") or key == "invalid_sid_rate"
                        else "validation"
                    )
                    report(f"{title}/{key}", value, global_step)
                if selected is None or metrics["ndcg@10"] > selected["validation"]["ndcg@10"]:
                    selected = {"step": global_step, "epoch": epoch, "validation": metrics}
                    save_checkpoint(
                        selected_path,
                        model,
                        optimizer,
                        global_step,
                        identity,
                        selected,
                        {
                            "completed_epochs": completed_epochs,
                            "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(),
                        },
                    )
            if (
                selected is not None
                and selected["epoch"] + settings["patience_epochs"] < epoch
                and global_step > settings["warmup_steps"]
            ):
                break
    if selected is None:
        raise ValueError("No validation-selected checkpoint; budget must include an evaluation")
    restore(selected_path, model, None, identity)
    metrics = evaluate_preference(
        model, examples["test"], sids, config["evaluation"], device, use_amp, use_bf16
    )
    for key, value in metrics.items():
        title = (
            "diagnostics"
            if key.startswith("user_weighted_") or key == "invalid_sid_rate"
            else "test"
        )
        report(f"{title}/{key}", value, global_step)
    result = {
        "status": "evaluated_not_verified_reproduction",
        "profile": config["profile"],
        "dataset": config["dataset"]["name"],
        "completed_steps": global_step,
        "completed_epochs": completed_epochs,
        "selected_step": selected["step"],
        "validation_metrics": selected["validation"],
        "metrics": metrics,
        "reference_metrics": config["dataset"]["reference_metrics"],
        "original_paper_metrics": config["dataset"]["paper_metrics"],
        "identity": identity,
        "source": config["source"],
        "autocast": "bfloat16" if use_bf16 else "float16" if use_amp else "disabled",
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    save_selected_metrics(
        output,
        selected_path,
        selected["validation"],
        metrics,
        {
            "strategy": "best_validation",
            "metric": "ndcg@10",
            "step": selected["step"],
            "epoch": selected["epoch"] + 1,
        },
    )
    return result
