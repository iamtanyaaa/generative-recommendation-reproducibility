"""Explicit preparation stages before recommendation training."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch


def prepare_setrec(
    profile,
    data,
    output: Path,
    runtime,
    seed,
    device,
    *,
    fit_splits=("train",),
    feature_cache=None,
    select=True,
    cache=None,
):
    """Train fresh CF on train events; select it on common temporal validation."""
    from .adapters.esasrec import ESASAdapter
    from .features import prepare_features
    from .profiles import load_profiles
    from .trainer import fit, seed_everything
    from .training_data import TrainingData

    cf = profile["cf_training"]
    recipe = deepcopy(
        load_profiles()["datasets"][profile["dataset"]]["resolved_profiles"]["esasrec"]
    )
    for key in recipe["parameters"]:
        if key in cf:
            recipe["parameters"][key] = cf[key]
    recipe["max_history"] = cf["max_history"]
    recipe["budget"] = {key: cf[key] for key in ("effective_passes", "max_updates")}
    if "schedule_budget" in cf:
        recipe["schedule_budget"] = cf["schedule_budget"]
    from .cache import stage_reports

    cache_recipe = {"profile": recipe, "runtime": runtime, "cf_micro_batch": cf["micro_batch_cap"]}
    prepared = cache.load("cf", cache_recipe, output) if cache else None
    if prepared is not None:
        return prepared["cf"], prepared["audio"]
    training = TrainingData(data, cf["max_history"], dense=True, fit_splits=fit_splits)
    seed_everything(seed)
    adapter = ESASAdapter(recipe, training, device)
    adapter.report_stage = "cf"
    fit(
        adapter,
        data,
        output / "cf",
        {**runtime, "micro_batch_cap": cf["micro_batch_cap"]},
        seed,
        test=False,
        select=select,
    )
    features = adapter.model.item_embedding.weight[1:].detach().cpu().clone()
    del adapter
    vectors, _ = prepare_features(
        profile,
        data,
        output,
        fit_splits=fit_splits,
        cache=feature_cache,
    )
    audio = torch.tensor(np.asarray(vectors), dtype=torch.float32)
    if cache:
        cache.save(
            "cf",
            cache_recipe,
            {"cf": features, "audio": audio},
            output,
            stage_reports("cf") + ["feature_audit.json"],
        )
    return features, audio


def prepare_epic(
    profile,
    training,
    data,
    output,
    runtime,
    seed,
    device,
    codes,
    identity,
    *,
    select=True,
    cache=None,
):
    """Fit or restore the backbone, then construct a fresh EPIC adapter stage."""
    from sidrec.data.sources import checksum, manifest_path

    from .adapters.epic import EPICAdapter
    from .trainer import fit, seed_everything

    backbone_profile = deepcopy(profile)
    stage = profile["stages"]["backbone"]
    backbone_profile["parameters"].update(
        learning_rate=stage["learning_rate"], weight_decay=stage["weight_decay"]
    )
    if "schedule_budget" in stage:
        backbone_profile["schedule_budget"] = stage["schedule_budget"]
    backbone_profile["budget"] = {key: stage[key] for key in ("effective_passes", "max_updates")}
    backbone = EPICAdapter(backbone_profile, training, device, codes, stage="backbone")
    from reproduced.epic.model import EPICConfig

    from .cache import stage_reports

    backbone_recipe = {
        "tokenizer": profile["tokenizer"],
        "history": profile["max_history"],
        "stage": stage,
        "runtime": runtime,
        "source": profile["source_settings"],
        "architecture": {
            key: value
            for key, value in profile["architecture"].items()
            if key not in EPICConfig.__dataclass_fields__ and key != "adapter_hidden_dim"
        },
        "generation": {
            key: profile["parameters"][key]
            for key in (
                "beam_size",
                "generation_steps",
                "codebook_size",
                "global_batch_size",
            )
        },
    }
    prepared = cache.load("backbone", backbone_recipe, output) if cache else None
    if prepared is None:
        backbone.manifest_sha256 = checksum(manifest_path(data))
        backbone.data_sha256 = identity
        fit(
            backbone,
            data,
            output / "backbone",
            runtime,
            seed,
            test=False,
            select=select,
        )
        if cache:
            cache.save(
                "backbone",
                backbone_recipe,
                {"model": {key: value.cpu() for key, value in backbone.model.state_dict().items()}},
                output,
                stage_reports("backbone"),
            )
    else:
        backbone.model.load_state_dict(prepared["model"])
    seed_everything(seed)
    adapter = EPICAdapter(profile, training, device, codes, backbone=backbone.backbone)
    adapter.profile = deepcopy(profile)
    stage = profile["stages"]["adapter"]
    if "schedule_budget" in stage:
        adapter.profile["schedule_budget"] = stage["schedule_budget"]
    adapter.profile["budget"] = {key: stage[key] for key in ("effective_passes", "max_updates")}
    adapter.profile["parameters"].update(
        learning_rate=stage["learning_rate"], weight_decay=stage["weight_decay"]
    )
    return adapter
