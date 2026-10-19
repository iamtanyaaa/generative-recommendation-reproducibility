"""Transfer validation-selected pass budgets to fresh train+validation fitting."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path


def selected_passes(directory: Path) -> float:
    report = json.loads((directory / "metrics.json").read_text())
    passes = report["best_effective_passes"]
    if not isinstance(passes, (float, int)) or not math.isfinite(passes) or passes <= 0:
        raise ValueError("Refit requires a finite positive validation-selected pass budget")
    if not report.get("validation"):
        raise ValueError("Refit requires validation selection, not a previous refit")
    metric = report["validation"]["metrics"]["warm"].get("ndcg@10")
    if metric is None or not math.isfinite(metric) or metric <= 0:
        raise ValueError("Refusing automatic refit after zero/nonfinite validation NDCG@10")
    return float(passes)


def schedule_for(directory: Path) -> dict:
    config = json.loads((directory / "config.json").read_text())
    return {
        "effective_passes": config["schedule_updates"] / config["batches_per_pass"],
        "max_updates": 2**63 - 1,
    }


def refit_profile(profile: dict, selection: Path) -> dict:
    """Replay each stage's original schedule through its selected pass fraction.

    Updates scale with the larger fitting dataset. No validation/test metric is
    used to change a refit budget. Native objectives and geometry stay unchanged.
    """
    profile = deepcopy(profile)
    if profile.get("phase") == "refit":
        raise ValueError("Cannot select a new refit budget from a refit checkpoint")
    profile["phase"] = "refit"
    profile["selection_source"] = str(selection)
    profile["schedule_budget"] = schedule_for(selection)
    profile["budget"] = {
        "effective_passes": selected_passes(selection),
        # Preserve passes rather than clipping the expanded dataset's update count.
        "max_updates": 2**63 - 1,
    }
    for section in ("features", "tokenizer"):
        if section in profile:
            profile[section]["fit_scope"] = "train_and_validation_items_only"
    if profile["model"] == "setrec":
        stage = profile["cf_training"]
        stage["schedule_budget"] = schedule_for(selection / "cf")
        stage.update(
            effective_passes=selected_passes(selection / "cf"),
            max_updates=2**63 - 1,
            fit_scope="train_and_validation",
            selection_split=None,
        )
    if profile["model"] == "epic":
        for name, directory in (("backbone", selection / "backbone"), ("adapter", selection)):
            stage = profile["stages"][name]
            stage["schedule_budget"] = schedule_for(directory)
            stage.update(effective_passes=selected_passes(directory), max_updates=2**63 - 1)
    return profile
