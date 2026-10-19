"""Materialize independent validation candidates from a small refinement grid."""

from __future__ import annotations

import argparse
import hashlib
from copy import deepcopy
from itertools import product
from pathlib import Path

import yaml

from .profiles import _validate_profile, bind_profile
from .search import set_value

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs/experiments/beauty_refinement.yaml"


def candidate_overrides(settings: dict) -> list[dict]:
    """Accept a Cartesian grid or an explicit list, never both.

    Omit deferred models from the specification instead of exporting an empty search.
    """
    if ("grid" in settings) == ("candidates" in settings):
        raise ValueError("Specify exactly one of grid or candidates")
    if "candidates" in settings:
        candidates = settings["candidates"]
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("candidates must be a nonempty list of override mappings")
    else:
        axes = settings["grid"]
        if not isinstance(axes, dict) or not axes:
            raise ValueError("grid must contain at least one axis")
        for values in axes.values():
            if not isinstance(values, list) or not values:
                raise ValueError("Each grid axis must be a nonempty list")
        candidates = [dict(zip(axes, values)) for values in product(*axes.values())]
    if any(not isinstance(candidate, dict) for candidate in candidates):
        raise ValueError("Each candidate must be an override mapping")
    return candidates


def profiles(specification: dict, model: str) -> list[dict]:
    """Build fresh profiles; never inherit resolved settings from an old checkpoint."""
    settings = specification["models"][model]
    raw = (ROOT / settings["base_profile"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != settings["base_sha256"]:
        raise ValueError("Base profile changed after refinement review")
    base = yaml.safe_load(raw)
    if base["model"] != model or base["dataset"] != specification["dataset"]:
        raise ValueError("Refinement base must match its model and dataset")
    candidates = candidate_overrides(settings)
    for key in ("resolved_native", "source_settings", "search", "phase", "schedule_budget"):
        base.pop(key, None)
    base = bind_profile(base)
    for path, value in settings["fixed_overrides"].items():
        set_value(base, path, value)
    result = []
    identities = set()
    for number, overrides in enumerate(candidates, 1):
        profile = deepcopy(base)
        for path, value in overrides.items():
            set_value(profile, path, value)
        profile.update(
            status="supplementary_validation_candidate",
            recipe=specification.get("recipe", "beauty_refinement_v1"),
            rationale=settings["rationale"],
        )
        profile = bind_profile(profile)
        _validate_profile(profile)
        identity = yaml.safe_dump(profile, sort_keys=True)
        if identity in identities:
            raise ValueError("Duplicate effective candidate after profile binding")
        identities.add(identity)
        profile["search"] = {"candidate": number, "parent": None}
        result.append(profile)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specification", type=Path, default=DEFAULT)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    specification = yaml.safe_load(args.specification.read_text())
    candidates = profiles(specification, args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    for number, profile in enumerate(candidates, 1):
        (args.output / f"candidate-{number:02d}.yaml").write_text(
            yaml.safe_dump(profile, sort_keys=False)
        )


if __name__ == "__main__":
    main()
