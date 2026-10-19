"""Validation-only starting recipes derived from prepared training events.

Plans are separate from native reproduction configs. All four datasets bind to
temporal training, including Yelp business-text features.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from copy import deepcopy
from itertools import groupby
from pathlib import Path
from typing import Iterable

from .data import Event

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/experiments/benchmark_defaults.yaml"


def training_statistics(events: Iterable[Event]) -> dict:
    """Use train only; exact user-length quantiles need only one integer per user."""
    lengths = []
    catalog: set[int] = set()
    repeats = 0
    for _, rows in groupby(events, key=lambda row: row.uid):
        count = 0
        seen = set()
        for row in rows:
            repeats += row.item_id in seen
            seen.add(row.item_id)
            catalog.add(row.item_id)
            count += 1
        lengths.append(count)
    if not lengths:
        raise ValueError("Training events are empty")
    lengths.sort()
    counts = Counter(lengths)
    total = sum(length * count for length, count in counts.items())

    def quantile(q: float) -> int:
        return lengths[max(0, math.ceil(q * len(lengths)) - 1)]

    return {
        "events": total,
        "users": len(lengths),
        "items": len(catalog),
        "next_item_targets": total - len(lengths),
        "history_p50": max(0, quantile(0.5) - 1),
        "history_p90": max(0, quantile(0.9) - 1),
        "history_p95": max(0, quantile(0.95) - 1),
        "history_max": lengths[-1] - 1,
        "within_user_repeat_fraction": repeats / total,
        "dense_transition_windows": {
            str(history): sum(max(0, length - 1 + history - 1) // history for length in lengths)
            for history in (20, 50, 100, 200)
        },
        "all_token_windows": {
            str(history): sum((length + history) // (history + 1) for length in lengths)
            for history in (20, 50, 100, 200)
        },
        "rpg_native_windows": {
            str(history): sum(max(length - history, 1) for length in lengths if length > 1)
            for history in (20, 50, 100, 200)
        },
    }


def load_profiles(path: Path = DEFAULT_CONFIG) -> dict:
    import yaml

    settings = yaml.safe_load(path.read_text())
    if settings.get("version") != 1 or settings.get("selection_metric") != "warm_ndcg@10":
        raise ValueError("Expected benchmark defaults version 1 with validation warm NDCG@10")
    for name, model in settings["models"].items():
        known = set(model["defaults"])
        if set(model.get("priority", [])) - known or set(model.get("candidates", {})) - known:
            raise ValueError(f"Unknown tuning parameter for {name}")
        if any(not values for values in model.get("candidates", {}).values()):
            raise ValueError(f"Empty search candidates for {name}")
        source = Path(__file__).resolve().parents[1] / model["source_config"]
        if not source.is_file():
            raise ValueError(f"Missing initialization source for {name}: {source}")
    for dataset_name, dataset in settings["datasets"].items():
        for name, values in dataset["overrides"].items():
            if name not in settings["models"] or set(values) - set(
                settings["models"][name]["defaults"]
            ):
                raise ValueError(f"Unknown dataset override for {name}")
        dataset["resolved_profiles"] = {}
        for name, relative in dataset.get("profiles", {}).items():
            if name not in settings["models"]:
                raise ValueError(f"Unknown profile model: {name}")
            profile_path = Path(__file__).resolve().parents[1] / relative
            raw = profile_path.read_bytes()
            profile = yaml.safe_load(raw)
            if (profile.get("version"), profile.get("dataset"), profile.get("model")) != (
                1,
                dataset_name,
                name,
            ):
                raise ValueError(f"Profile identity mismatch: {relative}")
            model = settings["models"][name]
            if profile.get("source_config") != model["source_config"]:
                raise ValueError(f"Profile initialization source mismatch: {relative}")
            known = set(model["defaults"])
            if set(profile["parameters"]) - known:
                raise ValueError(f"Unknown profile parameters: {relative}")
            if (
                set(profile.get("tuning", {}).get("priority", [])) - known
                or set(profile.get("tuning", {}).get("candidates", {})) - known
            ):
                raise ValueError(f"Unknown profile tuning parameters: {relative}")
            if profile["max_history"] < 1 or profile["budget"]["effective_passes"] < 1:
                raise ValueError(f"Invalid profile history or budget: {relative}")
            profile = bind_profile(profile)
            _validate_profile(profile)
            dataset["resolved_profiles"][name] = {
                **profile,
                "path": relative,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
    return settings


def bind_profile(profile: dict) -> dict:
    """Bind exposed dataset knobs to their stage once, before planning or training."""
    profile = deepcopy(profile)
    name, params = profile["model"], profile["parameters"]
    if name == "tiger":
        profile["tokenizer"].update(
            learning_rate=params["tokenizer_learning_rate"],
            commitment_weight=params["commitment_weight"],
        )
    elif name == "epic":
        profile["stages"]["backbone"]["learning_rate"] = params["backbone_learning_rate"]
        profile["stages"]["adapter"].update(
            learning_rate=params["learning_rate"], weight_decay=params["weight_decay"]
        )
    elif name == "setrec":
        profile["cf_training"]["dim"] = params["cf_dim"]
        queries = 1 + params["semantic_queries"]
        profile["architecture"]["n_query"] = queries
        profile["batch_layout"]["history_tokens_per_item"] = queries
    return profile


def evaluation_batch_size(profile: dict, runtime: dict) -> int:
    """Keep beam-expanded evaluation memory independent of training accumulation."""
    size = runtime.get(
        "evaluation_batch_size",
        min(profile["parameters"]["global_batch_size"], runtime["micro_batch_cap"]),
    )
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("Evaluation batch size must be a positive integer")
    return size


def optimizer_budget(budget: dict, runtime: dict, batches_per_pass: int) -> dict:
    """One budget conversion shared by executable training and its dry-run plan."""
    if batches_per_pass < 1:
        raise ValueError("Training needs at least one batch")
    if budget["effective_passes"] <= 0 or budget["max_updates"] < 1:
        raise ValueError("Training budget must be positive")
    if not 0 <= runtime["warmup_ratio"] < 1:
        raise ValueError("Warmup ratio must lie in [0, 1)")
    maximum = min(budget["max_updates"], math.ceil(batches_per_pass * budget["effective_passes"]))
    warmup = min(maximum - 1, math.ceil(maximum * runtime["warmup_ratio"]))
    if "warmup_passes" in runtime:
        passes = runtime["warmup_passes"]
        if not isinstance(passes, (int, float)) or not math.isfinite(passes) or passes < 0:
            raise ValueError("warmup_passes must be finite and nonnegative")
        warmup = min(maximum - 1, math.ceil(passes * batches_per_pass))
    validations = runtime.get("validations_per_pass", 1)
    minimum_passes = runtime.get("min_passes_before_stopping", 0)
    if validations < 1 or minimum_passes < 0 or runtime["validation_every_updates"] < 1:
        raise ValueError("Invalid validation frequency or minimum stopping budget")
    return {
        "max_updates": maximum,
        "warmup_updates": warmup,
        "validate_every_updates": min(
            runtime["validation_every_updates"], math.ceil(batches_per_pass / validations)
        ),
        "earliest_stopping_update": min(
            maximum, max(warmup, math.ceil(minimum_passes * batches_per_pass))
        ),
    }


def _validate_profile(profile: dict) -> None:
    """Reject internally contradictory recipes before model construction."""
    name, params = profile["model"], profile["parameters"]
    architecture = profile["architecture"]
    layout = profile["batch_layout"]
    features = profile["features"]
    if features["source"] in {"shared_product_text", "shared_business_text"}:
        from .text_features import ENCODER, REVISION, recipe_for_dataset

        if (
            features["encoder"] != ENCODER
            or features["revision"] != REVISION
            or features["recipe"] != recipe_for_dataset(profile["dataset"])
            or (features["source"] == "shared_business_text") != (profile["dataset"] == "yelp")
            or features["input_dim"] != 768
            or features["max_length"] != 256
            or features["normalize"] is not True
        ):
            raise ValueError("Product-text profiles must use the same pinned feature policy")
    if layout["history_unit"] != "interactions" or layout["history_tokens_per_item"] < 1:
        raise ValueError("Profile histories must count interactions with explicit token expansion")
    if name == "esasrec":
        width, heads = params["dim"], params["heads"]
    elif name in {"rpg", "diffgrm"}:
        width, heads = architecture["n_embd"], architecture["n_head"]
    elif name in {"llada_rec", "epic"}:
        width, heads = architecture["d_model"], architecture["n_heads"]
        if architecture["n_kv_heads"] < 1 or heads % architecture["n_kv_heads"]:
            raise ValueError("Attention heads must divide into KV groups")
    elif name == "maskgr":
        width, heads = architecture["embedding_dim"], architecture["n_heads"]
        if architecture["num_positions"] != params["sid_positions"] + 1:
            raise ValueError("MaskGR needs semantic positions plus its collision suffix")
        expected_tokens = (profile["max_history"] + 1) * architecture["num_positions"]
        if architecture["max_tokens"] != expected_tokens:
            raise ValueError("MaskGR max_tokens must include history and the masked target")
    else:
        # T5 has explicit d_kv and does not require d_model % num_heads == 0.
        width, heads = 1, 1
    if width < 1 or heads < 1 or width % heads:
        raise ValueError("Invalid profile attention dimensions")
    if name == "tiger":
        minimum = profile["max_history"] * layout["history_tokens_per_item"] + 1
        if architecture["n_positions"] < minimum:
            raise ValueError("TIGER context would truncate SID history or EOS")
    if profile["budget"]["max_updates"] < 1 or profile["runtime"]["micro_batch_cap"] < 1:
        raise ValueError("Update budget and microbatch cap must be positive")
    evaluation_batch_size(profile, profile["runtime"])
    if params["global_batch_size"] < 1 or params["learning_rate"] <= 0:
        raise ValueError("Global batch and learning rate must be positive")
    if "beam_size" in params and params["beam_size"] < 20:
        raise ValueError("Common Recall/NDCG@20 requires at least twenty beam candidates")
    if name == "setrec":
        if params["cf_dim"] % profile["cf_training"]["heads"]:
            raise ValueError("SETRec CF width must divide into its attention heads")
        if architecture["n_query"] != 1 + params["semantic_queries"]:
            raise ValueError("SETRec query count differs from its semantic queries")
    tokenizer = profile.get("tokenizer")
    if tokenizer:
        suffix_size = tokenizer.get("collision_suffix_size", params["codebook_size"])
        if "collision_suffix_size" in tokenizer:
            if (
                name not in {"tiger", "maskgr"}
                or profile["dataset"] != "yambda-50m"
                or not isinstance(suffix_size, int)
                or suffix_size < params["codebook_size"]
                or tokenizer["collision_policy"] != "expanded_collision_suffix"
            ):
                raise ValueError(
                    "Expanded collision suffix is an explicit TIGER/MaskGR Yambda variant"
                )
        for source, target in (
            ("sid_positions", "semantic_positions"),
            ("codebook_size", "codebook_size"),
        ):
            if params[source] != tokenizer[target]:
                raise ValueError("Tokenizer and model SID geometry differ")
        if "pca_dim" in params:
            if tokenizer["pca_dim"] != params["pca_dim"]:
                raise ValueError("Tokenizer and model PCA dimensions differ")
            dimension = params["pca_dim"]
            if tokenizer.get("input_projection", "pca") == "none":
                if dimension != 0 or tokenizer.get("whiten", False):
                    raise ValueError("Unprojected OPQ requires pca_dim=0 and whiten=false")
                dimension = tokenizer["input_dim"]
            if dimension < 1 or dimension % params["sid_positions"]:
                raise ValueError("OPQ projection dimension must divide into SID subspaces")
            if tokenizer["subvector_dim"] * params["sid_positions"] != dimension:
                raise ValueError("OPQ subvector dimensions do not match the projection")
        if tokenizer["input_dim"] != profile["features"]["input_dim"]:
            raise ValueError("Tokenizer input dimension differs from shared features")


def _budget_plan(budget: dict, runtime: dict, equivalents_per_pass: int) -> dict:
    resolved = optimizer_budget(budget, runtime, equivalents_per_pass)
    maximum = resolved["max_updates"]
    return {
        "unit": "next_item_target_equivalent_updates",
        "max_updates": maximum,
        "effective_pass_cap": budget["effective_passes"],
        "effective_passes_at_cap": maximum / equivalents_per_pass,
        **resolved,
        "patience_validations": runtime["patience_validations"],
        "requires_native_batch_binding": True,
    }


def make_plan(
    dataset: str,
    model_name: str,
    stats: dict,
    settings: dict,
    *,
    world_size: int | None = None,
    accumulation: int | None = None,
    feature_statistics: dict | None = None,
) -> dict:
    """Resolve a compact starting point without examining validation or test values.

    Budget conversions use next-item-target equivalents, not a claim that dense
    position-wise methods have one target per physical batch row. Their adapters
    must bind the target budget to actual optimizer updates before training.
    """
    if dataset not in settings["datasets"] or model_name not in settings["models"]:
        raise ValueError("Unknown benchmark dataset or model")
    data = settings["datasets"][dataset]
    profile = data.get("resolved_profiles", {}).get(model_name, {})
    profile = bind_profile(profile) if profile else profile
    runtime = {**settings["runtime"], **profile.get("runtime", {})}
    budget = {**data, **profile.get("budget", {})}
    world_size = runtime["world_size"] if world_size is None else world_size
    accumulation = runtime["gradient_accumulation"] if accumulation is None else accumulation
    if world_size < 1:
        raise ValueError("GPU count must be positive")
    if stats["items"] < 2 or stats["next_item_targets"] < 2:
        raise ValueError("Benchmark training requires at least two items and next-item targets")
    model = settings["models"][model_name]
    params = deepcopy(model["defaults"])
    params.update(data["overrides"].get(model_name, {}))
    params.update(profile.get("parameters", {}))
    history = next((n for n in (20, 50, 100, 200) if n >= stats["history_p90"]), 200)
    history = min(profile.get("max_history", history), data["history_cap"])
    layout = deepcopy(profile.get("batch_layout", {}))
    sequence_tokens = (
        history * layout.get("history_tokens_per_item", 1)
        + layout.get("target_tokens", 0)
        + layout.get("encoder_extra_tokens", 0)
    )
    layout.update(max_history_interactions=history, encoder_tokens_excluding_prompt=sequence_tokens)
    global_batch = params["global_batch_size"]
    if accumulation == "auto":
        if global_batch % world_size:
            raise ValueError("Global batch must divide exactly into GPU count and accumulation")
        # Reviewed profiles supply a family-specific cap. Other datasets retain
        # the old history-scaled hint. Neither substitutes for a real memory preflight.
        cap = (
            runtime["micro_batch_cap"]
            if profile
            else max(1, runtime["micro_batch_cap"] * 50 // sequence_tokens)
        )
        per_gpu = global_batch // world_size
        microbatch = max(n for n in range(1, min(cap, per_gpu) + 1) if per_gpu % n == 0)
        accumulation = per_gpu // microbatch
    if accumulation < 1:
        raise ValueError("Accumulation must be positive")
    if global_batch % (world_size * accumulation):
        raise ValueError("Global batch must divide exactly into GPU count and accumulation")
    warnings = []
    if stats["events"] != data["reference_train_events"]:
        warnings.append("Train event count differs from the recorded preprocessing reference")
    if "negatives" in params and not profile:
        params["negatives"] = min(params["negatives"], stats["items"] - 1)
    if "codebook_size" in params:
        # Conservative centroid sample support; collision/usage validation remains necessary.
        supported = 2 ** math.floor(math.log2(max(2, stats["items"] // 40)))
        if not profile:
            params["codebook_size"] = min(params["codebook_size"], supported)
        elif params["codebook_size"] > supported:
            warnings.append("Fixed codebook size has fewer than forty train items per centroid")
        if params["codebook_size"] < 32:
            warnings.append("Very small train catalog: tokenizer quality requires a separate check")
    if "pca_dim" in params and not profile:
        rank = min(params["pca_dim"], stats["items"] - 1)
        positions = params["sid_positions"]
        params["pca_dim"] = (rank // positions) * positions
        if params["pca_dim"] < params["sid_positions"]:
            warnings.append("Too few train items for the configured PCA/OPQ subspaces")
    equivalents_per_pass = math.ceil(stats["next_item_targets"] / global_batch)
    implemented = bool(profile) and dataset in {
        "yambda-50m",
        "amazon-2014-beauty",
        "amazon-2023-video-games",
        "yelp",
    }
    blockers = (
        ["Full-data GPU memory/training preflight has not run"]
        if implemented
        else [f"Temporal training integration pending: {model['integration']}"]
    )
    if profile and params.get("codebook_size", 0) > stats["items"]:
        blockers.append(
            "Train catalog cannot support TIGER 3x256 codebooks"
            if model_name == "tiger"
            else "Train catalog is smaller than the fixed codebook size"
        )
    if profile and params.get("pca_dim", 0) >= stats["items"]:
        blockers.append("Train catalog cannot support the fixed PCA rank")
    if implemented and world_size != 1:
        blockers.append("The temporal trainer supports one process; DDP is not implemented")
    if (
        params.get("pca_dim") == 0
        and profile.get("tokenizer", {}).get("input_projection") != "none"
    ):
        blockers.append("Train catalog is too small for the configured PCA/OPQ positions")
    if model_name != "esasrec":
        if not implemented:
            blockers.append("Shared feature cache and train-only tokenizer identity required")
        if data["feature_policy"] == "audio_fail_if_missing" and (
            feature_statistics is None or feature_statistics.get("missing_train_items", 0)
        ):
            blockers.append(
                "Yambda train-catalog audio coverage must pass the fail-if-missing audit"
            )
    if model_name == "epic" and not implemented:
        blockers.append("Budget must be resolved independently for backbone and adapter stages")
    if implemented and model_name == "setrec":
        blockers.append("Supply the pinned local T5 snapshot with --base-model")
    tokenizer = (
        None
        if model_name in {"esasrec", "setrec"}
        else deepcopy(profile.get("tokenizer", settings["tokenizer_training"]))
    )
    if tokenizer is not None and profile:
        tokenizer.update(
            semantic_positions=params["sid_positions"], codebook_size=params["codebook_size"]
        )
        if "pca_dim" in params:
            dimension = (
                tokenizer["input_dim"]
                if tokenizer.get("input_projection") == "none"
                else params["pca_dim"]
            )
            tokenizer.update(
                pca_dim=params["pca_dim"],
                subvector_dim=dimension // params["sid_positions"],
            )
        if tokenizer["algorithm"] == "grid":
            tokenizer["init_buffer_size"] = min(tokenizer["init_buffer_size"], stats["items"])
            batches_per_epoch = math.ceil(stats["items"] / tokenizer["batch_size"])
            initialization_batches = params["sid_positions"] * (
                math.ceil(tokenizer["init_buffer_size"] / tokenizer["batch_size"]) + 1
            )
            tokenizer["max_epochs"] = max(
                tokenizer["max_epochs"],
                math.ceil((tokenizer["max_updates"] + initialization_batches) / batches_per_epoch),
            )
        if model_name == "tiger" and params["codebook_size"] != 256:
            blockers.append(
                "Preference TIGER binds 3x256 codebooks; reduced vocabulary needs a named implementation variant"
            )
    if model_name != "esasrec" and profile and dataset == "yambda-50m":
        if feature_statistics is None:
            blockers.append(
                "Verify joined train audio dimensions, finite values and coverage before fitting"
            )
        else:
            dimension = feature_statistics["dimension"]
            if dimension != profile["features"]["input_dim"]:
                raise ValueError("Measured audio dimension differs from the reviewed profile")
            if params.get("pca_dim", 0) > dimension:
                raise ValueError("PCA dimension exceeds measured audio width")
            if feature_statistics.get("finite") is False:
                raise ValueError("Measured audio contains non-finite vectors")
            if feature_statistics.get("invalid_train_vectors", 0):
                blockers.append("Every joined audio vector length still requires validation")
            if feature_statistics.get("valid_train_vectors") == 0:
                blockers.append("Audio mean fallback requires known fitting-catalog vectors")
            if model_name in {"tiger", "maskgr"} and feature_statistics.get(
                "missing_train_items", 0
            ) >= profile["tokenizer"].get("collision_suffix_size", params["codebook_size"]):
                blockers.append(
                    "Mean-imputed items exceed configured TIGER/GRID collision suffix capacity"
                )
            if feature_statistics.get("missing_train_items", 0):
                warnings.append(
                    "Missing audio uses the known fitting-catalog mean; SID collision capacity must pass before training"
                )
    if (
        model_name != "esasrec"
        and implemented
        and profile["features"]["source"] in {"shared_product_text", "shared_business_text"}
    ):
        blockers.append("Prepare and supply the pinned shared text cache with --features")
    tuning = profile.get("tuning", {}) if profile else model
    candidates = deepcopy(tuning.get("candidates", {}))
    stages = deepcopy(profile.get("stages", {}))
    for stage in stages.values():
        stage["budget"] = _budget_plan(stage, runtime, equivalents_per_pass)
        if implemented:
            stage["budget"].update(unit="optimizer_updates", requires_native_batch_binding=False)
    microbatch = global_batch // (world_size * accumulation)
    if "negatives" in params:
        layout["sampled_candidate_embedding_bytes_fp32"] = (
            microbatch * history * (params["negatives"] + 1) * params["dim"] * 4
        )
        warnings.append(
            "Dense sampled candidates allocate [microbatch, history, negatives+1, width]; memory estimate excludes gradients and optimizer state"
        )
    if "codebook_size" in params:
        warnings.append("Validate SID collisions, occupancy and quantization error before training")
    bound_budget = _budget_plan(budget, runtime, equivalents_per_pass)
    window_key = {
        "esasrec": "dense_transition_windows",
        "maskgr": "all_token_windows",
        "rpg": "rpg_native_windows",
    }.get(model_name)
    if implemented and (window_key is None or str(history) in stats.get(window_key, {})):
        examples = stats[window_key][str(history)] if window_key else stats["next_item_targets"]
        bound_budget = _budget_plan(budget, runtime, math.ceil(examples / global_batch))
        bound_budget.update(
            unit="optimizer_updates",
            requires_native_batch_binding=False,
            training_examples=examples,
        )
        if model_name == "rpg":
            bound_budget.update(
                supervised_targets_per_pass=stats["next_item_targets"],
                estimated_targets_per_full_batch=global_batch
                * stats["next_item_targets"]
                / examples,
            )
    coupled = implemented and model_name in {"setrec", "epic"}
    if coupled:
        warnings.append(
            "Native coupled loss uses the full batch; microbatch cap applies only to evaluation. GPU memory is unverified"
        )
    return {
        "dataset": dataset,
        "model": model_name,
        "experimental": not model.get("enabled_by_default", True),
        "initialization_source": model["source_config"],
        "dataset_profile": {key: profile[key] for key in ("path", "sha256") if key in profile},
        "architecture": deepcopy(profile.get("architecture", {})),
        "features": deepcopy(profile.get("features", {})),
        "stages": stages,
        "sequence_layout": layout,
        "cf_training": deepcopy(profile.get("cf_training", {})),
        "ready_for_training": False,
        "blockers": blockers,
        "parameter_status": "heuristic_starting_point_not_tuned",
        "train_statistics": stats,
        "parameters": {**params, "max_history": history},
        "runtime": {
            "world_size": world_size,
            "evaluation_batch_size": evaluation_batch_size({"parameters": params}, runtime),
            "gradient_accumulation": accumulation,
            "microbatch_rows_if_one_target_per_row": global_batch // (world_size * accumulation),
            "precision": runtime["precision"],
            "seed": settings["seed"],
            "max_grad_norm": runtime["max_grad_norm"],
            "accumulation_loss_denominator_binding": "native"
            if implemented
            else "pending_native_adapter",
            "native_training_microbatch": global_batch
            if coupled
            else global_batch // (world_size * accumulation),
        },
        "budget": bound_budget,
        "selection": {
            "split": "validation",
            "metric": settings["selection_metric"],
            "test_access": {**settings["search"], **data.get("search", {})}["test_access"],
        },
        "tuning": {
            **settings["search"],
            **data.get("search", {}),
            "execution": "fixed_profile_validation_duration_then_refit"
            if implemented
            else "manual_validation_trials_after_training_integration",
            "priority": tuning.get("priority", []),
            "candidates": candidates,
        },
        "feature_policy": "ids_only" if model_name == "esasrec" else data["feature_policy"],
        "tokenizer_training": tokenizer,
        "warnings": warnings,
    }


def learning_rate_multiplier(step: int, warmup: int, total: int, schedule: str = "linear") -> float:
    """Shared schedule definition; refit preserves its horizon in data passes."""
    if schedule not in {"linear", "cosine"}:
        raise ValueError(f"Unsupported learning-rate schedule: {schedule}")
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(0.0, (total - step) / max(1, total - warmup))
