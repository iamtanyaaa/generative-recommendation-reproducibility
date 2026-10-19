"""Temporal checkpoint selection around model-specific objectives and decoding."""

from __future__ import annotations

import json
import math
import os
import random
import signal
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .adapters.esasrec import ESASAdapter
from .adapters.interface import ModelAdapter
from .data import query_stream
from .evaluator import evaluate
from .training_data import RPGTrainingData, TrainingData


def score(adapter: ModelAdapter, root: Path, split: str, batch_size: int, *, on_user=None) -> dict:
    """Use the same fixed-window evaluator for validation selection and final test."""
    adapter.model.eval()
    adapter.prepare_evaluation()
    queries = query_stream(root, split, adapter.data.history)

    def predictions():
        with torch.inference_mode():
            while rows := list(islice(queries, batch_size)):
                histories = adapter.data.histories([row.history for row in rows], adapter.device)
                active = histories.ne(0).any(dim=1)
                ranked = [[-1] * 20 for _ in rows]
                if active.any():
                    values = adapter.recommend(
                        [rows[index].history for index in active.nonzero().flatten().tolist()],
                        20,
                    )
                    if len(values) != int(active.sum()):
                        raise ValueError(
                            "Decoder returned a different number of users than requested"
                        )
                    for index, items in zip(active.nonzero().flatten().tolist(), values):
                        ranked[index] = items
                yield from ((query.uid, items) for query, items in zip(rows, ranked))

    devices = [torch.cuda.current_device()] if adapter.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(2024)
        return evaluate(
            query_stream(root, split, adapter.data.history),
            predictions(),
            set(map(int, adapter.data.catalog)),
            on_user=on_user,
        )


def popularity_validation(data: TrainingData, root: Path) -> dict:
    """Train-event frequency only; identical catalog, histories and warm denominators."""
    counts = np.bincount(data.items, minlength=len(data.catalog) + 1)[1:]
    order = np.lexsort((data.catalog, -counts))[:20]
    ranked = data.catalog[order].tolist()
    queries = query_stream(root, "validation", data.history)
    catalog = set(map(int, data.catalog))
    predictions = (
        (query.uid, ranked if any(item in catalog for item in query.history) else [-1] * 20)
        for query in query_stream(root, "validation", data.history)
    )
    return evaluate(queries, predictions, catalog)


def fit(
    adapter: ModelAdapter,
    root: Path,
    output: Path,
    runtime: dict,
    seed: int,
    *,
    test: bool = False,
    select: bool = True,
) -> dict:
    """FP32, one process, exact native denominators across accumulated microbatches.

    Dense training budgets count actual windows, not hypothetical prefix updates.
    Test scoring is opt-in; budget-selection runs use validation only.
    """
    from .checkpoint import (
        TrainingPaused,
        atomic_save,
        random_state,
        require_same_config,
        restore_random_state,
        trim_log,
    )

    resume_path = output / "resume.pt"
    resumed = (
        torch.load(resume_path, map_location="cpu", weights_only=True)
        if resume_path.exists()
        else None
    )
    completed_path = output / "metrics.json"
    if (
        not resumed
        and not completed_path.exists()
        and any((output / name).exists() for name in ("best.pt", "final.pt"))
    ):
        raise FileExistsError(f"Weights alone cannot resume training: {output}")
    # Preparation and model construction must not shift training corruption/dropout RNG.
    seed_everything(seed)
    params = adapter.profile["parameters"]
    batch_size = params["global_batch_size"]
    micro = min(batch_size, runtime["micro_batch_cap"])
    from .profiles import evaluation_batch_size

    evaluation_batch = evaluation_batch_size(adapter.profile, runtime)
    training_micro = batch_size if adapter.full_batch_objective else micro
    loader = DataLoader(
        adapter.data,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
    )
    from .profiles import optimizer_budget

    resolved_budget = optimizer_budget(adapter.profile["budget"], runtime, len(loader))
    total = resolved_budget["max_updates"]
    warmup = resolved_budget["warmup_updates"]
    interval = resolved_budget["validate_every_updates"]
    earliest_stop = resolved_budget["earliest_stopping_update"]
    schedule_budget = optimizer_budget(
        adapter.profile.get("schedule_budget", adapter.profile["budget"]), runtime, len(loader)
    )
    schedule_total = schedule_budget["max_updates"]
    warmup = schedule_budget["warmup_updates"]
    optimizer = adapter.configure_optimizer()

    from .profiles import learning_rate_multiplier

    schedule = runtime.get("lr_schedule", "linear")
    learning_rate_multiplier(0, warmup, schedule_total, schedule)

    def multiplier(step):
        return learning_rate_multiplier(step, warmup, schedule_total, schedule)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    best, stalled, update, best_update = -math.inf, 0, 0, 0
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "profile": adapter.profile,
        "runtime": runtime,
        "seed": seed,
        "protocol": "fixed_window_train_catalog_v1" if select else "fixed_window_refit_catalog_v1",
        "phase": "select" if select else "refit",
        "fit_splits": list(adapter.data.fit_splits),
        "schedule_updates": schedule_total,
        "cold_history": "preserve_positions_as_padding",
        "training_windows": (
            "rpg_initial_dense_then_sliding_last_target"
            if getattr(adapter.data, "native_rpg", False)
            else "disjoint_tokens"
            if adapter.data.all_tokens
            else "dense_disjoint_transitions"
            if adapter.data.dense
            else "prefix"
        ),
        "examples": len(adapter.data),
        "transitions": adapter.data.transitions,
        "planned_updates": total,
        "warmup_updates": warmup,
        "validation_interval": interval,
        "batches_per_pass": len(loader),
        "earliest_stopping_update": earliest_stop,
        "manifest_sha256": getattr(adapter, "manifest_sha256", None),
        "training_micro_batch": training_micro,
        "scheduler": f"linear_warmup_{schedule}_decay",
        "environment": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "device_type": torch.device(adapter.device).type,
        },
        "optimizer": {
            key: value for key, value in optimizer.param_groups[0].items() if key != "params"
        },
        "data_sha256": getattr(adapter, "data_sha256", {}),
        "sid_catalog": getattr(adapter, "sid_audit", None),
        "stage": getattr(adapter, "report_stage", getattr(adapter, "stage", "model")),
    }
    if completed_path.exists():
        from sidrec.data.sources import checksum

        previous = json.loads((output / "config.json").read_text())
        require_same_config(config, previous)
        result = json.loads(completed_path.read_text())
        checkpoint = output / ("best.pt" if select else "final.pt")
        if (
            checksum(checkpoint) != result["checkpoint_sha256"]
            or (result["test"] is not None) != test
        ):
            raise ValueError("Completed stage does not match its checkpoint/evaluation request")
        adapter.model.load_state_dict(
            torch.load(checkpoint, map_location=adapter.device, weights_only=True)["model"]
        )
        return result
    if resumed:
        require_same_config(config, resumed["config"])
        if resumed.get("version") != 1 or not torch.equal(
            resumed["catalog"], torch.from_numpy(adapter.data.catalog.copy())
        ):
            raise ValueError("Unsupported resume snapshot or changed catalog")
        adapter.model.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        best, stalled, update, best_update = (
            resumed[key] for key in ("best", "stalled", "update", "best_update")
        )
        if resumed["best_checkpoint"] is not None:
            atomic_save(resumed["best_checkpoint"], output / "best.pt")
        trim_log(output / "metrics.jsonl", update, resumed["pending_validation"])
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    reference = popularity_validation(adapter.data, root) if select else None
    if select and not reference["counts"]["scored_users"]["warm"]:
        raise ValueError("Validation has no users with history and targets in the train catalog")
    epoch_state = resumed["epoch_state"] if resumed else loader.generator.get_state()
    loader.generator.set_state(epoch_state)
    iterator = iter(loader)
    consumed = resumed["consumed_batches"] if resumed else 0
    for _ in range(consumed):
        next(iterator)
    if resumed:
        restore_random_state(resumed["rng"])
    interrupted = False
    last_snapshot = time.monotonic()
    snapshot_seconds = float(os.environ.get("BENCHMARK_CHECKPOINT_SECONDS", "900"))

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous_handler = signal.signal(signal.SIGTERM, request_stop)

    def snapshot(row, pending=False):
        nonlocal last_snapshot
        best_path = output / "best.pt"
        atomic_save(
            {
                "version": 1,
                "model": adapter.model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config": config,
                "catalog": torch.from_numpy(adapter.data.catalog.copy()),
                "assets": getattr(adapter, "assets", {}),
                "rng": random_state(),
                "epoch_state": epoch_state,
                "consumed_batches": consumed,
                "best": best,
                "stalled": stalled,
                "update": update,
                "best_update": best_update,
                "pending_validation": pending,
                "row": row,
                "best_checkpoint": torch.load(best_path, map_location="cpu", weights_only=True)
                if best_path.exists()
                else None,
            },
            resume_path,
        )
        last_snapshot = time.monotonic()
        print(
            json.dumps(
                {"resume_checkpoint": str(resume_path), "stage": config["stage"], "update": update}
            ),
            flush=True,
        )

    def validate(row):
        nonlocal best, best_update, stalled
        validation = score(adapter, root, "validation", evaluation_batch)
        value = validation["metrics"]["warm"].get("ndcg@10")
        if value is None or not math.isfinite(value):
            raise ValueError("Validation has no finite warm NDCG@10")
        row["validation"] = validation
        if value > best:
            best, best_update, stalled = value, update, 0
            atomic_save(
                {
                    "model": adapter.model.state_dict(),
                    "catalog": torch.from_numpy(adapter.data.catalog.copy()),
                    "config": config,
                    "update": update,
                    "validation": validation,
                    "assets": getattr(adapter, "assets", {}),
                },
                output / "best.pt",
            )
        else:
            stalled = stalled + 1 if update >= earliest_stop else 0

    try:
        with (output / "metrics.jsonl").open("a" if resumed else "w", buffering=1) as log:
            initial = {"update": 0, "stage": config["stage"], "popularity_validation": reference}
            if not resumed:
                log.write(json.dumps(initial) + "\n")
                print(json.dumps(initial), flush=True)
            elif resumed["pending_validation"]:
                row = resumed["row"]
                validate(row)
                log.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
                snapshot(row)
            while update < total and not (
                select and update >= earliest_stop and stalled >= runtime["patience_validations"]
            ):
                try:
                    rows = next(iterator)
                except StopIteration:
                    epoch_state = loader.generator.get_state()
                    consumed = 0
                    iterator = iter(loader)
                    rows = next(iterator)
                consumed += 1
                adapter.model.train()
                optimizer.zero_grad(set_to_none=True)
                result = adapter.backward_batch(rows, micro, update, schedule_total)
                if result is None:
                    # Native masking may consume a batch without selecting any targets.
                    continue
                numerator, denominator = result.loss_sum, result.weight
                norm = torch.nn.utils.clip_grad_norm_(
                    adapter.model.parameters(), runtime["max_grad_norm"], error_if_nonfinite=True
                )
                used_learning_rate = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                update += 1
                row = {
                    "update": update,
                    "effective_passes": update / len(loader),
                    "stage": config["stage"],
                    "loss": numerator / denominator,
                    "learning_rate": used_learning_rate,
                    "gradient_norm": float(norm),
                }
                if select and (update % interval == 0 or update == total):
                    snapshot(row, pending=True)
                    validate(row)
                log.write(json.dumps(row) + "\n")
                if "validation" in row or update == 1 or update % 100 == 0:
                    print(json.dumps(row), flush=True)
                interrupted = interrupted or time.time() >= float(
                    os.environ.get("BENCHMARK_DEADLINE_UNIX", "inf")
                )
                if (
                    "validation" in row
                    or update == total
                    or interrupted
                    or time.monotonic() - last_snapshot >= snapshot_seconds
                ):
                    snapshot(row)
                if interrupted:
                    raise TrainingPaused("Training stopped at a saved optimizer step")
                if (
                    select
                    and update >= earliest_stop
                    and stalled >= runtime["patience_validations"]
                ):
                    break
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    checkpoint = output / ("best.pt" if select else "final.pt")
    if not select:
        best_update = update
        torch.save(
            {
                "model": adapter.model.state_dict(),
                "catalog": torch.from_numpy(adapter.data.catalog.copy()),
                "config": config,
                "update": update,
                "validation": None,
                "assets": getattr(adapter, "assets", {}),
            },
            checkpoint,
        )
    saved = torch.load(checkpoint, map_location=adapter.device, weights_only=True)
    adapter.model.load_state_dict(saved["model"])
    from sidrec.data.sources import checksum

    result = {
        "popularity_validation": reference,
        "best_update": best_update,
        "best_effective_passes": best_update / len(loader),
        "executed_effective_passes": update / len(loader),
        "stopping_reason": "fixed_refit_budget"
        if not select
        else ("budget_exhausted" if update == total else "early_stopping"),
        "best_at_budget_end": best_update == total,
        "updates": update,
        "validation": saved["validation"],
        "test": score(adapter, root, "test", evaluation_batch) if test else None,
        "checkpoint_sha256": checksum(checkpoint),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    resume_path.unlink(missing_ok=True)
    return result


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def training_main(arguments: list[str]) -> None:
    """Consume a mounted prepared directory; never download or reprocess its source."""
    import argparse
    import os

    import yaml

    from .profiles import DEFAULT_CONFIG, _validate_profile, bind_profile, load_profiles

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "refit", "score-checkpoint"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=(
            "esasrec",
            "llada_rec",
            "tiger",
            "rpg",
            "diffgrm",
            "maskgr",
            "setrec",
            "epic",
        ),
    )
    parser.add_argument("--base-model", type=Path, help="Local pinned T5 snapshot for SETRec")
    parser.add_argument("--features", type=Path, help="Frozen dataset-specific text cache")
    parser.add_argument("--profile", type=Path)
    parser.add_argument(
        "--preparation-cache", type=Path, help="Verified phase-specific search cache"
    )
    parser.add_argument(
        "--previous-preparation",
        type=Path,
        help="Explicitly reuse verified stages from a prior search",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--resume-from", type=Path, help="Interrupted stage directory with optimizer snapshots"
    )
    parser.add_argument(
        "--rq1",
        action="store_true",
        help="Compare test targets and export rankings; final refit only",
    )
    parser.add_argument(
        "--reference-metrics",
        type=Path,
        help="Verify the original refit's checkpoint hash/test report",
    )
    parser.add_argument("--selection-dir", type=Path)
    parser.add_argument(
        "--refit", action="store_true", help="Fresh train+validation refit, then test"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args(arguments)
    if args.rq1 and (args.command != "score-checkpoint" or args.split != "test"):
        parser.error("--rq1 requires score-checkpoint --split test")
    if args.reference_metrics and not args.rq1:
        parser.error("--reference-metrics requires --rq1")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Temporal trainer currently supports one process; do not use torchrun")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    data, output = args.data.resolve(), args.output.resolve()
    checkout = Path(__file__).resolve().parents[1]
    if output.exists() or output.is_relative_to(checkout) or output.is_relative_to(data):
        parser.error("Use a new output outside the checkout and prepared inputs")
    if args.preparation_cache:
        cache_root = args.preparation_cache.resolve()
        if cache_root.is_relative_to(checkout) or cache_root.is_relative_to(data):
            parser.error("Preparation cache must be outside the checkout and prepared inputs")
    if args.resume_from:
        import shutil

        if args.command == "score-checkpoint" or not args.resume_from.is_dir():
            parser.error("Resume requires an existing training directory")
        shutil.copytree(args.resume_from, output)
    if args.command == "train" and (args.checkpoint or not args.model):
        parser.error("train requires --model and does not accept --checkpoint")
    if args.command == "score-checkpoint" and (not args.checkpoint or args.profile or args.model):
        parser.error("score-checkpoint requires only --checkpoint, without --model/--profile")
    if args.refit and args.command != "train":
        parser.error("--refit belongs to train")
    if args.command == "refit" and (
        not args.selection_dir or args.model or args.profile or args.checkpoint
    ):
        parser.error("refit requires --selection-dir, without model/profile/checkpoint")
    from sidrec.data.artifacts import validate_artifact
    from sidrec.data.sources import checksum, manifest_path

    manifest = validate_artifact(data)
    from .data import split_path

    identity = {
        f"{split}.parquet": checksum(split_path(data, split))
        for split in ("train", "validation", "test")
    }
    identity["item_mapping.parquet"] = checksum(data / "item_mapping.parquet")
    if args.command == "train":
        tuning = load_profiles(DEFAULT_CONFIG)
        profile = (
            yaml.safe_load(args.profile.read_text())
            if args.profile
            else tuning["datasets"][manifest["dataset"]]["resolved_profiles"][args.model]
        )
        if profile["model"] != args.model or profile["dataset"] != manifest["dataset"]:
            parser.error("Profile model/dataset identity does not match inputs")
        profile = bind_profile(profile)
        _validate_profile(profile)
        profile["adapter_revision"] = 3
        if args.model not in {"esasrec", "setrec", "epic", "maskgr"}:
            from .native import native_config

            # A new training run resolves editable settings afresh. Frozen
            # native settings belong only to checkpoint scoring/refitting.
            profile.pop("resolved_native", None)
            profile["resolved_native"] = native_config(profile)
        elif args.model in {"epic", "maskgr"}:
            profile["source_settings"] = yaml.safe_load(
                (checkout / profile["source_config"]).read_text()
            )
        runtime = {**tuning["runtime"], **profile["runtime"]}
        seed = tuning["seed"]
        saved = None
    else:
        checkpoint = args.selection_dir / "best.pt" if args.command == "refit" else args.checkpoint
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if args.rq1:
            from .rq1 import validate_checkpoint

            validate_checkpoint(saved)
        profile, runtime, seed = (saved["config"][key] for key in ("profile", "runtime", "seed"))
        if profile["model"] in {"rpg", "diffgrm", "tiger", "setrec"} and (
            profile.get("adapter_revision", 1) < 2
        ):
            parser.error(
                "Checkpoint uses a superseded temporal adapter: use its original job code for scoring. "
                "Corrected native bindings require fresh validation selection and refit; "
                "old reports remain valid only for their recorded adapter."
            )
        if saved["config"].get("manifest_sha256") != checksum(manifest_path(data)):
            parser.error("Checkpoint belongs to a different prepared dataset manifest")
        if saved["config"].get("data_sha256") != identity:
            parser.error("Prepared split or item mapping bytes differ from training")
    if args.command == "refit":
        from .refit import refit_profile

        profile = refit_profile(profile, args.selection_dir)
        saved = None
    select = args.command != "refit"
    fit_splits = (
        ("train", "validation") if (not select or profile.get("phase") == "refit") else ("train",)
    )
    if runtime["precision"] != "float32":
        parser.error("Only explicit FP32 temporal training is supported")
    if runtime["world_size"] != 1 or runtime["gradient_accumulation"] != "auto":
        parser.error("Use one process and automatic accumulation through micro_batch_cap")
    seed_everything(seed)
    if profile["model"] == "rpg":
        training = RPGTrainingData(data, profile["max_history"], fit_splits=fit_splits)
    elif profile["model"] == "diffgrm":
        from .adapters.diffgrm import DiffGRMTrainingData
        from .native import native_config

        training = DiffGRMTrainingData(
            data,
            profile["max_history"],
            min_history=native_config(profile)["min_hist_len"],
            fit_splits=fit_splits,
        )
    else:
        training = TrainingData(
            data,
            profile["max_history"],
            dense=profile["model"] in {"esasrec", "maskgr"},
            all_tokens=profile["model"] == "maskgr",
            include_first=profile["model"] in {"tiger", "setrec"},
            fit_splits=fit_splits,
        )
    if saved is None and profile["features"]["source"] in {
        "shared_product_text",
        "shared_business_text",
    }:
        if args.features is None:
            parser.error("Text training requires --features from prepare-features")
        from .text_features import read as read_features

        _, feature_report = read_features(
            data, args.features, training.catalog, profile["features"]
        )
        expected = profile.get("feature_cache_sha256")
        if expected and expected != feature_report["cache_manifest_sha256"]:
            parser.error("Refit feature cache differs from validation selection")
        profile["feature_cache_sha256"] = feature_report["cache_manifest_sha256"]
    if saved is not None and not np.array_equal(saved["catalog"].numpy(), training.catalog):
        parser.error("Checkpoint train catalog differs from mounted data")
    cache = None
    if args.preparation_cache and saved is None:
        from .cache import PreparationCache, source_identity

        cache = PreparationCache(
            cache_root,
            {
                "model": profile["model"],
                "dataset": profile["dataset"],
                "data": identity,
                "manifest": checksum(manifest_path(data)),
                "catalog": training.catalog.tolist(),
                "fit_splits": fit_splits,
                "features": profile["features"],
                "feature_cache": profile.get("feature_cache_sha256"),
                "audio_metadata": checksum(data / "item_metadata.parquet")
                if profile["features"]["source"] == "shared_author_audio_vectors"
                else None,
                "seed": seed,
                "runtime": {
                    "device": args.device,
                    "torch": str(torch.__version__),
                    "numpy": np.__version__,
                    "cuda": torch.version.cuda,
                },
                "source": source_identity(checkout),
            },
            previous=args.previous_preparation,
        )
    continuing = args.resume_from is not None and (output / "resume.pt").is_file()
    if continuing:
        saved = torch.load(output / "resume.pt", map_location="cpu", weights_only=True)
        if saved["config"].get("data_sha256") != identity or not np.array_equal(
            saved["catalog"].numpy(), training.catalog
        ):
            parser.error("Resume snapshot data/catalog differs from mounted inputs")
    if profile["model"] == "setrec":
        from .adapters.setrec import SETAdapter
        from .preparation import prepare_setrec

        if not args.base_model or not args.base_model.is_dir():
            parser.error("SETRec requires --base-model pointing to a local pinned T5 snapshot")
        snapshot = {
            str(path.relative_to(args.base_model)): checksum(path)
            for path in sorted(args.base_model.rglob("*"))
            if path.is_file() and ".git" not in path.parts
        }
        if saved is not None and saved["assets"].get("base_model_sha256") != snapshot:
            parser.error("SETRec base-model snapshot differs from training")
        if saved is None:
            output.mkdir(parents=True, exist_ok=bool(args.resume_from))
            cf, audio = prepare_setrec(
                profile,
                data,
                output,
                runtime,
                seed,
                args.device,
                fit_splits=fit_splits,
                feature_cache=args.features,
                select=select,
                cache=cache,
            )
        else:
            cf, audio = saved["assets"]["cf"], saved["assets"]["audio"]
        seed_everything(seed)
        adapter = SETAdapter(profile, training, args.device, cf, audio, args.base_model)
        adapter.assets["base_model_sha256"] = snapshot
    elif profile["model"] == "esasrec":
        adapter = ESASAdapter(profile, training, args.device)
    else:
        from .adapters.factory import create_sid_adapter

        if saved is None:
            from .tokenizer import fit_audio_tokenizer

            output.mkdir(parents=True, exist_ok=bool(args.resume_from))
            prepared = cache.load("sid", profile["tokenizer"], output) if cache else None
            if prepared is None:
                codes, books = fit_audio_tokenizer(
                    profile,
                    data,
                    output,
                    args.device,
                    seed,
                    fit_splits=fit_splits,
                    feature_cache=args.features,
                )
                if cache:
                    cache.save(
                        "sid",
                        profile["tokenizer"],
                        {"codes": codes, "codebooks": books},
                        output,
                        ["feature_audit.json", "tokenizer_metrics.json", "tokenizer_metrics.jsonl"],
                    )
            else:
                codes, books = prepared["codes"], prepared["codebooks"]
        else:
            codes, books = saved["assets"]["codes"], saved["assets"].get("codebooks")
        seed_everything(seed)
        if profile["model"] == "maskgr":
            from .adapters.maskgr import MaskAdapter

            adapter = MaskAdapter(profile, training, args.device, codes)
        elif profile["model"] == "epic":
            from copy import deepcopy

            from .adapters.epic import EPICAdapter

            if saved is None:
                from .preparation import prepare_epic

                adapter = prepare_epic(
                    profile,
                    training,
                    data,
                    output,
                    runtime,
                    seed,
                    args.device,
                    codes,
                    identity,
                    select=select,
                    cache=cache,
                )
            else:
                adapter = EPICAdapter(profile, training, args.device, codes)
        else:
            adapter = create_sid_adapter(profile, training, args.device, codes, codebooks=books)
    if continuing and profile["model"] == "epic":
        from copy import deepcopy

        adapter.profile = deepcopy(profile)
        stage = profile["stages"]["adapter"]
        if "schedule_budget" in stage:
            adapter.profile["schedule_budget"] = stage["schedule_budget"]
        adapter.profile["budget"] = {key: stage[key] for key in ("effective_passes", "max_updates")}
        adapter.profile["parameters"].update(
            learning_rate=stage["learning_rate"], weight_decay=stage["weight_decay"]
        )
    if saved is None or continuing:
        adapter.manifest_sha256 = checksum(manifest_path(data))
        adapter.data_sha256 = identity
        fit(adapter, data, output, runtime, seed, select=select, test=not select)
        if args.refit:
            del adapter
            if args.device == "cuda":
                torch.cuda.empty_cache()
            next_args = [
                "refit",
                "--data",
                str(data),
                "--selection-dir",
                str(output),
                "--output",
                str(output / "refit"),
                "--device",
                args.device,
            ]
            if args.features:
                next_args += ["--features", str(args.features)]
            if args.base_model:
                next_args += ["--base-model", str(args.base_model)]
            if args.preparation_cache:
                next_args += ["--preparation-cache", str(args.preparation_cache)]
            training_main(next_args)
    else:
        adapter.model.load_state_dict(saved["model"])
        from .profiles import evaluation_batch_size

        batch_size = evaluation_batch_size(profile, runtime)
        if args.rq1:
            from .rq1 import score_checkpoint

            score_checkpoint(adapter, data, output, saved, args.checkpoint, args.reference_metrics)
        else:
            report = score(adapter, data, args.split, batch_size)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + "\n")
