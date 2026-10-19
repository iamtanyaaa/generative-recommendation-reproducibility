"""Native DiffGRM RQ2 evaluation; no training or SID fitting."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from sidrec.experiments.cli import add_reporting_arguments
from sidrec.experiments.local import checksum, write_json
from sidrec.experiments.native_amazon import run

from .data import AmazonReviews2014
from .decoding import fast_beam_search_for_eval
from .evaluator import DIFF_GRMEvaluator
from .model import DIFF_GRM
from .rq2_decoding import SCHEDULES, STRATEGIES, DependencyPlanner, decode
from .rq2_measurement import benchmark, estimate_dependency, histories, load_dependency
from .tokenizer import DIFF_GRMTokenizer
from .trainer import DIFF_GRMTrainer
from .utils import get_config


def load_settings(path: Path, setup: str, protocol: str, checkpoint: Path) -> dict:
    """Resolve a measured setup without changing the checkpoint's model config."""
    settings = yaml.safe_load(path.read_text())
    setups = settings.pop("setups")
    if setup not in setups or setups[setup]["protocol"] != protocol:
        raise ValueError(f"Unknown {protocol} setup: {setup}")
    profile = setups[setup]
    if checksum(checkpoint) != profile["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint SHA256 does not match {setup}")
    if "strategies" in settings:
        raise ValueError("RQ2 runs all five strategies; remove the strategies filter")
    return {**settings, "setup": setup, **profile}


def experiment_grid(settings: dict, selected: dict) -> list[tuple]:
    """CPD control, preselection and random singletons, all grouped strategies, [4]."""
    grid = [((1, 1, 1, 1), "confidence", 0, 0.0)]
    grid.append(((1, 1, 1, 1), "confidence_preselect", 0, 0.0))
    grid.extend(((1, 1, 1, 1), "random", seed, 0.0) for seed in settings["random_seeds"])
    for schedule in SCHEDULES[1:-1]:
        for strategy in STRATEGIES:
            seeds = settings["random_seeds"] if strategy == "random" else [0]
            value = selected[str(list(schedule))] if strategy == "dependency_aware" else 0.0
            grid.extend((schedule, strategy, seed, value) for seed in seeds)
    grid.append(((4,), "confidence", 0, 0.0))
    return grid


def loader_subset(loader, limit, batch_size=None):
    rows = loader.dataset
    if limit:
        rows = Subset(rows, range(min(limit, len(rows))))
    return DataLoader(
        rows,
        batch_size=batch_size or loader.batch_size,
        shuffle=False,
        collate_fn=loader.collate_fn,
    )


@torch.inference_mode()
def evaluate(model, tokenizer, loader, decode_fn, device):
    evaluator = DIFF_GRMEvaluator(model.config, tokenizer)
    recall, ndcg, invalid, raw_invalid = [], [], [], []
    for batch in loader:
        hidden = model(histories(batch, device), return_loss=False).hidden_states
        result = decode_fn(hidden, return_details=True)
        pos = evaluator.calculate_pos_index(result.sids, batch["labels"])
        recall.extend(evaluator.recall_at_k(pos, 10).tolist())
        ndcg.extend(evaluator.ndcg_at_k(pos, 10).tolist())
        for sids, destination in ((result.sids, invalid), (result.candidates, raw_invalid)):
            destination.extend(
                [
                    np.mean([tokenizer.codebooks_to_item_id(s) is None for s in row])
                    for row in sids.cpu().tolist()
                ]
            )
    return {
        "recall@10": np.asarray(recall),
        "ndcg@10": np.asarray(ndcg),
        "invalid_sid_rate": np.asarray(invalid),
        "raw_invalid_sid_rate": np.asarray(raw_invalid),
    }


def run_experiment(
    args,
    settings,
    model,
    tokenizer,
    loaders,
    splits,
    output,
    task,
    *,
    evaluate_fn=evaluate,
    dependency_loader=None,
    latency_loader=None,
):
    model.eval()
    device = next(model.parameters()).device
    if model.n_digit != 4:
        raise ValueError("The RQ2 experiment grid requires four SID positions")
    if args.smoke:
        settings = {
            **settings,
            "validation_limit": 32,
            "test_limit": 32,
            "warmup": 1,
            "timing_repetitions": 2,
        }
    beam = int(settings["beam_width"])
    budget = int(settings["candidate_budget"])
    if len(set(settings["random_seeds"])) < 5 or 0 not in settings["lambda_grid"]:
        raise ValueError("Require >=5 distinct random seeds and lambda=0 in validation grid")
    # Same inference resources for validation tuning and all test methods.
    model.config["current_split"] = "test"
    beam_config = model.config["vectorized_beam_search"]
    beam_config["test"] = {"beam_act": beam, "beam_max": beam}
    beam_config["top_k_final"] = 10
    if model.config.get("dedup_strategy", "simple") != "simple":
        raise ValueError("Only the retained native simple deduplication setup is supported")
    val = loader_subset(loaders["val"], settings.get("validation_limit"))
    test = loader_subset(loaders["test"], settings.get("test_limit"))
    if settings.get("dataset", model.config["category"]) != model.config["category"]:
        raise ValueError("Setup dataset does not match loaded model")
    expected_batch = settings.get("evaluation_batch_size")
    if expected_batch and any(loader.batch_size != expected_batch for loader in (val, test)):
        raise ValueError("Evaluation batch size differs from the measured setup")
    users = {
        split: list(splits[split]["user"])[: len(loader.dataset)]
        for split, loader in (("val", val), ("test", test))
    }
    for split, ids in users.items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"Expected one evaluation query per {split} user")
    write_json(output / "users.json", users)
    write_json(
        output / "runtime.json",
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "precision": str(next(model.parameters()).dtype),
            "evaluation_batch_size": test.batch_size,
            "torch_num_threads": torch.get_num_threads(),
        },
    )
    identity = {
        "dataset": model.config["category"],
        "checkpoint_sha256": checksum(args.checkpoint),
        "prepared_cache_sha256": json.loads((output / "inputs.json").read_text())[
            "prepared_cache_sha256"
        ],
        "validation_users": users["val"],
        "precision": str(next(model.parameters()).dtype),
    }
    if task:
        task.connect(settings, name="rq2")
    write_json(output / "rq2_config.json", {**settings, "smoke": args.smoke})
    base = partial(
        decode, model, tokenizer=tokenizer, beam_width=beam, candidate_budget=budget, topk=10
    )
    # Check exact recommendation order on real histories, without routing to the reference.
    first = next(iter(test))
    # GTS cold histories are bypassed by the native adapter and yield -1 items.
    # Their all-masked encoder output is undefined; never decode these users.
    active = first["history_mask"].any(-1)
    if not active.any():
        first = next(iter(latency_loader if latency_loader is not None else test))
        active = first["history_mask"].any(-1)
    first = {key: value[active] for key, value in histories(first, device).items()}
    with torch.inference_mode():
        hidden = model(histories(first, device), return_loss=False).hidden_states
        original = fast_beam_search_for_eval(model, hidden, beam_size=10, tokenizer=tokenizer)
        new = base(hidden, schedule=(1, 1, 1, 1))
    torch.testing.assert_close(new, original, rtol=0, atol=0)
    write_json(output / "cpd_equivalence.json", {"exact_order_match": True, "users": len(new)})
    if args.dependency_matrix:
        dependency_data = json.loads(args.dependency_matrix.read_text())
        planner = load_dependency(dependency_data, identity)
    else:
        dependency_data = estimate_dependency(
            model,
            dependency_loader if dependency_loader is not None else val,
            split="val",
            device=device,
        )
        dependency_data["identity"] = identity
        planner = DependencyPlanner(dependency_data["symmetric"])
    write_json(output / "dependency.json", dependency_data)
    write_json(output / "groupings.json", {str(list(s)): planner.lookup(s) for s in SCHEDULES})
    base = partial(base, dependency=planner)
    selected, tuning = {}, []
    # Complete ALL validation selection before touching test targets.
    for schedule in SCHEDULES[1:-1]:
        scores = []
        for value in sorted(set(settings["lambda_grid"])):
            fn = partial(
                base, schedule=schedule, strategy="dependency_aware", dependency_lambda=value
            )
            metrics = evaluate_fn(model, tokenizer, val, fn, device)
            score = float(metrics["ndcg@10"].mean())
            scores.append((score, -value))
            tuning.append(
                {"schedule": list(schedule), "lambda": value, "validation_ndcg@10": score}
            )
        selected[str(list(schedule))] = -max(scores)[1]
    write_json(
        output / "lambda_selection.json",
        {
            "selected": selected,
            "trials": tuning,
            "criterion": "validation NDCG@10; ties smallest lambda",
        },
    )
    if task:
        task.connect(selected, name="selected_lambda")
    grid = experiment_grid(settings, selected)
    rows, timing_records, per_user = [], [], {}
    baseline = None
    baseline_latency = {}
    for index, (schedule, strategy, seed, value) in enumerate(grid):
        key = f"{'-'.join(map(str, schedule))}_{strategy}_seed{seed}"
        print(f"RQ2 {index + 1}/{len(grid)}: {key}", flush=True)
        generator = torch.Generator(device=device).manual_seed(seed)
        fn = partial(
            base, schedule=schedule, strategy=strategy, dependency_lambda=value, generator=generator
        )
        metrics = evaluate_fn(model, tokenizer, test, fn, device)
        if baseline is None:
            baseline = float(metrics["ndcg@10"].mean())
        row = {
            "setup": settings.get("setup", model.config["category"]),
            "protocol": settings.get("protocol", "LOO"),
            "dataset": model.config["category"],
            "checkpoint": identity["checkpoint_sha256"],
            "schedule": list(schedule),
            "num_steps": len(schedule),
            "strategy": strategy,
            "seed": seed,
            "lambda": value,
            "beam_width": beam,
            "candidate_budget": budget,
            "smoke": args.smoke,
            "test_users": len(users["test"]),
        }
        for name, values in metrics.items():
            if not len(values) or not np.isfinite(values).all():
                raise ValueError(f"Empty or nonfinite {name} for {key}")
            row[name] = float(values.mean())
            per_user[f"{key}/{name}"] = values
        row["ndcg_retention"] = row["ndcg@10"] / baseline if baseline else None
        for batch_size in settings["latency_batch_sizes"]:
            timing = None
            status = "disabled"
            if not args.skip_latency:
                fixed_loader = loader_subset(
                    latency_loader if latency_loader is not None else test, batch_size, batch_size
                )
                fixed = next(iter(fixed_loader))
                if len(fixed["labels"]) != batch_size:
                    status = "insufficient_test_users"
                else:
                    timed_fn = partial(
                        base,
                        schedule=schedule,
                        strategy=strategy,
                        dependency_lambda=value,
                        seed=seed,
                    )
                    if index == 0:
                        timed_fn = partial(
                            fast_beam_search_for_eval,
                            model,
                            beam_size=10,
                            tokenizer=tokenizer,
                            diagnostics=False,
                        )
                    try:
                        timing = benchmark(
                            model,
                            tokenizer,
                            fixed,
                            timed_fn,
                            device=device,
                            warmup=settings["warmup"],
                            repetitions=settings["timing_repetitions"],
                        )
                        status = "measured"
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        status = "cuda_out_of_memory"
            record = {**row, "latency_batch_size": batch_size, "latency_status": status}
            for statistic in ("mean", "median", "p95", "mean_ci_lower", "mean_ci_upper"):
                for kind in ("decoding", "end_to_end"):
                    record[f"{kind}_latency_{statistic}_ms"] = (
                        timing[kind][f"{statistic}_ms"] if timing else None
                    )
            if index == 0 and timing:
                baseline_latency[batch_size] = timing["decoding"]["mean_ms"]
            record["speedup"] = (
                baseline_latency[batch_size] / timing["decoding"]["mean_ms"]
                if timing and batch_size in baseline_latency
                else None
            )
            rows.append(record)
            if timing:
                timing_records.append({"method": key, **timing})
        write_json(output / "results.json", rows)
        write_json(output / "timing.json", timing_records)
    np.savez_compressed(output / "per_user.npz", **per_user)
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**row, "schedule": json.dumps(row["schedule"])} for row in rows)
    from .rq2_reporting import report

    report(rows, [dependency_data], output, task)
    if task:
        logger = task.get_logger()
        import pandas as pd

        logger.report_table("RQ2", "results", table_plot=pd.DataFrame(rows), iteration=0)
        for index, row in enumerate(rows):
            series = f"{row['schedule']}/{row['strategy']}/seed{row['seed']}/bs{row['latency_batch_size']}"
            for metric, value in row.items():
                if isinstance(value, (float, int)) and not isinstance(value, bool):
                    logger.report_scalar(metric, series, value=value, iteration=0)
        for path in sorted(output.iterdir()):
            if path.suffix in {".json", ".csv", ".npz"}:
                task.upload_artifact(path.name, artifact_object=path, wait_on_upload=True)
        task.flush(wait_for_uploads=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "rq2-config", "raw-dir", "prepared-cache", "checkpoint", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--dependency-matrix", type=Path)
    parser.add_argument("--setup", default="beauty_loo")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    add_reporting_arguments(parser)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    args = parser.parse_args()
    args.stage, args.encoder_dir = "evaluate", None
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Outputs must stay outside the checkout")
    if args.device == "cpu" and not args.skip_latency:
        parser.error("GPU latency requires CUDA; use --skip-latency for CPU checks")
    config = get_config("DIFF_GRM", "AmazonReviews2014", str(args.config), None)
    if not args.no_clearml and not config.get("clearml_project"):
        parser.error("RQ2 requires clearml_project unless --no-clearml is explicitly supplied")
    config["run_id"] += "_rq2_smoke" if args.smoke else "_rq2"
    settings = load_settings(args.rq2_config, args.setup, "LOO", args.checkpoint)
    run(
        args,
        config,
        dataset_type=AmazonReviews2014,
        tokenizer_type=DIFF_GRMTokenizer,
        model_type=DIFF_GRM,
        trainer_type=DIFF_GRMTrainer,
        evaluation_callback=partial(run_experiment, args, settings),
    )


if __name__ == "__main__":
    main()
