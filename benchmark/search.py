"""Run a validation grid, optional alternate history and one fresh winning refit."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import yaml

from .cache import source_identity
from .profiles import _validate_profile, bind_profile, load_profiles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH = ROOT / "configs/experiments/benchmark_search.yaml"
AXES = {
    "rpg": ["parameters.learning_rate", "parameters.sid_positions"],
    "diffgrm": ["parameters.learning_rate", "architecture.n_embd"],
    "llada_rec": ["architecture.n_layers", "parameters.history_mask_weight"],
    "epic": ["parameters.learning_rate", "architecture.recent_k"],
    "setrec": ["parameters.semantic_queries", "parameters.alpha"],
    "maskgr": ["parameters.learning_rate", "parameters.global_batch_size"],
}


def load_search(path: Path, *, followup: str | None = None) -> dict:
    specification = yaml.safe_load(path.read_text())
    followups = specification.pop("followups", {})
    if followup is not None:
        if followup not in followups:
            raise ValueError(f"Unknown follow-up search: {followup}")
        study = followups[followup]
        model, dataset = study["model"], study["dataset"]
        if model not in AXES or dataset not in specification["models"][model]["datasets"]:
            raise ValueError("Follow-up must target a declared model/dataset")
        method = specification["models"][model]
        method["datasets"][dataset] = deepcopy(study["grid"])
        method["rationale"] = study["rationale"]
        specification["followup"] = {"name": followup, **study}
        trials = study["selection_trainings"]
        specification["selection"]["trials_per_model_dataset"] = trials
        specification["selection"]["total_pipelines_per_model_dataset"] = trials + 1
        if trials == 4:
            specification["selection"].pop("fifth_candidate", None)
    selection = specification["selection"]
    if (
        specification["version"] != 1
        or selection["trials_per_model_dataset"] not in (4, 5)
        or selection["final_refits_per_model_dataset"] != 1
        or selection["metric"] != "validation_warm_ndcg@10"
        or selection["seed"] != 2024
        or selection["direction"] != "maximize"
        or selection["tie_break"] != "lowest_candidate_number"
        or selection["grid_candidate_order"] != [[0, 0], [0, 1], [1, 0], [1, 1]]
        or selection["train_refit_flag"] is not False
        or selection["test_access"] != "winning_refit_only"
        or specification["execution"]["world_size"] != 1
        or specification["execution"]["precision"] != "float32"
    ):
        raise ValueError("Expected four or five validation candidates and one winning refit")
    if set(specification["models"]) != set(AXES):
        raise ValueError("Search supports exactly the six declared methods")
    for name, model in specification["models"].items():
        if model["axes"] != AXES.get(name):
            raise ValueError(f"Unsupported search axes: {name}")
        for settings in model["datasets"].values():
            if len(settings["values"]) != 2 or any(len(axis) != 2 for axis in settings["values"]):
                raise ValueError("Each model/dataset needs a 2x2 grid")
            if any(len(set(axis)) != 2 for axis in settings["values"]):
                raise ValueError("Each search axis must contain two distinct values")
            if (
                selection["trials_per_model_dataset"] == 5
                and settings.get("alternate_history", 0) < 1
            ):
                raise ValueError("Alternate history must be positive")
    return specification


def set_value(profile: dict, path: str, value) -> None:
    keys = path.split(".")
    target = profile
    for key in keys[:-1]:
        target = target[key]
    if keys[-1] not in target and keys[0] != "runtime":
        raise ValueError(f"Unknown profile setting: {path}")
    target[keys[-1]] = value


def candidate_profile(
    base: dict, specification: dict, number: int, parent: dict | None = None
) -> dict:
    """Resolve every dependent shape; never carry frozen settings from an old checkpoint."""
    method = specification["models"][base["model"]]
    dataset = method["datasets"][base["dataset"]]
    trials = specification["selection"]["trials_per_model_dataset"]
    if number not in range(1, trials + 1) or (number == 5) != (parent is not None):
        raise ValueError("Candidate five requires the winner of candidates one through four")
    profile = deepcopy(parent if parent is not None else base)
    for key in (
        "resolved_native",
        "source_settings",
        "sha256",
        "path",
        "schedule_budget",
        "phase",
        "feature_cache_sha256",
    ):
        profile.pop(key, None)
    if number < 5:
        for path, value in {**method.get("fixed", {}), **dataset.get("fixed", {})}.items():
            set_value(profile, path, value)
        coordinates = specification["selection"]["grid_candidate_order"][number - 1]
        for path, values, index in zip(method["axes"], dataset["values"], coordinates):
            set_value(profile, path, values[index])
    else:
        profile["max_history"] = dataset["alternate_history"]
    params = profile["parameters"]
    tokenizer = profile.get("tokenizer")
    if tokenizer:
        tokenizer.update(
            semantic_positions=params["sid_positions"], codebook_size=params["codebook_size"]
        )
        if "pca_dim" in params:
            tokenizer.update(
                pca_dim=params["pca_dim"],
                subvector_dim=params["pca_dim"] // params["sid_positions"],
            )
    if profile["model"] == "maskgr":
        profile["architecture"]["max_tokens"] = (profile["max_history"] + 1) * profile[
            "architecture"
        ]["num_positions"]
    # The actual native window count is bound by fit(), separately for every stage.
    # No unrelated update cap may shorten one candidate's declared pass ceiling.
    profile["budget"]["max_updates"] = 2**63 - 1
    for stage in profile.get("stages", {}).values():
        stage["max_updates"] = 2**63 - 1
    if "cf_training" in profile:
        profile["cf_training"]["max_updates"] = 2**63 - 1
    profile["runtime"]["validation_every_updates"] = 2**63 - 1
    profile["status"] = "validation_search_candidate"
    profile["recipe"] = "validation_search_v1"
    profile["rationale"] = method["rationale"]
    profile["search"] = {
        "candidate": number,
        "parent": parent.get("search", {}).get("candidate") if parent else None,
    }
    profile = bind_profile(profile)
    _validate_profile(profile)
    return profile


def winner(candidates: list[dict]) -> dict:
    eligible = [
        row
        for row in candidates
        if row.get("status") == "completed"
        and isinstance(row.get("score"), (int, float))
        and math.isfinite(row["score"])
        and row["score"] > 0
    ]
    if not eligible:
        raise ValueError("No completed candidate has finite positive validation warm NDCG@10")
    return max(eligible, key=lambda row: (row["score"], -row["number"]))


def restore_completed_candidate(source: Path, output: Path, profile: dict, previous: dict) -> dict:
    """Reuse finished training only; allow an evaluation batch change and recheck its score."""
    import torch

    from sidrec.data.sources import checksum

    number = profile["search"]["candidate"]
    name = f"trial-{number:02d}"
    if previous["status"] != "completed" or previous["directory"] != name:
        raise ValueError("Only completed candidates with canonical directories can be reused")
    expected, actual = deepcopy(profile), deepcopy(previous["profile"])
    for value in (expected, actual):
        value["runtime"].pop("evaluation_batch_size", None)
    if expected != actual:
        raise ValueError(f"Training profile changed for reused {name}")
    folder = source / name
    metrics = json.loads((folder / "metrics.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    original_sha = checksum(folder / "best.pt")
    if (
        metrics != previous["metrics"]
        or config != previous["config"]
        or metrics.get("test") is not None
        or metrics.get("checkpoint_sha256") != original_sha
        or metrics["validation"]["metrics"]["warm"]["ndcg@10"] != previous["score"]
    ):
        raise ValueError(f"Incomplete or inconsistent saved reports for {name}")
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if (
        json.loads(json.dumps(saved["config"])) != config
        or saved["validation"] != metrics["validation"]
        or saved["update"] != metrics["best_update"]
        or config["phase"] != "select"
        or config["fit_splits"] != ["train"]
    ):
        raise ValueError(f"Selection checkpoint does not match the saved reports for {name}")
    shutil.copytree(folder, output)
    # Preserve every trained tensor; only the evaluation batching metadata changes.
    batch = profile["runtime"].get("evaluation_batch_size")
    for runtime in (config["runtime"], config["profile"]["runtime"]):
        runtime.pop("evaluation_batch_size", None)
        if batch is not None:
            runtime["evaluation_batch_size"] = batch
    saved["config"] = config
    torch.save(saved, output / "best.pt")
    metrics["checkpoint_sha256"] = checksum(output / "best.pt")
    metrics["reused_from"] = {
        "checkpoint_sha256": original_sha,
        "candidate": number,
        "evaluation_batch_size": batch,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return metrics


def run_process(arguments: list[str], label: str, reporter) -> None:
    """Use a fresh process per candidate to release CUDA state and isolate RNGs."""
    command = [sys.executable, "-u", "-m", "benchmark.run", *arguments]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    ) as process:
        try:
            for line in process.stdout:
                print(f"[{label}] {line}", end="", flush=True)
                try:
                    row = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(row, dict):
                    reporter.observe(label, row)
            code = process.wait()
            if code == 75:
                from .checkpoint import TrainingPaused

                raise TrainingPaused(f"{label} saved a resumable training snapshot")
            if code:
                raise RuntimeError(f"{label} failed with exit code {code}; see its training logs")
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise


def main(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(AXES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search-config", type=Path, default=DEFAULT_SEARCH)
    parser.add_argument("--followup", help="Named, dataset-specific supplementary search")
    parser.add_argument("--profile", type=Path, help="Optional explicit base profile")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--clearml-project")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--reuse-completed",
        type=Path,
        help="Verified results and snapshots from an interrupted/partial search",
    )
    parser.add_argument(
        "--max-new-candidates",
        type=int,
        help="Save a partial search after this many new candidates; refit runs in the next job",
    )
    parser.add_argument(
        "--wall-hours", type=float, help="Save and stop training before the platform wall limit"
    )
    args = parser.parse_args(arguments)
    if args.max_new_candidates is not None and args.max_new_candidates < 1:
        parser.error("max-new-candidates must be positive")
    if args.wall_hours is not None:
        if args.wall_hours <= 0:
            parser.error("wall-hours must be positive")
        os.environ["BENCHMARK_DEADLINE_UNIX"] = str(time.time() + args.wall_hours * 3600)
    output, data = args.output.resolve(), args.data.resolve()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Search uses one device/process; do not use torchrun")
    if output.exists() or output.is_relative_to(ROOT) or output.is_relative_to(data):
        parser.error("Use a new output outside the checkout and input dataset")
    from sidrec.data.artifacts import validate_artifact
    from sidrec.data.sources import checksum, manifest_path

    manifest = validate_artifact(data)
    specification = load_search(args.search_config, followup=args.followup)
    study = specification.get("followup")
    if study and (study["model"], study["dataset"]) != (args.model, manifest["dataset"]):
        parser.error("Follow-up model/dataset differs from the requested inputs")
    base = (
        yaml.safe_load(args.profile.read_text())
        if args.profile
        else load_profiles()["datasets"][manifest["dataset"]]["resolved_profiles"][args.model]
    )
    if (base["model"], base["dataset"]) != (args.model, manifest["dataset"]):
        parser.error("Base profile identity differs from model/dataset")
    profiles = [candidate_profile(base, specification, number) for number in range(1, 5)]
    trials = specification["selection"]["trials_per_model_dataset"]
    alternatives = (
        [candidate_profile(base, specification, 5, profile) for profile in profiles]
        if trials == 5
        else []
    )
    if not args.plan_only:
        if (
            base["features"]["source"] in {"shared_product_text", "shared_business_text"}
            and not args.features
        ):
            parser.error("Text search needs the shared --features cache")
        if args.model == "setrec" and not args.base_model:
            parser.error("SETRec search needs the pinned local --base-model")
    output.mkdir(parents=True)
    state = {
        "model": args.model,
        "dataset": manifest["dataset"],
        "status": "planned",
        "source_sha256": source_identity(ROOT),
        "specification_sha256": checksum(args.search_config),
        "manifest_sha256": checksum(manifest_path(data)),
        "selection": specification["selection"],
        "candidates": [],
        "winner": None,
        "refit": None,
    }
    reused = {}
    prior = None
    if args.reuse_completed:
        prior = json.loads((args.reuse_completed / "search.json").read_text())
        if prior.get("status") not in {"failed", "partial", "running", "refitting"} or any(
            prior[key] != state[key] for key in ("model", "dataset", "manifest_sha256", "selection")
        ):
            parser.error(
                "Reuse requires an interrupted/partial search with the same data and selection protocol"
            )
        reused = {row["number"]: row for row in prior["candidates"] if row["status"] == "completed"}
        state["reused_search"] = {
            "source_sha256": prior["source_sha256"],
            "specification_sha256": prior["specification_sha256"],
            "candidates": sorted(reused),
        }
        previous_cache = args.reuse_completed / "cache"
        if previous_cache.is_dir():
            shutil.copytree(previous_cache, output / "cache")
        original_report = args.reuse_completed / "report.html"
        if original_report.is_file():
            shutil.copyfile(original_report, output / "reused-report.html")
            state["reused_search"]["report"] = "reused-report.html"
    if study:
        state["followup"] = study
    (output / "search.yaml").write_text(yaml.safe_dump(specification, sort_keys=False))
    if args.plan_only:
        state.update(grid_profiles=profiles, alternate_history_profiles=alternatives)
        (output / "search.json").write_text(json.dumps(state, indent=2) + "\n")
        return
    from .reporting import SearchReporter

    reporter = SearchReporter(output, state, args.clearml_project)
    common = [
        "--data",
        str(data),
        "--device",
        args.device,
        "--preparation-cache",
        str(output / "cache"),
    ]
    if args.reuse_completed:
        common += ["--previous-preparation", str(args.reuse_completed.resolve())]
    for flag, value in (("--features", args.features), ("--base-model", args.base_model)):
        if value:
            common += [flag, str(value.resolve())]
    try:
        state["status"] = "running"
        new_candidates = 0
        for number in range(1, trials + 1):
            if number == 5:
                parent = winner(state["candidates"])
                profiles.append(
                    candidate_profile(base, specification, 5, profiles[parent["number"] - 1])
                )
            profile = profiles[number - 1]
            name = f"trial-{number:02d}"
            profile_path = output / f"{name}.yaml"
            profile_path.write_text(yaml.safe_dump(profile, sort_keys=False))
            candidate = {
                "number": number,
                "directory": name,
                "status": "running",
                "profile": profile,
            }
            state["candidates"].append(candidate)
            reporter.save()
            if number in reused:
                metrics = restore_completed_candidate(
                    args.reuse_completed, output / name, profile, reused[number]
                )
                same_execution = prior["source_sha256"] == state["source_sha256"] and reused[
                    number
                ]["profile"]["runtime"].get("evaluation_batch_size") == profile["runtime"].get(
                    "evaluation_batch_size"
                )
                if same_execution:
                    validation = metrics["validation"]
                    metrics["reused_from"]["validation_recheck"] = (
                        "same_code_data_profile_and_verified_checkpoint"
                    )
                else:
                    check = output / name / "reload-validation.json"
                    run_process(
                        [
                            "score-checkpoint",
                            *common,
                            "--split",
                            "validation",
                            "--checkpoint",
                            str(output / name / "best.pt"),
                            "--output",
                            str(check),
                        ],
                        f"{name}-reload",
                        reporter,
                    )
                    from .rq1 import check_reference

                    validation = json.loads(check.read_text())
                    if check_reference(validation, metrics["validation"])["status"] != "passed":
                        raise ValueError(f"Reused {name} does not reproduce its validation metrics")
                    metrics["reused_from"]["validation_recheck"] = "passed"
                curves = output / name / "metrics.jsonl"
                if curves.is_file():
                    for line in curves.read_text().splitlines():
                        reporter.observe(name, json.loads(line))
                else:
                    reporter.observe(
                        f"{name}/reused-checkpoint",
                        {
                            "update": metrics["best_update"],
                            "effective_passes": metrics["best_effective_passes"],
                            "validation": validation,
                        },
                    )
                    metrics["reused_from"]["curves"] = "see_original_search_report"
                (output / name / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
                candidate["reused_from"] = metrics["reused_from"]
                print(
                    json.dumps({"reused_candidate": number, "validation_recheck": "passed"}),
                    flush=True,
                )
            else:
                resume = []
                if args.reuse_completed:
                    old = args.reuse_completed / name
                    if old.is_dir() and list(old.rglob("resume.pt")):
                        previous_candidate = next(
                            row for row in prior["candidates"] if row["number"] == number
                        )
                        if previous_candidate["profile"] != profile:
                            raise ValueError("Interrupted candidate profile changed")
                        resume = ["--resume-from", str(old.resolve())]
                run_process(
                    [
                        "train",
                        *resume,
                        *common,
                        "--model",
                        args.model,
                        "--profile",
                        str(profile_path),
                        "--output",
                        str(output / name),
                    ],
                    name,
                    reporter,
                )
            metrics = json.loads((output / name / "metrics.json").read_text())
            value = metrics["validation"]["metrics"]["warm"]["ndcg@10"]
            if metrics.get("test") is not None or not math.isfinite(value):
                raise ValueError("Candidate must have finite validation metrics and no test result")
            candidate.update(
                status="completed",
                score=value,
                best_effective_passes=metrics["best_effective_passes"],
                metrics=metrics,
                config=json.loads((output / name / "config.json").read_text()),
            )
            reporter.save()
            if number not in reused:
                new_candidates += 1
                if args.max_new_candidates and new_candidates >= args.max_new_candidates:
                    state["status"] = "partial"
                    reporter.save()
                    return
        selected = winner(state["candidates"])
        state.update(winner=selected["number"], status="refitting")
        (output / "winner.yaml").write_text(yaml.safe_dump(selected["profile"], sort_keys=False))
        reporter.save()
        refit_resume = []
        if args.reuse_completed:
            previous_refit = args.reuse_completed / "refit"
            if previous_refit.is_dir() and list(previous_refit.rglob("resume.pt")):
                refit_resume = ["--resume-from", str(previous_refit.resolve())]
        run_process(
            [
                "refit",
                *refit_resume,
                *common,
                "--selection-dir",
                str(output / selected["directory"]),
                "--output",
                str(output / "refit"),
            ],
            "refit",
            reporter,
        )
        final = json.loads((output / "refit/metrics.json").read_text())
        if (
            final.get("test") is None
            or checksum(output / "refit/final.pt") != final["checkpoint_sha256"]
        ):
            raise ValueError("Refit checkpoint or final test report is incomplete")
        state.update(status="completed", refit=final)
        # Keep one deployable refit model and every report/config/curve. These are
        # only files created by this search, after verifying its durable output file.
        for folder in [output / row["directory"] for row in state["candidates"]] + [
            output / "refit"
        ]:
            for path in folder.rglob("*"):
                if (
                    path.is_file()
                    and path.suffix in {".pt", ".npy", ".npz", ".faiss"}
                    and path != output / "refit/final.pt"
                ):
                    path.unlink()
        shutil.rmtree(output / "cache", ignore_errors=True)
        reporter.save()
    except BaseException as error:
        from .checkpoint import TrainingPaused

        if isinstance(error, TrainingPaused):
            state.update(status="partial", pause_reason=str(error))
            for candidate in state["candidates"]:
                if candidate["status"] == "running":
                    candidate["status"] = "interrupted"
            reporter.save()
            return
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        for candidate in state["candidates"]:
            if candidate["status"] == "running":
                candidate["status"] = "failed"
        reporter.save()
        raise
    finally:
        reporter.close()
