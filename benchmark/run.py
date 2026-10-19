"""Prepare features, train/refit models, validate data and evaluate predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import query_stream, read_events
from .evaluator import evaluate


def predictions(path: Path):
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            yield row["uid"], row["item_ids"]


def main() -> None:
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "search":
        from .search import main as search

        search(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "prepare-features":
        from .text_features import main as prepare_features

        prepare_features(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] in {"train", "refit", "score-checkpoint"}:
        from .trainer import training_main

        training_main(sys.argv[1:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "plan", "evaluate"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/experiments/benchmark.yaml",
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--audit-audio", action="store_true")
    parser.add_argument("--defaults", type=Path)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--accumulation", type=int)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--max-history", type=int, default=50)
    parser.add_argument("--topk", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import yaml

    policy = yaml.safe_load(args.config.read_text())
    expected = {
        "source": "prepared_parquet",
        "resplit": False,
        "refilter": False,
        "train_examples": "model_specific_native_windows",
        "validation_history": "train",
        "test_history": "train_and_validation",
        "evaluation_targets": "all_unique_items_in_window",
        "repeats": "keep",
        "seen_items": "eligible",
        "catalog": "train_items",
        "primary_scope": "warm",
        "selection_metric": "ndcg@10",
    }
    if policy["protocol"] != "fixed_window_train_catalog_v1" or any(
        policy["data"].get(key) != value for key, value in expected.items()
    ):
        parser.error("Unsupported protocol: implement and name a different variant explicitly")
    args.topk = args.topk or policy["data"]["topk"]
    if args.max_history < 1 or not args.topk or min(args.topk) < 1:
        parser.error("History length and metric cutoffs must be positive")
    if (args.command == "evaluate") != (args.predictions is not None):
        parser.error("--predictions is required only for evaluate")
    if args.command != "plan" and (
        args.models
        or args.defaults
        or args.audit_audio
        or args.world_size is not None
        or args.accumulation is not None
    ):
        parser.error("Model tuning and batch arguments are only supported by plan")
    output = args.output.resolve()
    checkout = Path(__file__).resolve().parents[1]
    data = args.data.resolve()
    if output.exists() or output.is_relative_to(checkout) or output.is_relative_to(data):
        parser.error("Output must be a new file outside the checkout and input dataset")
    from sidrec.data.artifacts import validate_artifact
    from sidrec.data.sources import checksum, manifest_path

    manifest = validate_artifact(data)
    report = {
        "dataset": manifest["dataset"],
        "dataset_manifest_sha256": checksum(manifest_path(data)),
        "protocol": policy["protocol"],
        "policy_sha256": checksum(args.config),
        "split": args.split,
        "max_history": args.max_history,
        "topk": args.topk,
    }
    if args.command == "evaluate":
        catalog = {e.item_id for e in read_events(data / "train.parquet")}
        report.update(
            evaluate(
                query_stream(data, args.split, args.max_history),
                predictions(args.predictions),
                catalog,
                tuple(args.topk),
            )
        )
        report["predictions_sha256"] = checksum(args.predictions)
    elif args.command == "plan":
        from .profiles import DEFAULT_CONFIG, load_profiles, make_plan, training_statistics

        defaults_path = args.defaults or checkout / policy.get("defaults", str(DEFAULT_CONFIG))
        tuning = load_profiles(defaults_path)
        stats = training_statistics(read_events(data / "train.parquet"))
        feature_statistics = None
        if args.audit_audio:
            if manifest["dataset"] != "yambda-50m":
                parser.error("--audit-audio is specific to the Yambda audio profile")
            from .features import audit_audio

            feature_statistics = audit_audio(data)
            report["audio_statistics"] = feature_statistics
        try:
            report["plans"] = [
                make_plan(
                    manifest["dataset"],
                    model,
                    stats,
                    tuning,
                    world_size=args.world_size,
                    accumulation=args.accumulation,
                    feature_statistics=feature_statistics,
                )
                for model in (
                    args.models
                    or [
                        name
                        for name, recipe in tuning["models"].items()
                        if recipe.get("enabled_by_default", True)
                    ]
                )
            ]
        except ValueError as error:
            parser.error(str(error))
        report.pop("split")
        report.pop("max_history")
        report["defaults_sha256"] = checksum(defaults_path)
    else:
        report["stats"] = manifest["stats"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    from .checkpoint import TrainingPaused

    try:
        main()
    except TrainingPaused as error:
        print(str(error), flush=True)
        raise SystemExit(75) from None
