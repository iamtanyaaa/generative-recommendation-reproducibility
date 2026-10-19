"""Train or evaluate the isolated MaskGR implementation using project dependencies."""

from __future__ import annotations

import argparse
from pathlib import Path

from sidrec.experiments.cli import add_reporting_arguments


def parse_args() -> argparse.Namespace:
    """Require prepared inputs and an external output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sids", type=Path, required=True)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--train-shards", type=Path)
    parser.add_argument("--validation-data", type=Path)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    add_reporting_arguments(parser)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    required = ["config", "sids", "test_data"]
    if args.stage == "train":
        required += ["train_data", "validation_data"]
        if args.train_shards is not None:
            required += ["train_shards"]
        if args.checkpoint:
            parser.error("--checkpoint is for evaluation, not training resume")
    else:
        required += ["checkpoint"]
        if args.train_data or args.validation_data or args.train_shards:
            parser.error("Evaluation needs only test data, SIDs and a checkpoint")
    for name in required:
        path = getattr(args, name)
        if path is None or not path.is_file():
            parser.error(f"Missing input --{name.replace('_', '-')}: {path}")
    if args.output_dir.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Outputs must stay outside the source repository")
    import os

    if (
        int(os.environ.get("RANK", "0")) == 0
        and args.output_dir.exists()
        and any(args.output_dir.iterdir())
    ):
        parser.error("Use a new, empty output directory")
    return args


def load_config(path: Path) -> dict:
    """Load explicit model/training parameters and reject unsupported schedules."""
    import yaml

    config = yaml.safe_load(path.read_text())
    model, decoding = config["model"], config["decoding"]
    positions, vocab = model["num_positions"], model["vocab_size"]
    if positions < 1 or vocab < 1 or (vocab + 1) * positions > 32767:
        raise ValueError("SID vocabulary must fit the native int16 beam representation")
    if config["max_tokens"] < 2 * positions or config["max_tokens"] % positions:
        raise ValueError(
            "max_tokens must hold at least two items and be divisible by num_positions"
        )
    if model["embedding_dim"] % (2 * model["n_heads"]):
        raise ValueError("RoPE requires an even head dimension")
    if decoding["beam_score_dtype"] not in ("float16", "float32"):
        raise ValueError("beam_score_dtype must be float16 or float32")
    if decoding["unmasking_type"] not in ("random", "top-prob", "top-margin", "left-to-right"):
        raise ValueError("Unsupported unmasking_type")
    if decoding["unmasking_temperature"] <= 0 or not 0 < decoding["max_mask_fraction"] <= 1:
        raise ValueError("Temperature must be positive and max_mask_fraction must be in (0, 1]")
    schedule = decoding["unmasking_nums"]
    if schedule is None:
        steps = decoding["num_steps"]
        if steps < 1 or positions % steps:
            raise ValueError("num_steps must divide num_positions, or supply unmasking_nums")
        schedule = [positions // steps] * steps
    if (
        not schedule
        or any(type(n) is not int or n < 1 for n in schedule)
        or sum(schedule) != positions
    ):
        raise ValueError("unmasking_nums must reveal every SID position exactly once")
    if max(schedule) > 1 and decoding["unmasking_type"] not in ("left-to-right", "top-margin"):
        raise ValueError("Grouped unmasking requires left-to-right or top-margin selection")
    if not 1 <= decoding["num_candidates"] <= (vocab + 1) * positions:
        raise ValueError("num_candidates must fit the non-mask token vocabulary")
    topk = config["evaluation"]["topk"]
    if not topk or min(topk) < 1 or max(topk) > decoding["num_candidates"]:
        raise ValueError("Each evaluation K must be positive and no greater than num_candidates")
    if config["evaluation"]["selection_metric"] not in {
        f"{m}@{k}" for m in ("ndcg", "recall") for k in topk
    }:
        raise ValueError("selection_metric must be a configured evaluation metric")
    for key in ("batch_size", "max_steps", "validation_interval", "log_interval", "patience"):
        if config["training"][key] < 1:
            raise ValueError(f"training.{key} must be positive")
    microbatch = config["training"].get("micro_batch_size", config["training"]["batch_size"])
    if microbatch < 1 or config["training"]["batch_size"] % microbatch:
        raise ValueError("micro_batch_size must be a positive divisor of batch_size")
    return config


def main() -> None:
    """Resolve command-line inputs and launch the native training/evaluation job."""
    args = parse_args()
    from .trainer import run

    config = load_config(args.config)
    if args.no_clearml:
        config["clearml_project"] = None
    run(args, config)


if __name__ == "__main__":
    main()
