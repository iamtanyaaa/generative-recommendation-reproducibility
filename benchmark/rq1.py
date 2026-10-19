"""Compare first-event and window targets using one frozen refit's rankings."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import TextIO

from sidrec.evaluation.metrics import multi_target_metrics

from .data import Query

PROTOCOL = "temporal_refit_target_comparison_v1"
TOPK = (5, 10, 20)
MODELS = {"rpg", "esasrec", "tiger", "llada_rec", "diffgrm", "setrec", "epic", "maskgr"}


def validate_checkpoint(saved: dict) -> None:
    config = saved["config"]
    if (
        config.get("phase") != "refit"
        or config.get("fit_splits") != ["train", "validation"]
        or config.get("protocol") != "fixed_window_refit_catalog_v1"
        or config["profile"].get("phase") != "refit"
        or saved.get("validation") is not None
    ):
        raise ValueError("RQ1 requires a final train+validation refit, not a selection checkpoint")
    if config["profile"]["model"] not in MODELS:
        raise ValueError("Model is excluded from the RQ1 comparison")


class TargetComparison:
    """Observe the existing evaluator without changing inference or rank slots."""

    def __init__(self, catalog: set[int], stream: TextIO):
        self.catalog, self.stream = catalog, stream
        self.totals: dict[str, dict[str, float]] = {"next_item": {}, "window": {}}
        self.counts = dict(
            users=0, matched_users=0, no_history=0, cold_first_target=0, first_ties=0
        )
        self.cohort = hashlib.sha256()

    def __call__(self, query: Query, ranked: list[int], checked: list[int]) -> None:
        first = query.targets[0]
        warm = list(dict.fromkeys(item for item in query.targets if item in self.catalog))
        has_history = bool(query.history)
        if any(item not in self.catalog for item in query.history):
            raise ValueError("Refit history contains items absent from its fitting catalog")
        matched = has_history and first in self.catalog
        self.counts["users"] += 1
        self.counts["no_history"] += not has_history
        self.counts["cold_first_target"] += first not in self.catalog
        self.counts["first_ties"] += query.first_target_tied
        window = (
            multi_target_metrics([checked], [warm], list(TOPK)) if has_history and warm else None
        )
        next_item = None
        if matched:
            self.counts["matched_users"] += 1
            next_item = multi_target_metrics([checked], [[first]], list(TOPK))
            for name, values in (("next_item", next_item), ("window", window)):
                for key, value in values.items():
                    self.totals[name][key] = self.totals[name].get(key, 0.0) + value
            # Excludes model-specific truncation length; verifies identical users and labels.
            self.cohort.update(json.dumps([query.uid, first, warm]).encode() + b"\n")
        self.stream.write(
            json.dumps(
                {
                    "uid": query.uid,
                    "item_ids": ranked,
                    "first_target": first,
                    "first_target_tied": query.first_target_tied,
                    "history_length": len(query.history),
                    "window_targets": len(query.targets),
                    "warm_targets": len(warm),
                    "matched": matched,
                    "window": window,
                    "next_item": next_item,
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        if self.counts["users"] % 1000 == 0:
            print(json.dumps({"stage": "rq1_evaluation", **self.counts}), flush=True)

    def report(self) -> dict:
        count = self.counts["matched_users"]
        return {
            "cohort": "nonempty_fitting_history_and_first_test_event_in_fitting_catalog",
            "cohort_sha256": self.cohort.hexdigest(),
            "counts": self.counts,
            "metrics": {
                name: {key: value / count for key, value in values.items()} if count else {}
                for name, values in self.totals.items()
            },
        }


def check_reference(window: dict, reference: dict) -> dict:
    """Check reload fidelity without using test results to select a model."""
    differences = []
    if window["counts"] != reference["counts"]:
        differences.append("counts")
    for scope in ("all", "warm"):
        actual, expected = window["metrics"][scope], reference["metrics"][scope]
        if actual.keys() != expected.keys():
            differences.append(f"metrics.{scope}.keys")
        for key in actual.keys() & expected.keys():
            if not math.isclose(actual[key], expected[key], rel_tol=1e-5, abs_tol=1e-6):
                differences.append(f"metrics.{scope}.{key}")
    return {"status": "mismatch" if differences else "passed", "differences": differences}


def score_checkpoint(
    adapter,
    data: Path,
    output: Path,
    saved: dict,
    checkpoint: Path,
    reference_path: Path | None = None,
) -> dict:
    from sidrec.data.sources import checksum

    from .cache import source_identity
    from .profiles import evaluation_batch_size
    from .trainer import score

    validate_checkpoint(saved)
    checkpoint_sha = checksum(checkpoint)
    reference = json.loads(reference_path.read_text()) if reference_path else None
    if reference is not None and (
        reference.get("checkpoint_sha256") != checkpoint_sha or not reference.get("test")
    ):
        raise ValueError(
            "Reference metrics must identify this checkpoint and contain its test result"
        )
    config = saved["config"]
    profile = config["profile"]
    # Preserve the original evaluation batching and RNG, including stochastic reveal policies.
    batch_size = evaluation_batch_size(profile, config["runtime"])
    output.mkdir(parents=True, exist_ok=False)
    predictions = output / "predictions.jsonl.gz"
    catalog = set(map(int, adapter.data.catalog))
    with gzip.open(predictions, "wt", encoding="utf-8") as stream:
        comparison = TargetComparison(catalog, stream)
        window = score(adapter, data, "test", batch_size, on_user=comparison)
    reference_check = (
        check_reference(window, reference["test"]) if reference else {"status": "not_provided"}
    )
    report = {
        "protocol": PROTOCOL,
        "status": "complete" if comparison.counts["matched_users"] else "empty_matched_cohort",
        "dataset": profile["dataset"],
        "model": profile["model"],
        "split": "test",
        "checkpoint_sha256": checkpoint_sha,
        "evaluation_source_sha256": source_identity(Path(__file__).resolve().parents[1]),
        "predictions_sha256": checksum(predictions),
        "manifest_sha256": config["manifest_sha256"],
        "data_sha256": config["data_sha256"],
        "catalog_sha256": hashlib.sha256(json.dumps(sorted(catalog)).encode()).hexdigest(),
        "catalog_items": len(catalog),
        "inference": {"batch_size": batch_size, "seed": 2024, "precision": "float32"},
        "target_order": "first_occurrence_in_prepared_user_timestamp_order; ties_keep_row_order",
        "history": "train_plus_validation_fixed_at_test_boundary",
        "seen_items": "eligible",
        "topk": list(TOPK),
        "training_config": config,
        "window": window,
        "comparison": comparison.report(),
        "reference_check": reference_check,
    }
    if reference_check["status"] == "mismatch":
        report["status"] = "reference_mismatch"
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] != "complete":
        raise ValueError(
            f"RQ1 evaluation needs review: {report['status']}; see {output / 'metrics.json'}"
        )
    return report


def summarize(paths: list[Path]) -> dict:
    """Compare identical cohorts; never silently choose among multiple checkpoints."""
    datasets: dict[str, dict] = {}
    for path in paths:
        report = json.loads(path.read_text())
        if report.get("protocol") != PROTOCOL or report.get("status") != "complete":
            raise ValueError(f"Not a complete RQ1 report: {path}")
        dataset, model = report["dataset"], report["model"]
        identity = {
            key: report[key] for key in ("manifest_sha256", "data_sha256", "catalog_sha256", "topk")
        }
        identity["cohort_sha256"] = report["comparison"]["cohort_sha256"]
        identity["matched_users"] = report["comparison"]["counts"]["matched_users"]
        identity["window_users"] = report["window"]["counts"]["scored_users"]["warm"]
        group = datasets.setdefault(dataset, {"identity": identity, "models": {}})
        if group["identity"] != identity:
            raise ValueError(f"Different data/catalog/comparison cohorts for {dataset}")
        if model in group["models"]:
            raise ValueError(f"Multiple reports for {dataset}/{model}; explicitly choose one run")
        group["models"][model] = {
            "checkpoint_sha256": report["checkpoint_sha256"],
            "reference_check": report["reference_check"],
            "window_all_warm": report["window"]["metrics"]["warm"],
            "window_matched": report["comparison"]["metrics"]["window"],
            "next_item_matched": report["comparison"]["metrics"]["next_item"],
        }
    for group in datasets.values():
        rows = group["models"]
        group["missing_models"] = sorted(MODELS - rows.keys())
        for mode in ("window_all_warm", "window_matched", "next_item_matched"):
            scores = {model: row[mode]["ndcg@10"] for model, row in rows.items()}
            reference = scores.get("esasrec")
            for model, row in rows.items():
                row.setdefault("ranks", {})[mode] = 1 + sum(
                    v > scores[model] for v in scores.values()
                )
                row.setdefault("relative_to_esasrec_percent", {})[mode] = (
                    100 * (scores[model] / reference - 1) if reference else None
                )
    return {"protocol": PROTOCOL, "datasets": datasets}


def main(arguments: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Summarize explicit RQ1 reports; no model selection"
    )
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Use a new output directory outside the checkout")
    report = summarize(args.reports)
    output.mkdir(parents=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "| Dataset | Model | Window NDCG@10 (all warm) | Window NDCG@10 (matched) | Next-item NDCG@10 (matched) | Window / next rank |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for dataset, group in sorted(report["datasets"].items()):
        for model, row in sorted(group["models"].items()):
            lines.append(
                f"| {dataset} | {model} | {row['window_all_warm']['ndcg@10']:.6f} | "
                f"{row['window_matched']['ndcg@10']:.6f} | {row['next_item_matched']['ndcg@10']:.6f} | "
                f"{row['ranks']['window_matched']} / {row['ranks']['next_item_matched']} |"
            )
    (output / "table.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
