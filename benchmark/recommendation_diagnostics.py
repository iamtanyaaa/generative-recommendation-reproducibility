"""Item-level RQ1 diagnostics on frozen rankings and original prepared events.

No training, model selection, candidate filtering, or tokenizer changes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from itertools import combinations, zip_longest
from pathlib import Path

from sidrec.data.sources import checksum, manifest_path
from sidrec.evaluation.metrics import multi_target_metrics

from .data import Query, query_stream, read_events, split_path
from .popularity import analyze_popularity, build_popularity_groups
from .rq1 import PROTOCOL as RANKING_PROTOCOL

PROTOCOL = "item_recommendation_diagnostics_v1"


def checked_ranking(items: list[int], catalog: set[int], k: int) -> list[int]:
    """Keep invalid and duplicate slots in place, exactly as the evaluator does."""
    seen: set[int] = set()
    result = []
    for item in items[:k]:
        if not isinstance(item, int) or isinstance(item, bool):
            raise ValueError("Expected integer item IDs")
        valid = item in catalog and item not in seen
        result.append(item if valid else -1)
        if item in catalog:
            seen.add(item)
    return result


def diagnose_user(query: Query, items: list[int], catalog: set[int], k: int) -> dict | None:
    """Seen means the *full* fitting history, not a model's truncated input."""
    targets = set(query.targets) & catalog
    if not query.history or not targets:
        return None
    history = set(query.history)
    repeated = targets & history
    novel = targets - history
    ranked = checked_ranking(items, catalog, k)
    valid = set(ranked) - {-1}
    hits = valid & targets
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(targets))))
    dcg = {
        name: sum(1 / math.log2(i + 2) for i, item in enumerate(ranked) if item in group)
        for name, group in (("repeat", repeated), ("novel", novel))
    }
    return {
        "uid": query.uid,
        "target_count": len(targets),
        "repeat_target_count": len(repeated),
        "novel_target_count": len(novel),
        "repeat_hits": len(hits & repeated),
        "novel_hits": len(hits & novel),
        # Shared denominators make the two contributions additive to overall quality.
        "repeat_recall_contribution": len(hits & repeated) / len(targets),
        "novel_recall_contribution": len(hits & novel) / len(targets),
        "repeat_ndcg_contribution": dcg["repeat"] / ideal,
        "novel_ndcg_contribution": dcg["novel"] / ideal,
        "repeat_conditional_recall": len(hits & repeated) / len(repeated) if repeated else None,
        "novel_conditional_recall": len(hits & novel) / len(novel) if novel else None,
        "seen_slots_fraction": len(valid & history) / k,
        "fill": len(valid) / k,
        "full_list": len(valid) == k,
        "first_target_tied": query.first_target_tied,
        "metrics": multi_target_metrics([ranked], [sorted(targets)], [k]),
        "hit_items": sorted(hits),
        "valid_items": sorted(valid),
    }


def aggregate(rows: list[dict]) -> dict:
    """Empty conditional groups remain null, never zero-quality observations."""
    fields = (
        "repeat_recall_contribution",
        "novel_recall_contribution",
        "repeat_ndcg_contribution",
        "novel_ndcg_contribution",
        "repeat_conditional_recall",
        "novel_conditional_recall",
        "seen_slots_fraction",
        "fill",
        "full_list",
    )
    result = {"users": len(rows), "means": {}, "support": {}}
    for key in fields:
        values = [row[key] for row in rows if row[key] is not None]
        result["means"][key] = sum(values) / len(values) if values else None
        result["support"][key] = len(values)
    result["repeat_targets"] = sum(row["repeat_target_count"] for row in rows)
    result["novel_targets"] = sum(row["novel_target_count"] for row in rows)
    result["first_target_tied_users"] = sum(row["first_target_tied"] for row in rows)
    result["repeat_analysis"] = "available" if result["repeat_targets"] else "no_repeat_targets"
    return result


def compare_hits(left: list[dict], right: list[dict]) -> dict:
    """Compare useful unique hits on exactly matched users, not a test-tuned ensemble."""
    totals = dict(left_only=0, right_only=0, shared=0)
    contributions = dict(left_only=0.0, right_only=0.0, shared=0.0)
    overlap = 0.0
    for a, b in zip_longest(left, right):
        if a is None or b is None or a["uid"] != b["uid"] or a["target_count"] != b["target_count"]:
            raise ValueError("Pairwise analysis requires identical users and targets")
        ah, bh = set(a["hit_items"]), set(b["hit_items"])
        for key, group in (("left_only", ah - bh), ("right_only", bh - ah), ("shared", ah & bh)):
            totals[key] += len(group)
            contributions[key] += len(group) / a["target_count"]
        av, bv = set(a["valid_items"]), set(b["valid_items"])
        overlap += len(av & bv) / len(av | bv) if av | bv else 0.0
    n = len(left)
    return {
        "users": n,
        "hit_counts": totals,
        "macro_recall_contributions": {
            key: v / n if n else None for key, v in contributions.items()
        },
        "mean_valid_item_jaccard": overlap / n if n else None,
        "interpretation": "Union of two top-K hit sets is diagnostic, not an achievable top-K score",
    }


def analyze(data: Path, report_paths: list[Path], k: int = 10) -> tuple[dict, dict]:
    """Join saved RQ1 rankings to full histories; reject mismatched data and checkpoints."""
    if k < 1 or not report_paths:
        raise ValueError("Need a positive cutoff and at least one ranking report")
    reports = [json.loads(path.read_text()) for path in report_paths]
    first = reports[0]
    for report in reports:
        if (
            report.get("protocol") != RANKING_PROTOCOL
            or report.get("status") != "complete"
            or report.get("reference_check", {}).get("status") != "passed"
        ):
            raise ValueError("Require completed rankings with a passed checkpoint reference check")
        for field in ("dataset", "manifest_sha256", "data_sha256", "catalog_sha256", "split"):
            if report[field] != first[field]:
                raise ValueError(f"Incompatible ranking reports: {field}")
        if report["split"] != "test" or k not in report["topk"]:
            raise ValueError("Expected test reports with the requested cutoff")
    required = {"train.parquet", "validation.parquet", "test.parquet", "item_mapping.parquet"}
    if not required.issubset(first["data_sha256"]):
        raise ValueError("Prepared data identity is incomplete")
    if checksum(manifest_path(data)) != first["manifest_sha256"]:
        raise ValueError("Manifest checksum differs")
    for filename, expected in first["data_sha256"].items():
        path = (
            split_path(data, filename.removesuffix(".parquet"))
            if filename in {"train.parquet", "validation.parquet", "test.parquet"}
            else data / filename
        )
        if checksum(path) != expected:
            raise ValueError(f"Prepared data checksum differs: {filename}")
    catalog = {
        e.item_id for split in ("train", "validation") for e in read_events(split_path(data, split))
    }
    if hashlib.sha256(json.dumps(sorted(catalog)).encode()).hexdigest() != first["catalog_sha256"]:
        raise ValueError("Catalog checksum differs")
    # A model's max_history must not redefine whether a target is genuinely new to the user.
    per_model = {}
    provenance = {}
    for path, report in zip(report_paths, reports):
        model = report["model"]
        if model in per_model:
            raise ValueError("Choose one explicit checkpoint per model; no automatic selection")
        predictions = path.parent / "predictions.jsonl.gz"
        if checksum(predictions) != report["predictions_sha256"]:
            raise ValueError("Prediction checksum differs")
        rows = []
        queries = query_stream(data, "test", sys.maxsize)
        with gzip.open(predictions, "rt") as stream:
            for query, line in zip_longest(queries, stream):
                if query is None or line is None:
                    raise ValueError("Prediction cohort length differs")
                prediction = json.loads(line)
                if prediction["uid"] != query.uid:
                    raise ValueError("Prediction user order differs")
                row = diagnose_user(query, prediction["item_ids"], catalog, k)
                if row is not None:
                    rows.append(row)
        if not rows:
            raise ValueError("Empty warm cohort")
        expected = report["window"]["metrics"]["warm"]
        for metric in (f"recall@{k}", f"ndcg@{k}", f"fill@{k}"):
            value = sum(row["metrics"][metric] for row in rows) / len(rows)
            if not math.isclose(value, expected[metric], rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError(f"Reconstructed {model}/{metric} differs from reference")
        if len(rows) != report["window"]["counts"]["scored_users"]["warm"]:
            raise ValueError("Warm cohort differs from reference")
        per_model[model] = rows
        provenance[model] = {
            key: report[key]
            for key in ("checkpoint_sha256", "predictions_sha256", "evaluation_source_sha256")
        }
    histories = defaultdict(set)
    for split in ("train", "validation"):
        for event in read_events(split_path(data, split)):
            histories[event.uid].add(event.item_id)
    grouping = build_popularity_groups(histories, catalog)
    popularity_rows = []
    for index, query in enumerate(
        q for q in query_stream(data, "test", sys.maxsize) if q.history and set(q.targets) & catalog
    ):
        popularity_rows.append(
            {
                "uid": query.uid,
                "targets": query.targets,
                "rankings": {
                    model: rows[index]["valid_items"] for model, rows in per_model.items()
                },
            }
        )
    popularity = analyze_popularity(popularity_rows, grouping, k)
    return {
        "popularity": popularity,
        "popularity_groups": grouping,
        "protocol": PROTOCOL,
        "dataset": first["dataset"],
        "k": k,
        "data_sha256": first["data_sha256"],
        "catalog_sha256": first["catalog_sha256"],
        "seen_definition": "all train+validation events; independent of model input truncation",
        "target_definition": "unique warm test-window items; repeated listens count once",
        "models": {model: aggregate(rows) for model, rows in per_model.items()},
        "pairs": {
            f"{a}/{b}": compare_hits(per_model[a], per_model[b])
            for a, b in combinations(sorted(per_model), 2)
        },
        "provenance": provenance,
    }, per_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Use a new output directory outside the checkout")
    report, rows = analyze(args.data, args.reports, args.k)
    output.mkdir(parents=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for model, values in rows.items():
        with gzip.open(output / f"{model}.jsonl.gz", "wt") as stream:
            for row in values:
                stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
