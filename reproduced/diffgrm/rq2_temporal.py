"""Frozen-checkpoint RQ2 under the existing GTS item-level evaluation policy."""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark.adapters.diffgrm import DiffGRMAdapter, DiffGRMTrainingData
from benchmark.data import query_stream, split_path
from benchmark.native import native_config
from sidrec.data.sources import checksum, manifest_path
from sidrec.evaluation.metrics import multi_target_metrics
from sidrec.experiments.cli import add_reporting_arguments
from sidrec.experiments.local import start_task, write_json

from .rq2 import load_settings, run_experiment
from .rq2_measurement import histories


def verify_checkpoint_inputs(data, config):
    """Require byte-identical validated training inputs; metadata is not used."""
    manifest = json.loads(manifest_path(data).read_text())
    identity = {
        f"{s}.parquet": checksum(split_path(data, s)) for s in ("train", "validation", "test")
    }
    identity["item_mapping.parquet"] = checksum(data / "item_mapping.parquet")
    if (
        config.get("data_sha256") != identity
        or config.get("manifest_sha256") != checksum(manifest_path(data))
        or config["profile"]["dataset"] != manifest["dataset"]
    ):
        raise ValueError("Prepared data identity differs from checkpoint")
    return identity


class TemporalBatches:
    def __init__(self, adapter):
        self.adapter = adapter
        self.catalog = set(map(int, adapter.data.catalog))
        self.item_index = {int(item): i for i, item in enumerate(adapter.data.catalog)}
        self.codes = adapter.assets["codes"]
        self.table = torch.cat([torch.full_like(self.codes[:1], -1), self.codes])

    def collate(self, queries):
        adapter = self.adapter
        # Inputs stay on CPU until the inference/timing boundary.
        values = adapter.data.histories([q.history for q in queries], "cpu")
        lengths = torch.tensor([min(len(q.history), adapter.data.history) for q in queries])
        from benchmark.training_data import right_pad

        values, _ = right_pad(values, lengths)
        codes, table = self.codes, self.table
        # Only the first warm validation target is used for offline KL, one vote/user.
        labels = []
        for q in queries:
            target = next((item for item in q.targets if item in self.catalog), None)
            labels.append(codes[self.item_index[target]] if target is not None else codes[0])
        return dict(
            history_sid=table[values],
            history_mask=values.ne(0),
            labels=torch.stack(labels),
            queries=queries,
        )

    @torch.inference_mode()
    def evaluate(self, model, tokenizer, loader, decode_fn, device):
        result = {
            k: []
            for k in (
                "recall@10",
                "ndcg@10",
                "all_recall@10",
                "all_ndcg@10",
                "invalid_sid_rate",
                "raw_invalid_sid_rate",
            )
        }
        for batch in loader:
            active = batch["history_mask"].any(-1)
            predictions = [[-1] * 10 for _ in batch["queries"]]
            raw_invalid = np.ones(len(predictions))
            if active.any():
                inputs = {key: value[active] for key, value in histories(batch, "cpu").items()}
                hidden = model(histories(inputs, device), return_loss=False).hidden_states
                decoded = decode_fn(hidden, return_details=True)
                for index, sids, raw in zip(
                    active.nonzero().flatten().tolist(),
                    decoded.sids.cpu().tolist(),
                    decoded.candidates.cpu().tolist(),
                ):
                    predictions[index] = [tokenizer.codebooks_to_item_id(s) or -1 for s in sids]
                    raw_invalid[index] = np.mean(
                        [tokenizer.codebooks_to_item_id(s) is None for s in raw]
                    )
            for query, ranked, raw in zip(batch["queries"], predictions, raw_invalid):
                # Same rank-slot and warm-user policy as benchmark.evaluator;
                # avoid revalidating the entire catalog once per user.
                seen, checked = set(), []
                for item in ranked:
                    checked.append(item if item in self.catalog and item not in seen else -1)
                    seen.add(item)
                targets = list(dict.fromkeys(query.targets))
                warm = [item for item in targets if item in self.catalog]
                for gold, prefix in ((warm if query.history else [], ""), (targets, "all_")):
                    if not gold:
                        continue
                    scored = multi_target_metrics([checked], [gold], [10])
                    for metric in ("recall@10", "ndcg@10"):
                        result[prefix + metric].append(scored[metric])
                result["invalid_sid_rate"].append(sum(i not in self.catalog for i in ranked) / 10)
                result["raw_invalid_sid_rate"].append(raw)
        return {key: np.asarray(values) for key, values in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "rq2-config", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--clearml-project", default="recsys/diffgrm-rq2-gts")
    parser.add_argument("--setup", required=True)
    parser.add_argument("--dependency-matrix", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    add_reporting_arguments(parser)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Outputs must be outside the checkout")
    if args.device == "cpu" and not args.skip_latency:
        parser.error("GPU latency requires CUDA; use --skip-latency for CPU checks")
    settings = load_settings(args.rq2_config, args.setup, "GTS", args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    profile = config["profile"]
    if profile["dataset"] != settings["dataset"]:
        parser.error("Checkpoint dataset differs from the selected RQ2 setup")
    if profile["model"] != "diffgrm" or profile.get("adapter_revision", 1) < 2:
        parser.error("Require a reproduced DiffGRM checkpoint with temporal adapter revision >=2")
    if profile.get("phase") == "refit":
        parser.error(
            "Refit checkpoint has seen validation: independent KL/lambda selection requires train-only best.pt"
        )
    identity = verify_checkpoint_inputs(args.data, config)
    torch.manual_seed(config["seed"])
    training = DiffGRMTrainingData(
        args.data, profile["max_history"], min_history=native_config(profile)["min_hist_len"]
    )
    if not np.array_equal(saved["catalog"].numpy(), training.catalog):
        parser.error("Checkpoint catalog differs from train catalog")
    adapter = DiffGRMAdapter(
        profile,
        training,
        args.device,
        saved["assets"]["codes"],
        codebooks=saved["assets"].get("codebooks"),
    )
    adapter.model.load_state_dict(saved["model"])
    adapter.model.eval()
    adapter.model.config["category"] = profile["dataset"]
    # Replace internal IDs with global IDs without changing validity/deduplication.
    tokenizer = adapter.model.tokenizer
    local_lookup = tokenizer.codebooks_to_item_id

    def global_lookup(sid):
        item = local_lookup(sid)
        return int(training.catalog[item - 1]) if item is not None else None

    tokenizer.codebooks_to_item_id = global_lookup
    batches = TemporalBatches(adapter)
    queries = {}
    for split, name in (("val", "validation"), ("test", "test")):
        stream = query_stream(args.data, name, training.history)
        limit = (
            32
            if args.smoke
            else settings.get("validation_limit" if split == "val" else "test_limit")
        )
        queries[split] = list(islice(stream, limit)) if limit else list(stream)
    loaders = {
        s: DataLoader(
            rows, batch_size=settings["evaluation_batch_size"], collate_fn=batches.collate
        )
        for s, rows in queries.items()
    }
    warm_validation = [
        q
        for q in queries["val"]
        if any(i in batches.catalog for i in q.history)
        and any(i in batches.catalog for i in q.targets)
    ]
    dependency_loader = DataLoader(
        warm_validation, batch_size=loaders["val"].batch_size, collate_fn=batches.collate
    )
    timing_users = list(
        islice(
            (
                q
                for q in query_stream(args.data, "test", training.history)
                if any(i in batches.catalog for i in q.history)
            ),
            max(settings["latency_batch_sizes"]),
        )
    )
    latency_loader = DataLoader(
        timing_users, batch_size=len(timing_users), collate_fn=batches.collate
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "inputs.json",
        {
            "prepared_cache_sha256": identity,
            "setup": args.setup,
            "protocol": "GTS",
            "kl_target_policy": "first warm target per validation user",
            "latency_users": [q.uid for q in timing_users],
            "latency_user_policy": "first test users with an encodable train-catalog history",
            "metric_scope": "primary warm; secondary all targets/users",
            "invalid_rate_policy": "all returned slots, including cold-history -1 slots",
        },
    )
    write_json(output / "checkpoint_config.json", config)
    task = start_task(
        {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        output,
        f"rq2-{args.setup}-{'smoke' if args.smoke else 'full'}",
        None if args.no_clearml else args.clearml_project,
    )
    try:
        run_experiment(
            args,
            settings,
            adapter.model,
            tokenizer,
            loaders,
            {s: {"user": [q.uid for q in rows]} for s, rows in queries.items()},
            output,
            task,
            evaluate_fn=batches.evaluate,
            dependency_loader=dependency_loader,
            latency_loader=latency_loader,
        )
    except Exception as error:
        if task:
            task.mark_failed(status_reason=str(error))
        raise
    finally:
        if task:
            task.close()


if __name__ == "__main__":
    main()
