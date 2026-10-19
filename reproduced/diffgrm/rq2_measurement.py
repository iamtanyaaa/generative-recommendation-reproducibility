"""Validation-only dependencies and isolated GPU timings with repeated-measurement CI."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .rq2_decoding import DependencyPlanner


def histories(batch: dict, device) -> dict:
    """Explicit allowlist: the online encoder/decoder never receives target labels."""
    return {key: batch[key].to(device) for key in ("history_sid", "history_mask")}


@torch.inference_mode()
def estimate_dependency(model, batches, *, split: str, device) -> dict:
    if split != "val":
        raise ValueError("KL dependency estimation is permitted only on validation")
    if model.training:
        raise ValueError("Frozen evaluation model required")
    d = model.n_digit
    directed = torch.zeros(d, d, dtype=torch.float64, device=device)
    count = 0
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for batch in batches:
        hidden = model(histories(batch, device), return_loss=False).hidden_states
        target = batch["labels"].to(device)
        size = target.size(0)
        masked = torch.ones(size, d, device=device)
        ids = torch.zeros_like(target)

        def predict():
            return F.log_softmax(
                model.forward_decoder_only(
                    {"decoder_input_ids": ids, "mask_positions": masked, "encoder_hidden": hidden},
                    digit=None,
                    use_cache=False,
                ).logits.float(),
                dim=-1,
            )

        baseline = predict()
        for i in range(d):
            ids[:, i] = target[:, i]
            masked[:, i] = 0
            conditioned = predict()
            kl = (conditioned.exp() * (conditioned - baseline)).sum(-1)
            directed[i] += kl.double().sum(0)
            ids[:, i] = 0
            masked[:, i] = 1
        count += size
    if count == 0:
        raise ValueError("Empty validation set")
    directed = (directed / count).clamp_min(0)
    directed.fill_diagonal_(0)
    symmetric = (directed + directed.T) / 2
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "directed": directed.cpu().tolist(),
        "symmetric": symmetric.cpu().tolist(),
        "validation_examples": count,
        "split": split,
        "offline_seconds": time.perf_counter() - start,
        "definition": "mean KL(p_j given true validation token i || fully masked p_j)",
    }


def load_dependency(payload: dict, identity: dict) -> DependencyPlanner:
    if payload.get("identity") != identity or payload.get("split") != "val":
        raise ValueError(
            "Dependency artifact does not match dataset/checkpoint/validation identity"
        )
    return DependencyPlanner(payload["symmetric"])


def bootstrap(values: np.ndarray, *, seed: int, repetitions: int = 2000) -> tuple[float, float]:
    """Percentile CI of a sample mean; fixed seed makes resampling reproducible."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or repetitions < 2:
        raise ValueError("Nonempty sample values and >=2 repetitions required")
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions)
    for i in range(repetitions):
        means[i] = values[rng.integers(0, len(values), size=len(values))].mean()
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def require_idle_gpu() -> list[dict]:
    """Reject concurrent compute processes; retain the observation in timing metadata."""
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    processes = []
    for line in text.strip().splitlines():
        uuid, pid, name = (part.strip() for part in line.split(",", 2))
        processes.append({"gpu_uuid": uuid, "pid": int(pid), "name": name})
    # NVML can expose host PIDs inside a container. After the encoder has allocated
    # on our sole visible GPU, exactly one compute context must be ours. MPS would
    # hide clients behind a server process, so it is never accepted here.
    sole_container_context = (
        len(processes) == 1
        and torch.cuda.is_initialized()
        and torch.cuda.device_count() == 1
        and "mps" not in processes[0]["name"].lower()
    )
    if any("mps" in p["name"].lower() for p in processes) or (
        any(p["pid"] != os.getpid() for p in processes) and not sole_container_context
    ):
        raise RuntimeError("Concurrent GPU compute detected; run latency on an exclusive GPU")
    return processes


@torch.inference_mode()
def time_gpu(fn: Callable, *, device, warmup: int, repetitions: int) -> dict:
    """Synchronized wall-clock batch latency, never amortized request latency."""
    if torch.device(device).type != "cuda" or warmup < 1 or repetitions < 2:
        raise ValueError("GPU timing requires CUDA, warmup >=1, repetitions >=2")
    before = require_idle_gpu()
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repetitions):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
    after = require_idle_gpu()
    lower, upper = bootstrap(np.asarray(samples), seed=413)
    return {
        "batch_latency_ms": samples,
        "mean_ms": float(np.mean(samples)),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "mean_ci_lower_ms": lower,
        "mean_ci_upper_ms": upper,
        "ci_definition": "95% percentile bootstrap of repeated batch timings; fixed inputs and seed",
        "warmup": warmup,
        "repetitions": repetitions,
        "gpu_processes_before": before,
        "gpu_processes_after": after,
    }


@torch.inference_mode()
def benchmark(model, tokenizer, batch, decode_fn: Callable, *, device, warmup, repetitions):
    inputs = histories(batch, device)
    hidden = model(inputs, return_loss=False).hidden_states
    decoding = time_gpu(
        lambda: decode_fn(hidden), device=device, warmup=warmup, repetitions=repetitions
    )

    def end_to_end():
        encoded = model(inputs, return_loss=False).hidden_states
        sids = decode_fn(encoded)
        return [[tokenizer.codebooks_to_item_id(sid) for sid in row] for row in sids.cpu().tolist()]

    total = time_gpu(end_to_end, device=device, warmup=warmup, repetitions=repetitions)
    return {"batch_size": len(inputs["history_sid"]), "decoding": decoding, "end_to_end": total}
