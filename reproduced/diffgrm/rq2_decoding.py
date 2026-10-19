"""Inference-only schedule experiments, retaining the author's final singleton rule."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
import torch
import torch.nn.functional as F

from .decoding import combine_remaining_topk, expand_cross_kv_for_beams

SCHEDULES = ((1, 1, 1, 1), (1, 1, 2), (1, 2, 1), (2, 1, 1), (1, 3), (2, 2), (3, 1), (4,))
STRATEGIES = ("confidence", "dependency_aware", "dependency_only", "random", "confidence_preselect")


def validate_schedule(schedule: tuple[int, ...], length: int) -> None:
    if not schedule or any(type(g) is not int or g < 1 for g in schedule):
        raise ValueError("Schedule must contain positive integers")
    if sum(schedule) != length:
        raise ValueError("Schedule must sum to SID length")


class DependencyPlanner:
    """Exact ordered partitions; ties use lexicographic position/group order."""

    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=np.float64)
        d = self.matrix
        if d.ndim != 2 or d.shape[0] != d.shape[1] or not np.isfinite(d).all():
            raise ValueError("Dependency matrix must be finite and square")
        if not np.allclose(d, d.T) or not np.allclose(d.diagonal(), 0) or (d < 0).any():
            raise ValueError("Expected symmetric nonnegative dependencies with zero diagonal")

    def cost(self, group: tuple[int, ...]) -> float:
        return float(sum(self.matrix[i, j] for i, j in combinations(group, 2)))

    @lru_cache(maxsize=None)
    def solve(self, masked: tuple[int, ...], schedule: tuple[int, ...]):
        if not schedule:
            if masked:
                raise ValueError("Uncovered positions")
            return 0.0, ()
        validate_schedule(schedule, len(masked))
        best = None
        for group in combinations(masked, schedule[0]):
            remaining = tuple(i for i in masked if i not in group)
            future, groups = self.solve(remaining, schedule[1:])
            candidate = (self.cost(group) + future, (group, *groups))
            if best is None or candidate < best:
                best = candidate
        return best

    def lookup(self, schedule: tuple[int, ...]) -> dict:
        length = len(self.matrix)
        result = {}
        for step in range(len(schedule)):
            for masked in combinations(range(length), sum(schedule[step:])):
                cost, groups = self.solve(masked, schedule[step:])
                result[",".join(map(str, masked))] = {"cost": cost, "groups": groups}
        return result


@dataclass
class DecodeResult:
    sids: torch.Tensor
    candidates: torch.Tensor
    probability_scores: torch.Tensor
    selection_scores: torch.Tensor
    completed_dependency: torch.Tensor
    trace: list[dict]


def post_select(seqs, scores, tokenizer, topk: int):
    """Author simple legality/dedup/padding, including first-beam fallback."""
    result = []
    for candidates, probabilities in zip(seqs, scores, strict=True):
        unique = []
        for idx in torch.argsort(probabilities, descending=True):
            sid = candidates[idx]
            if tokenizer.codebooks_to_item_id(sid.tolist()) is None:
                continue
            if not any(torch.equal(sid, previous) for previous in unique):
                unique.append(sid)
            if len(unique) == topk:
                break
        if not unique:
            unique = [candidates[0]]
        unique.extend([unique[-1]] * (topk - len(unique)))
        result.append(torch.stack(unique))
    return torch.stack(result)


@torch.inference_mode()
def decode(
    model,
    encoder_hidden: torch.Tensor,
    tokenizer,
    *,
    schedule=(2, 2),
    strategy="confidence",
    beam_width: int,
    candidate_budget: int,
    topk: int = 10,
    dependency: DependencyPlanner | None = None,
    dependency_lambda: float = 0.0,
    seed: int = 0,
    generator: torch.Generator | None = None,
    return_details: bool = False,
) -> torch.Tensor | DecodeResult:
    """Global beam over parent/group/token candidates from one forward per step.

    candidate_budget caps combinations per parent/group, not the number of groups.
    A final singleton uses author CPD's argmax per parent (no expansion).
    Final recommendation ranking never includes the dependency penalty.
    """
    schedule = tuple(schedule)
    d, vocab = model.n_digit, model.codebook_size
    validate_schedule(schedule, d)
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    if not 1 <= topk <= beam_width <= candidate_budget or beam_width > vocab:
        raise ValueError("Require 1 <= topk <= beam_width <= candidate_budget and beam <= vocab")
    if dependency_lambda < 0 or not np.isfinite(dependency_lambda):
        raise ValueError("lambda must be finite and nonnegative")
    if strategy.startswith("dependency") and (dependency is None or len(dependency.matrix) != d):
        raise ValueError("Dependency strategies require the matching static KL matrix")
    if model.training:
        raise ValueError("Call model.eval() before inference")
    if model.config.get("dedup_strategy", "simple") != "simple":
        raise ValueError("RQ2 requires the retained author's simple deduplication policy")
    device = encoder_hidden.device
    batch_size = encoder_hidden.size(0)
    mask_id = tokenizer.mask_token
    ids = torch.full((batch_size, 1, d), mask_id, device=device, dtype=torch.long)
    prob = torch.zeros((batch_size, 1), device=device, dtype=encoder_hidden.dtype)
    completed = torch.zeros_like(prob)
    selection = prob
    cache = None
    trace = []
    if generator is None:
        generator = torch.Generator(device=device).manual_seed(seed)
    for step, size in enumerate(schedule):
        active = ids.size(1)
        masked = ids.eq(mask_id)
        out = model.forward_decoder_only(
            {
                "decoder_input_ids": ids.clamp(min=0).reshape(-1, d),
                "mask_positions": masked.float().reshape(-1, d),
                "encoder_hidden": encoder_hidden.repeat_interleave(active, dim=0),
            },
            digit=None,
            past_key_values=expand_cross_kv_for_beams(cache, active),
            use_cache=True,
        )
        if step == 0:
            cache = out.past_key_values
        logp = F.log_softmax(out.logits, dim=-1).reshape(batch_size, active, d, vocab)
        old_ids = ids
        if size == 1 and step == len(schedule) - 1 and step > 0:
            # Faithful to beam.py: complete each existing beam with one best token.
            position = masked.long().argmax(-1)
            values = logp.gather(2, position[..., None, None].expand(-1, -1, 1, vocab))
            best, tokens = values.squeeze(2).max(-1)
            ids = ids.scatter(2, position[..., None], tokens[..., None])
            prob = prob + best
            selection = (
                prob - dependency_lambda * completed if strategy == "dependency_aware" else prob
            )
            parents = torch.arange(active, device=device)[None].expand(batch_size, -1)
        else:
            groups = tuple(combinations(range(d), size))
            group_tensor = torch.tensor(groups, device=device)
            allowed = masked[:, :, group_tensor].all(-1)
            group_cost = torch.zeros(len(groups), device=device, dtype=logp.dtype)
            future = torch.zeros_like(allowed, dtype=logp.dtype)
            if strategy.startswith("dependency"):
                group_cost = logp.new_tensor([dependency.cost(g) for g in groups])
                # Offline-sized lookup over all possible masks, never over SID targets.
                for state in combinations(range(d), sum(schedule[step:])):
                    state_tensor = torch.zeros(d, device=device, dtype=torch.bool)
                    state_tensor[list(state)] = True
                    matches = masked.eq(state_tensor).all(-1)
                    if strategy == "dependency_only":
                        chosen = dependency.solve(state, schedule[step:])[1][0]
                        allowed &= ~matches[..., None] | (
                            group_tensor == torch.tensor(chosen, device=device)
                        ).all(-1)
                    else:
                        for index, group in enumerate(groups):
                            if set(group).issubset(state):
                                rest = tuple(i for i in state if i not in group)
                                cost = dependency.solve(rest, schedule[step + 1 :])[0]
                                future[..., index] = torch.where(matches, cost, future[..., index])
            if strategy == "random":
                noise = torch.rand(allowed.shape, generator=generator, device=device)
                chosen = noise.masked_fill(~allowed, -1).argmax(-1)
                allowed &= torch.arange(len(groups), device=device) == chosen[..., None]
            if strategy == "confidence_preselect":
                # Choose positions independently in each parent, before token search.
                # Stable sorting breaks equal-confidence ties by position index.
                confidence = logp.max(-1).values.masked_fill(~masked, float("-inf"))
                positions = confidence.argsort(descending=True, stable=True)[..., :size]
                chosen_mask = torch.zeros_like(masked).scatter(2, positions, True)
                allowed &= chosen_mask[:, :, group_tensor].all(-1)
            if size == 1:
                # Original [parent, position, vocabulary] layout preserves CPD tie order.
                values = logp
                tokens = torch.arange(vocab, device=device).view(1, 1, 1, vocab, 1)
                tokens = tokens.expand(batch_size, active, len(groups), -1, -1)
                costs = completed[..., None] + group_cost
                candidate_groups = group_tensor.expand(batch_size, active, -1, -1)
            else:
                # Every branch has the same number of masked positions. Compact only
                # admissible groups before forming Cartesian products (especially
                # important for the final group and the preselected strategies).
                group_count = (
                    1
                    if strategy in ("dependency_only", "random", "confidence_preselect")
                    else comb(sum(schedule[step:]), size)
                )
                group_index = allowed.long().argsort(descending=True, stable=True)[
                    ..., :group_count
                ]
                candidate_groups = group_tensor[group_index]
                positions = candidate_groups.reshape(batch_size, active, -1)
                per_group = logp.gather(2, positions[..., None].expand(-1, -1, -1, vocab))
                per_group = per_group.reshape(-1, size, vocab)
                values, tokens = combine_remaining_topk(
                    per_group, candidate_budget, candidate_budget
                )
                values = values.reshape(batch_size, active, group_count, -1)
                tokens = tokens.reshape(batch_size, active, group_count, -1, size)
                costs = completed[..., None] + group_cost[group_index]
                future = future.gather(2, group_index)
                allowed = allowed.gather(2, group_index)
            group_count = values.size(2)
            count = values.size(-1)
            probability = prob[..., None, None] + values
            select = probability
            if strategy == "dependency_aware" and dependency_lambda:
                select = probability - dependency_lambda * (costs + future)[..., None]
            select = select.masked_fill(~allowed[..., None], float("-inf"))
            selection, indices = select.reshape(batch_size, -1).topk(beam_width)
            parents = indices // (group_count * count)
            group_indices = indices // count % group_count
            rows = torch.arange(batch_size, device=device)[:, None]
            prob = probability.reshape(batch_size, -1).gather(1, indices)
            completed = costs.expand(-1, -1, group_count)[rows, parents, group_indices]
            ids = ids[rows, parents].clone()
            chosen_tokens = tokens[rows, parents, group_indices, indices % count]
            ids.scatter_(2, candidate_groups[rows, parents, group_indices], chosen_tokens)
        if return_details:
            trace.append(
                {
                    "before": old_ids.clone(),
                    "after": ids.clone(),
                    "parents": parents.clone(),
                    "probability": prob.clone(),
                    "selection": selection.clone(),
                    "completed_dependency": completed.clone(),
                }
            )
    sids = post_select(ids, prob, tokenizer, topk)
    if return_details:
        return DecodeResult(sids, ids, prob, selection, completed, trace)
    return sids
