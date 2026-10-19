"""Native LLaDA confidence/beam decoding for backbone evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from reproduced.epic.retrieval import ItemCatalog
from reproduced.llada_rec.decoding import (
    beam_search_step,
    get_transfer_index,
    prepare_beam_search_inputs,
)

if TYPE_CHECKING:
    from reproduced.llada_rec.model import LLaDARec


@dataclass
class RecommendationBatch:
    """Ranked item IDs/scores [B,k], SIDs [B,k,H], and batch diagnostics.

    Item ID -1 denotes an invalid or ambiguous SID. Such slots keep their rank.
    Timings are wall seconds with CUDA synchronization when explicitly enabled.
    """

    item_ids: Tensor
    scores: Tensor
    sids: Tensor
    trace: dict


@torch.no_grad()
def generate(
    backbone: LLaDARec,
    catalog: ItemCatalog,
    history_ids: Tensor,
    k: int,
    num_beams: int,
    measure_time: bool = False,
) -> RecommendationBatch:
    """Resolve one position per round, preserving the native beam score convention."""
    if not 1 <= k <= num_beams or backbone.gen_steps != backbone.tokenizer.n_digit:
        raise ValueError("Require 1 <= k <= beams and one transfer per SID position")
    if backbone.training:
        raise ValueError("Call eval() before recommendation")
    if backbone.posValidTokens.shape[1] < 2:
        raise ValueError("Native LLaDA beam expansion requires at least two positional codes")
    device = history_ids.device

    def clock() -> float:
        if not measure_time:
            return 0.0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    started = clock()
    history = backbone.item_id2tokens[history_ids].flatten(1)
    batch_size = len(history)
    inputs, attention, scores, offsets = prepare_beam_search_inputs(
        backbone, history, history.ne(0), batch_size, num_beams
    )
    timings = dict(
        model_prediction=0.0, posterior_conditioning=0.0, beam_search=0.0, sid_resolution=0.0
    )
    trace = dict(
        num_model_calls=0,
        num_decoding_rounds=backbone.gen_steps,
        num_active_states_per_round=[],
        num_candidates_considered=0,
        num_empty_support_states=0,
        num_conditional_states=0,
    )
    heads = backbone.tokenizer.n_digit
    for step in range(backbone.gen_steps):
        before = clock()
        outputs = backbone.llada_forward(inputs, attention.long())
        logits = outputs.logits / backbone.temperature
        timings["model_prediction"] += clock() - before
        trace["num_model_calls"] += 1
        trace["num_active_states_per_round"].append(
            batch_size if step == 0 else int(scores.gt(-1e9).sum())
        )
        trace["num_conditional_states"] += batch_size * num_beams
        before = clock()
        position = get_transfer_index(backbone, inputs, logits, 1).squeeze(-1)
        inputs, scores = beam_search_step(
            backbone, logits, inputs, position, scores, offsets, batch_size, num_beams
        )
        timings["beam_search"] += clock() - before
    sids = inputs[:, -heads:].reshape(batch_size, num_beams, heads)[:, :k]
    scores = scores.reshape(batch_size, num_beams)[:, :k]
    before = clock()
    item_ids, preimages = catalog.resolve(sids)
    earlier = torch.ones((k, k), dtype=torch.bool, device=device).tril(-1)
    duplicates = (item_ids[:, :, None].eq(item_ids[:, None, :]) & earlier).any(-1) & item_ids.gt(0)
    trace.update(
        num_invalid_sids=int(preimages.eq(0).sum()),
        num_ambiguous_sids=int(preimages.gt(1).sum()),
        num_duplicate_items=int(duplicates.sum()),
    )
    timings["sid_resolution"] += clock() - before
    if measure_time:
        timings["total"] = clock() - started
        trace["timings"] = timings
    return RecommendationBatch(item_ids, scores, sids, trace)
