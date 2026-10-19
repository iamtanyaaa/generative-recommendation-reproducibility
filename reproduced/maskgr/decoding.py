"""MaskGR reveal policies and beam-state management."""

from __future__ import annotations

from itertools import product

import torch


def beam_probabilities(model, candidates):
    """Batch encoder work, retaining native per-beam sampling order downstream.

    Only masked positions need vocabulary logits. Chunking bounds activation memory;
    a chunk size of one retains the original full-position projection for audits.
    """
    size = model.diffusion_config.get("beam_chunk_size", 1)
    if not isinstance(size, int) or size < 1:
        raise ValueError("beam_chunk_size must be a positive integer")
    if size > 1 and model.training:
        raise ValueError("Batched beam decoding requires eval mode")
    batch, beams, length = candidates.shape
    for start in range(0, beams, size):
        chunk = candidates[:, start : start + size].transpose(0, 1).contiguous()
        count = chunk.shape[0]
        sequences = chunk.reshape(count * batch, length)
        mask = sequences == model.masking_token_id
        hidden = model.forward(sequences)
        if size == 1:
            probabilities = model.encoder_output_to_probabilities(hidden)[mask]
        else:
            probabilities = model.encoder_output_to_probabilities(hidden[mask])
        if model.diffusion_config["maskout_masking_token_prob_decoding"]:
            probabilities[:, model.masking_token_id] = 0.0
        probabilities = probabilities.reshape(count, batch, -1, probabilities.shape[-1])
        for offset in range(count):
            yield start + offset, probabilities[offset].flatten(0, 1)


def get_expanded_candidates(
    model,
    cur_beam_candidate,
    cur_beam_values,
    num_candidates,
    num_mask_per_row,
    tokens_to_unmask,
    labels,
    label_locations,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Expands the current beam candidates by enumerating combinations of
    top token predictions for a selected set of masked positions.

    For each beam entry:
    - Run the encoder on the current (partially-masked) sequence to get
      per-position probability distributions over the vocabulary.
    - Choose which masked positions to ``transfer`` (unmask) according to
      the configured `unmasking_type` (random, top-prob, left-to-right).
    - For the selected positions, take the `num_candidates` highest-prob
      tokens per position.
    - For each combination, construct a new sequence where the selected
      masked positions are filled with the chosen tokens, and compute the
      candidate score as the product of the per-token probabilities
      multiplied by the originating beam probability.

    Returns:
    - expanded_candidates: tensor shape (bs, cur_beam_size * num_combinations, seq_len)
      containing newly created sequences for every beam and candidate combo.
    - expanded_values: tensor shape (bs, cur_beam_size * num_combinations)
      holding the corresponding scores/probabilities.
    """

    bs, cur_beam_size, seq_len = cur_beam_candidate.shape
    num_combinations = num_candidates**tokens_to_unmask
    expanded_candidates = torch.zeros(
        (bs, cur_beam_size * num_combinations, seq_len),
        dtype=cur_beam_candidate.dtype,
        device=model.device,
    )
    expanded_values = torch.zeros(
        (bs, cur_beam_size * num_combinations),
        dtype=getattr(torch, model.diffusion_config.get("beam_score_dtype", "float16")),
        device=model.device,
    )
    if tokens_to_unmask > 1:
        assert model.diffusion_config["unmasking_type"] in ("left-to-right", "top-margin")

    for i, masked_probabilities in beam_probabilities(model, cur_beam_candidate):
        cur_seq = cur_beam_candidate[:, i, :]
        cur_mask = cur_seq == model.masking_token_id

        transfer_positions = torch.zeros_like(cur_mask, dtype=torch.bool, device=model.device)
        batch_indices, seq_indices = torch.where(cur_mask)

        if model.diffusion_config["unmasking_type"] == "random":
            random_offsets = torch.randint(
                0, num_mask_per_row, (bs, tokens_to_unmask), device=model.device
            )
        elif model.diffusion_config["unmasking_type"] == "top-margin":
            # Paper section 4.1: greedily reveal the most certain positions.
            top_two = masked_probabilities.topk(2, dim=-1).values
            margins = (top_two[:, 0] - top_two[:, 1]).reshape(bs, -1)
            random_offsets = margins.argsort(dim=1, descending=True, stable=True)[
                :, :tokens_to_unmask
            ]
        elif model.diffusion_config["unmasking_type"] == "top-prob":
            top_values = masked_probabilities.max(dim=-1).values.reshape(bs, -1)

            temperature = model.diffusion_config["unmasking_temperature"]
            logits = top_values / temperature
            probs = torch.softmax(logits, dim=1)
            random_offsets = torch.multinomial(probs, tokens_to_unmask)
        elif model.diffusion_config["unmasking_type"] == "left-to-right":
            random_offsets = (
                torch.arange(tokens_to_unmask, device=model.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bs, tokens_to_unmask)
                .clone()
            )

        selected_indices = (
            torch.arange(bs, device=model.device)[:, None] * num_mask_per_row + random_offsets
        )
        selected_indices = selected_indices.flatten()

        selected_batch_indices = batch_indices[selected_indices]
        selected_seq_indices = seq_indices[selected_indices]

        transfer_positions[selected_batch_indices, selected_seq_indices] = True
        transfer_index_t_s = transfer_positions[cur_mask]
        probs_at_transfer = masked_probabilities[transfer_index_t_s]
        probs_at_transfer = probs_at_transfer.reshape(bs, tokens_to_unmask, -1)

        assert num_candidates <= probs_at_transfer.shape[-1], (
            f"num_candidates {num_candidates} exceeds vocab size {probs_at_transfer.shape[-1]}"
        )
        topk_values, topk_indices = torch.topk(probs_at_transfer, num_candidates, dim=-1)
        candidate_combinations = list(product(range(num_candidates), repeat=tokens_to_unmask))

        combinations = torch.tensor(candidate_combinations, device=model.device)
        # Keep native beam-major/product order and the same per-beam random draws.
        positions = torch.arange(tokens_to_unmask, device=model.device)
        indices = topk_indices[:, positions, combinations]
        values = topk_values[:, positions, combinations]
        candidates = cur_seq[:, None, :].expand(-1, num_combinations, -1).clone()
        selected = transfer_positions.nonzero()[:, 1].reshape(bs, tokens_to_unmask)
        candidates.scatter_(2, selected[:, None, :].expand(-1, num_combinations, -1), indices)
        start = i * num_combinations
        expanded_candidates[:, start : start + num_combinations] = candidates
        expanded_values[:, start : start + num_combinations] = cur_beam_values[
            :, i, None
        ] * values.prod(dim=-1)

    return expanded_candidates, expanded_values


def beam_search_generation(
    model,
    model_input: torch.Tensor,
    label_data: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Performs beam search to generate candidate sequences from masked positions.

    Args:
        probabilities: Model output probabilities with shape (bs, seq_len, vocab_size)
        modified_masked_input: Input tensor with masked tokens
        num_candidates: Number of top candidates to keep during beam search

    Returns:
        Tuple containing:
            - generated_ids: Generated token sequences (bs, num_candidates, num_hierarchies)
            - beam_values: Final probability scores for each candidate (bs, num_candidates)
    """
    num_candidates = model.diffusion_config["num_candidates"]
    steps = model.diffusion_config["num_steps"]

    bs, seq_len = model_input.transformed_sequences["sequence_data"].shape
    generated_ids = torch.zeros(
        (bs, num_candidates, model.num_hierarchies), dtype=torch.long, device=model.device
    )

    label_locations = label_data.label_location["sequence_data"]
    batch_indices, seq_indices = label_locations[:, 0], label_locations[:, 1]
    transformed_masked_input, transformed_labels = model.transform_input_and_labels(
        model_input.transformed_sequences["sequence_data"],
        label_data.labels["sequence_data"],
        label_locations,
    )

    cur_beam_candidate = torch.zeros((bs, 1, seq_len), dtype=torch.long, device=model.device)
    cur_beam_values = torch.ones((bs, 1), dtype=torch.float32, device=model.device)
    cur_beam_candidate[:, 0, :] = transformed_masked_input

    num_mask_per_row = model.num_hierarchies
    if (
        "unmasking_nums" in model.diffusion_config
        and model.diffusion_config["unmasking_nums"] is not None
    ):
        steps = len(model.diffusion_config["unmasking_nums"])

    for j in range(steps):
        if (
            "unmasking_nums" in model.diffusion_config
            and model.diffusion_config["unmasking_nums"] is not None
        ):
            tokens_to_unmask = model.diffusion_config["unmasking_nums"][j]
        else:
            tokens_to_unmask = model.num_hierarchies // steps

        expanded_candidates, expanded_values = get_expanded_candidates(
            model,
            cur_beam_candidate,
            cur_beam_values,
            num_candidates,
            num_mask_per_row,
            tokens_to_unmask,
            transformed_labels,
            label_locations,
        )
        num_mask_per_row -= tokens_to_unmask

        topk_values, topk_indices = torch.topk(expanded_values, num_candidates, dim=-1)
        cur_beam_candidate = expanded_candidates.gather(
            1, topk_indices[:, :, None].expand(-1, -1, seq_len)
        )
        cur_beam_values = topk_values.to(torch.float32)

    for i in range(num_candidates):
        cur_seq = cur_beam_candidate[:, i, :]
        generated_ids_flatten = cur_seq[batch_indices, seq_indices]
        generated_ids[:, i, :] = generated_ids_flatten.reshape(-1, model.num_hierarchies)

    return generated_ids, cur_beam_values
