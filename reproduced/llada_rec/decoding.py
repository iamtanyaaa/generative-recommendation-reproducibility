from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def get_transfer_index(model, input_ids, logits, num_transfer_tokens):
    mask_index = input_ids == model.mask_token_id

    x0 = torch.argmax(logits, dim=-1)
    p = F.softmax(logits, dim=-1)
    x0_p = p.gather(index=x0.unsqueeze(-1), dim=-1).squeeze(-1)

    x0 = torch.where(mask_index, x0, input_ids)
    confidence = torch.where(mask_index, x0_p, -np.inf)

    _, transfer_index = torch.topk(confidence, k=num_transfer_tokens, dim=-1)

    return transfer_index


def generate(model, batch, n_return_sequences=1):
    if batch["split"] == "val":
        outputs = beam_search(model, batch, n_return_sequences, num_beams=model.val_num_beams)
    else:
        outputs = beam_search(model, batch, n_return_sequences, num_beams=model.num_beams)

    return outputs


def beam_search(model, batch, num_return_sequences=1, num_beams=1):
    assert num_beams >= num_return_sequences

    input_ids: torch.Tensor = model.item_id2tokens[batch["input_ids"]]
    input_ids = input_ids.reshape((input_ids.shape[0], -1))
    attention_mask: torch.Tensor = input_ids != 0

    batch_size = input_ids.shape[0]
    n_digit = model.tokenizer.n_digit

    # Prepare beam search inputs
    input_ids, attention_mask, beam_scores, beam_idx_offset = prepare_beam_search_inputs(
        model, input_ids, attention_mask, batch_size, num_beams
    )

    num_transfer_tokens = n_digit // model.gen_steps
    num_transfered = 0
    for i in range(model.gen_steps):
        if i == (model.gen_steps - 1):
            num_transfer_tokens = n_digit - num_transfered

        outputs = model.llada_forward(input_ids=input_ids, attention_mask=attention_mask.long())

        logits = outputs.logits
        logits = logits / model.temperature

        transfer_index = get_transfer_index(model, input_ids, logits, num_transfer_tokens)

        for j in range(num_transfer_tokens):
            input_ids, beam_scores = beam_search_step(
                model,
                logits,
                input_ids,
                transfer_index[:, j],
                beam_scores,
                beam_idx_offset,
                batch_size,
                num_beams,
            )

        num_transfered += num_transfer_tokens

    # (batch_size * num_beams, ) -> (batch_size * num_return_sequences, )
    selection_mask = torch.zeros(batch_size, num_beams, dtype=bool)
    selection_mask[:, :num_return_sequences] = True

    label_ids = input_ids[:, -n_digit:]
    label_ids = label_ids[selection_mask.view(-1), :].reshape(-1, num_return_sequences, n_digit)

    return label_ids


def beam_search_step(
    model,
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    transfer_index: torch.Tensor,
    beam_scores: torch.Tensor,
    beam_idx_offset: torch.Tensor,
    batch_size,
    num_beams,
):
    assert batch_size * num_beams == logits.shape[0]

    vocab_size = logits.shape[-1]
    next_token_logits = logits.gather(
        index=transfer_index.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, vocab_size), dim=1
    ).squeeze(1)

    # Calculate log softmax over the last dimension
    next_token_scores = F.log_softmax(next_token_logits, dim=-1)

    his_len = input_ids.shape[1] - model.tokenizer.n_digit
    valid_tokens = model.posValidTokens[transfer_index - his_len]

    valid_tokens = valid_tokens.masked_fill(valid_tokens == 0, model.mask_token_id)
    next_token_scores = next_token_scores.gather(index=valid_tokens, dim=1)
    next_token_scores = next_token_scores.masked_fill(valid_tokens == model.mask_token_id, -np.inf)
    vocab_size = next_token_scores.shape[-1]

    next_token_scores = next_token_scores + beam_scores[:, None].expand_as(next_token_scores)
    next_token_scores = next_token_scores.view(batch_size, num_beams * vocab_size)
    next_token_scores, next_tokens = torch.topk(
        next_token_scores, 2 * num_beams, dim=1, largest=True, sorted=True
    )

    next_indices = torch.div(next_tokens, vocab_size, rounding_mode="floor")
    next_tokens = next_tokens % vocab_size

    beam_scores = next_token_scores[:, :num_beams].reshape(-1)
    beam_next_tokens = next_tokens[:, :num_beams].reshape(-1)
    beam_idx = next_indices[:, :num_beams].reshape(-1)

    input_ids = input_ids[beam_idx + beam_idx_offset]
    transfer_index = transfer_index[beam_idx + beam_idx_offset]

    valid_tokens = model.posValidTokens[transfer_index - his_len]
    beam_next_tokens = valid_tokens.gather(index=beam_next_tokens.unsqueeze(1), dim=1).squeeze(1)

    x_index = torch.arange(input_ids.shape[0], device=input_ids.device)
    input_ids[x_index, transfer_index] = beam_next_tokens

    return input_ids, beam_scores


def prepare_beam_search_inputs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    batch_size,
    num_beams,
):
    beam_label_ids = (
        torch.ones(
            (batch_size * num_beams, model.tokenizer.n_digit),
            device=model.config["device"],
            dtype=torch.long,
        )
        * model.mask_token_id
    )
    input_ids = input_ids.repeat_interleave(num_beams, dim=0)
    all_input_ids = torch.cat([input_ids, beam_label_ids], dim=-1)

    beam_label_attention_mask = torch.ones_like(
        beam_label_ids, device=model.config["device"], dtype=torch.long
    )
    attention_mask = attention_mask.repeat_interleave(num_beams, dim=0)
    all_attention_mask = torch.cat([attention_mask, beam_label_attention_mask], dim=-1)

    beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=input_ids.device)
    beam_scores[:, 1:] = -1e9
    initial_beam_scores = beam_scores.view((batch_size * num_beams,))

    beam_idx_offset = (
        torch.arange(batch_size, device=model.config["device"]).repeat_interleave(num_beams)
        * num_beams
    )

    return all_input_ids, all_attention_mask, initial_beam_scores, beam_idx_offset
