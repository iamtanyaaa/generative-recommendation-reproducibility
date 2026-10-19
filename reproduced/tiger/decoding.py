from __future__ import annotations

import torch


@torch.no_grad()
def preference_beam_search(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, beam_size: int
) -> torch.Tensor:
    """Source HF generation: four new tokens, unconstrained, no EOS scoring afterwards."""
    output = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        num_beams=beam_size,
        num_return_sequences=beam_size,
        max_new_tokens=4,
        do_sample=False,
    )
    output = output[:, 1:5]
    if output.shape[1] < 4:
        output = torch.nn.functional.pad(output, (0, 4 - output.shape[1]))
    return output.reshape(len(input_ids), beam_size, 4)
