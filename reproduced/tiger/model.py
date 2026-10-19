"""A randomly initialized T5 encoder-decoder using TIGER's reported layer dimensions."""

from __future__ import annotations

from torch import nn
from transformers import T5Config, T5ForConditionalGeneration


def create_preference_model(
    settings: dict, codebooks=None, *, collision_suffix_size: int = 256
) -> T5ForConditionalGeneration:
    """Source T5 with an optional expanded suffix; the native default has EOS=1025."""
    import math

    import torch
    from torch import nn

    settings = dict(settings)
    initialize = settings.pop("initialize_codebooks")
    if not isinstance(collision_suffix_size, int) or collision_suffix_size < 256:
        raise ValueError("TIGER collision suffix vocabulary must contain at least 256 tokens")
    eos = 1 + 3 * 256 + collision_suffix_size
    config = T5Config(
        **settings,
        vocab_size=eos + 1,
        pad_token_id=0,
        decoder_start_token_id=0,
        eos_token_id=eos,
        use_cache=True,
    )
    config.tie_word_embeddings = True  # Source tie_weights YAML is not passed to T5Config.
    config._attn_implementation = "eager"
    model = T5ForConditionalGeneration(config)
    if initialize:
        if codebooks is None or codebooks.shape[:2] != (3, 256):
            raise ValueError("Decoder initialization requires this run's 3x256 RQ codebooks")
        dim = codebooks.shape[-1]
        positions = torch.arange(collision_suffix_size)[:, None]
        denominator = torch.pow(10000.0, 2 * torch.arange(dim // 2) / dim)
        suffix = torch.zeros(collision_suffix_size, dim)
        suffix[:, 0::2] = torch.sin(positions / denominator)
        suffix[:, 1::2] = torch.cos(positions / denominator)
        values = torch.cat([codebooks.cpu().flatten(0, 1), suffix])
        if dim == config.d_model:
            with torch.no_grad():
                model.shared.weight[1:eos].copy_(values)
        else:
            # Toys uses d_model=196, while RQ latents stay 128.
            shared = CodebookEmbedding(eos + 1, dim, config.d_model)
            nn.init.kaiming_uniform_(shared.up_proj.weight, a=math.sqrt(5))
            with torch.no_grad():
                shared.embedding.weight[1:eos].copy_(values)
            model.shared = shared
        model.encoder.embed_tokens = model.shared
        model.decoder.embed_tokens = model.shared
    return model


class CodebookEmbedding(nn.Module):
    """Source trainable input codebook projection; T5 output head remains separate here."""

    def __init__(self, vocabulary: int, latent_dim: int, model_dim: int):
        super().__init__()
        from torch import nn

        self.embedding = nn.Embedding(vocabulary, latent_dim)
        self.up_proj = nn.Linear(latent_dim, model_dim, bias=False)

    def forward(self, input_ids):
        return self.up_proj(self.embedding(input_ids))
