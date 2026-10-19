from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch.utils.checkpoint import checkpoint

from .data import SequentialModelInputData
from .loss import FullBatchCrossEntropyLoss
from .rotary_position_encoding import RotaryTransformerEncoder, RotaryTransformerEncoderLayer


class CheckpointedRotaryEncoder(RotaryTransformerEncoder):
    """Recompute training blocks without changing native math or dropout RNG."""

    def forward(
        self,
        src,
        mask=None,
        src_key_padding_mask=None,
        give_half_way_embedding=False,
        extract_lyr=4,
    ):
        if not self.training or not torch.is_grad_enabled():
            return super().forward(
                src, mask, src_key_padding_mask, give_half_way_embedding, extract_lyr
            )
        output = src
        if extract_lyr is None and give_half_way_embedding:
            extract_lyr = self.num_layers // 2
        for i, layer in enumerate(self.layers):
            output = checkpoint(
                layer,
                output,
                src_mask=mask,
                src_key_padding_mask=src_key_padding_mask,
                use_reentrant=False,
                preserve_rng_state=True,
            )
            if give_half_way_embedding and i == extract_lyr - 1:
                half_way_embedding = output
        if self.norm is not None:
            output = self.norm(output)
        return (output, half_way_embedding) if give_half_way_embedding else output


class DiscreteDiffusionModule(torch.nn.Module):
    """Module for discrete diffusion models."""

    def __init__(
        self,
        model: torch.nn.Module,
        loss_function: torch.nn.Module,
        num_hierarchies: int,
        vocab_size: int,
        embedding_dim: int,
        padding_token_id: int,
        positional_embedding: Optional[torch.nn.Module] = None,
        projection: Optional[bool] = True,
        codebooks: Optional[torch.Tensor] = None,
        diffusion_config: Optional[dict] = None,
        use_rotary_position_encoding: Optional[bool] = False,
        max_position_embeddings: Optional[int] = 2048,
        collision_suffix_size: int | None = None,
        **kwargs,
    ) -> None:

        super().__init__()
        self.model = model
        self.loss_function = loss_function

        self.positional_embedding = positional_embedding

        self.use_rotary_position_encoding = use_rotary_position_encoding

        self.transformed_codebooks = None
        self.diffusion_config = diffusion_config
        self.num_hierarchies = num_hierarchies
        self.projection = projection

        self.num_embeddings_per_hierarchy = vocab_size + 1
        self.embedding_dim = embedding_dim

        suffix_size = vocab_size if collision_suffix_size is None else collision_suffix_size
        if not isinstance(suffix_size, int) or suffix_size < vocab_size:
            raise ValueError("Collision suffix vocabulary cannot be smaller than semantic heads")
        sizes = [vocab_size] * (num_hierarchies - 1) + [suffix_size]
        sizes = torch.tensor(sizes, dtype=torch.long)
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), (sizes + 1).cumsum(0)[:-1]])
        # Retain a reserved row per head, including the native shared mask row.
        # Nonpersistent geometry buffers keep native checkpoint state keys unchanged.
        self.register_buffer("position_sizes", sizes, persistent=False)
        self.register_buffer("position_offsets", offsets, persistent=False)
        self.global_padding_token_id = int((sizes + 1).sum())

        self.masking_token_id = vocab_size
        self.input_masking_token_id = suffix_size
        self.padding_token_id = padding_token_id
        self.vocab_size = vocab_size

        self.codebooks = codebooks.t()
        assert self.codebooks.size(1) == num_hierarchies, self.codebooks.shape

        self.item_sid_embedding_table_encoder = torch.nn.Embedding(
            num_embeddings=self.global_padding_token_id + 1,
            embedding_dim=embedding_dim,
        )

    def forward(self, input: SequentialModelInputData):
        """Forward pass for the discrete diffusion model."""
        bs, seq_len = input.shape
        encoded_input = self.item_sid_embedding_table_encoder(input)

        inputs_emb = encoded_input
        new_padding_value = self.global_padding_token_id
        padding_mask = input == new_padding_value
        output = self.model(inputs_emb, src_key_padding_mask=padding_mask)

        return output / math.sqrt(self.embedding_dim)

    def model_step(
        self,
        model_input: torch.Tensor,
        label_data: torch.Tensor,
        fractions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for the discrete diffusion model.
        """
        masked_input = model_input.transformed_sequences["sequence_data"]
        labels = label_data.labels["sequence_data"]
        label_locations = label_data.label_location["sequence_data"]

        transformed_masked_input, transformed_labels = self.transform_input_and_labels(
            masked_input, labels, label_locations
        )
        masked_locations = transformed_masked_input == self.masking_token_id

        encoder_output = self.forward(transformed_masked_input)
        weights = 1.0 / fractions[torch.where(masked_locations)[0]]

        loss = self.loss_function(
            query_embeddings=encoder_output,
            key_embeddings=self.item_sid_embedding_table_encoder.weight,
            label_locations=label_locations,
            labels=transformed_labels,
            weights=weights,
        )

        denominator = (
            masked_input.shape[0]
            if self.loss_function.reduction == "example_mean"
            else torch.sum(weights)
        )
        avg_loss = loss / denominator
        return encoder_output, avg_loss

    def encoder_output_to_probabilities(self, encoder_output: torch.Tensor) -> torch.Tensor:
        """
        Convert encoder output to probabilities using dot product with embedding weights.
        """

        key_embeddings = self.item_sid_embedding_table_encoder.weight
        logits = torch.matmul(encoder_output, key_embeddings.t()) / self.loss_function.tau
        probabilities = torch.softmax(logits, dim=-1)
        return probabilities

    def project_generated_ids(self, generated_ids: torch.Tensor) -> torch.Tensor:
        """Delegate to the native retrieval implementation."""
        from .retrieval import project_generated_ids

        return project_generated_ids(self, generated_ids)

    def transform_input_and_labels(
        self, masked_input: torch.Tensor, labels: torch.Tensor, label_locations: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Transform both masked input and labels by applying hierarchical offsets.

        Args:
            masked_input: Input tensor with masked values
            labels: Target labels tensor
            label_locations: Tensor with shape [N, 2] where [:, 0] are batch indices
                           and [:, 1] are sequence positions

        Returns:
            Tuple of (transformed_masked_input, transformed_labels)
        """

        positions = torch.arange(masked_input.shape[1], device=self.device) % self.num_hierarchies
        is_mask = masked_input == self.input_masking_token_id
        is_padding = masked_input == self.padding_token_id
        invalid = (masked_input < 0) | (masked_input >= self.position_sizes[positions])
        if bool((invalid & ~is_mask & ~is_padding).any()):
            raise ValueError("masked_input contains invalid token IDs for its SID position")
        # Determine specials before applying offsets: suffix code 256 is a real item
        # code in the expanded variant, while global row 256 remains the shared mask.
        transformed_masked_input = masked_input + self.position_offsets[positions]
        transformed_masked_input = transformed_masked_input.masked_fill(
            is_mask, self.masking_token_id
        ).masked_fill(is_padding, self.global_padding_token_id)

        if labels is None or label_locations is None:
            return transformed_masked_input, None

        transformed_labels = labels.clone()
        if len(label_locations) > 0:
            seq_positions = label_locations[:, 1]

            label_offsets = self.position_offsets[seq_positions % self.num_hierarchies]
            transformed_labels += label_offsets.to(self.device)

        return transformed_masked_input, transformed_labels

    def get_expanded_candidates(
        self,
        cur_beam_candidate,
        cur_beam_values,
        num_candidates,
        num_mask_per_row,
        tokens_to_unmask,
        labels,
        label_locations,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Delegate to the native decoding implementation."""
        from .decoding import get_expanded_candidates

        return get_expanded_candidates(
            self,
            cur_beam_candidate,
            cur_beam_values,
            num_candidates,
            num_mask_per_row,
            tokens_to_unmask,
            labels,
            label_locations,
        )

    def beam_search_generation(
        self,
        model_input: torch.Tensor,
        label_data: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Delegate to the native decoding implementation."""
        from .decoding import beam_search_generation

        return beam_search_generation(self, model_input, label_data)

    def mask_input_and_labels(self, model_input, label_data):
        """
        Mask random fractions of positions in each row of input sequences.

        Args:
            model_input: Model input data containing sequences
            label_data: Label data containing labels and locations

        Returns:
            model_input, label_data: Modified input and label data with masking applied
        """
        input_seq = model_input.transformed_sequences["sequence_data"]

        batch_size, seq_len = input_seq.shape
        device = input_seq.device
        unpadded_positions = input_seq != self.padding_token_id

        fractions = (
            torch.rand(batch_size, device=device) * self.diffusion_config["max_mask_fraction"]
        )
        random_vals = torch.rand(batch_size, seq_len, device=device)
        mask_positions = random_vals < fractions.unsqueeze(1)
        unpadded_mask_positions = mask_positions & unpadded_positions

        masked_input = input_seq.clone()
        masked_input[unpadded_mask_positions] = self.input_masking_token_id

        labels = input_seq[unpadded_mask_positions]
        batch_indices, col_indices = torch.where(unpadded_mask_positions)
        label_locations = torch.vstack((batch_indices, col_indices)).t()

        model_input.transformed_sequences["sequence_data"] = masked_input
        label_data.labels["sequence_data"] = labels
        label_data.label_location["sequence_data"] = label_locations

        return model_input, label_data, fractions

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


def create_model(config: dict, sids: torch.Tensor) -> DiscreteDiffusionModule:
    """Keep the native backbone, embedding layout, loss and decoding settings."""
    settings = config["model"]
    layer = RotaryTransformerEncoderLayer(
        d_model=settings["embedding_dim"],
        nhead=settings["n_heads"],
        dim_feedforward=settings["feedforward_dim"],
        dropout=settings["dropout"],
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    encoder_type = (
        CheckpointedRotaryEncoder
        if config.get("runtime", {}).get("activation_checkpointing", False)
        else RotaryTransformerEncoder
    )
    backbone = encoder_type(encoder_layer=layer, num_layers=settings["n_layers"])
    return DiscreteDiffusionModule(
        model=backbone,
        loss_function=FullBatchCrossEntropyLoss(**config["loss"]),
        num_hierarchies=settings["num_positions"],
        vocab_size=settings["vocab_size"],
        collision_suffix_size=settings.get("collision_suffix_size"),
        embedding_dim=settings["embedding_dim"],
        padding_token_id=-1,
        codebooks=sids.t(),
        diffusion_config=config["decoding"],
        projection=config["projection"],
        use_rotary_position_encoding=True,
    )
