from typing import Tuple

import torch
from torch import nn


class ResidualQuantization(nn.Module):
    """Selected GRID forward computation with a single-process lifecycle."""

    def __init__(self, layers: nn.ModuleList, normalize_residuals: bool = True):
        super().__init__()
        self.quantization_layer_list = layers
        self.n_layers = len(layers)
        self.normalize_residuals = normalize_residuals
        self.track_residuals = True
        self.train_layer_wise = True
        self.current_layer = 0

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(
        self, embeddings: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the quantization layers.

        Args:
            embeddings: The input embeddings to quantize.
                Shape (batch_size, n_features)
        Returns:
            cluster_ids: The cluster ids assigned to the input items.
            all_residuals: The residuals at each layer, unless self.track_residuals is
                False, in which case this is None.
            quantized_embeddings: The full quantized embeddings after passing through
                all quantization layers. These are the sum of the quantized embeddings
                from each layer.
                  Shape (batch_size, n_features).
            quantization_loss: The total quantization loss value, summed across layers.
        """
        cluster_ids = []
        current_residuals = embeddings
        all_residuals = [] if self.track_residuals else None
        quantized_embeddings = torch.zeros_like(embeddings)
        quantization_loss = torch.tensor(0.0).to(self.device)

        for idx, layer in enumerate(self.quantization_layer_list):
            if self.normalize_residuals:
                current_residuals = nn.functional.normalize(
                    current_residuals, dim=-1
                )  # normalize along the feature dimension

            # Determine whether to train the current layer
            train_layer = False
            if self.training:
                # If we are training layer-wise, we only train the current layer.
                if self.train_layer_wise:
                    train_layer = idx == self.current_layer
                # If we are training all layers simultaneously, there are multiple cases
                else:
                    # If the current layer is already initialized, but not all layers
                    # are initialized, we do not train the current layer because the
                    # initialization of subsequent layers could require a special
                    # optimization step that should not be applied to
                    # already-initialized layers.
                    if (
                        self.quantization_layer_list[idx].is_initialized
                        and not self.quantization_layer_list[-1].is_initialized
                    ):
                        train_layer = False
                    # Otherwise, we always train the first layer, and train subsequent
                    # layers as long as the previous layer produced valid quantized
                    # embeddings, meaning it has been initialized or is currently in
                    # its initialization step.
                    elif idx == 0:
                        train_layer = True
                    elif (
                        self.quantization_layer_list[idx - 1].is_initialized
                        or self.quantization_layer_list[idx - 1].is_initial_step
                    ):
                        train_layer = True

            if train_layer:
                # We call model step inside forward because we need to get the
                # quantization layer's loss, which is computed in the model step
                layer_ids, layer_embeddings, layer_loss = layer.model_step(current_residuals)
                quantization_loss += layer_loss
            else:
                layer_ids, layer_embeddings = layer.predict_step(current_residuals)

            cluster_ids.append(layer_ids)  # batch_size
            quantized_embeddings = quantized_embeddings + layer_embeddings
            current_residuals = current_residuals - layer_embeddings
            if self.track_residuals:
                all_residuals.append(current_residuals)

        cluster_ids = torch.stack(cluster_ids, dim=-1)  # batch_size x n_layers
        all_residuals = torch.stack(all_residuals, dim=-1) if self.track_residuals else None

        return cluster_ids, all_residuals, quantized_embeddings, quantization_loss
