"""Paper-equation RQ-VAE with nearest-neighbor codes and straight-through gradients."""

import torch
from torch import nn
from torch.nn import functional as F


# Adapted from Meta Preference Discerning, cf2d58f; see README.md.
class PreferenceMLP(nn.Module):
    """Source residual MLP, including Conv1d projections and default initialization."""

    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int, dropout: float):
        super().__init__()
        self.mlp_blocks = nn.ModuleList()
        self.residuals = nn.ModuleList()
        self.in_dropout = nn.Dropout(dropout)
        self.out_projection = nn.Linear(hidden_dims[-1], output_dim)
        for source, target in zip([input_dim, *hidden_dims[:-1]], hidden_dims):
            self.mlp_blocks.append(
                nn.Sequential(
                    nn.Linear(source, target), nn.LayerNorm(target), nn.ReLU(), nn.Dropout(dropout)
                )
            )
            self.residuals.append(nn.Conv1d(1, target, source, stride=source, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_dropout(x)
        for block, projection in zip(self.mlp_blocks, self.residuals):
            # Preserve batch dimension for a singleton tail batch (source uses squeeze()).
            x = block(x) + projection(x.unsqueeze(1)).squeeze(-1)
        return self.out_projection(x)


class PreferenceRQVAE(nn.Module):
    """Preference Discerning non-EMA RQ-VAE, with attached residual gradients."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        latent_dim: int,
        num_levels: int,
        codebook_size: int,
        dropout: float,
        commitment_weight: float,
    ):
        super().__init__()
        self.encoder = PreferenceMLP(input_dim, hidden_dims, latent_dim, dropout)
        self.codebooks = nn.ParameterList(
            [nn.Parameter(torch.zeros(codebook_size, latent_dim)) for _ in range(num_levels)]
        )
        self.decoder = PreferenceMLP(latent_dim, list(reversed(hidden_dims)), input_dim, dropout)
        self.commitment_weight = commitment_weight

    @torch.no_grad()
    def initialize(self, embeddings: torch.Tensor, seed: int) -> None:
        """K-means on the entire standardized catalog in train mode, before holdout."""
        from sklearn.cluster import KMeans

        residual = self.encoder(embeddings)
        for codebook in self.codebooks:
            centers = (
                KMeans(n_clusters=len(codebook), n_init="auto", random_state=seed)
                .fit(residual.cpu().numpy())
                .cluster_centers_
            )
            codebook.copy_(torch.as_tensor(centers, device=codebook.device))
            ids = torch.norm(residual[:, None] - codebook[None], dim=-1).argmin(-1)
            residual = residual - codebook[ids]

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.encoder(x)
        residual = latent
        residuals, values, codes = [], [], []
        for codebook in self.codebooks:
            residuals.append(residual)
            ids = torch.norm(residual[:, None] - codebook[None], dim=-1).argmin(-1)
            value = codebook[ids]
            values.append(value)
            codes.append(ids)
            # Source deliberately does not detach: later commitment losses update earlier books.
            residual = residual - value
        r, e = torch.stack(residuals, 1), torch.stack(values, 1)
        loss = F.mse_loss(r.detach(), e) + self.commitment_weight * F.mse_loss(r, e.detach())
        straight_through = latent + (e.detach().sum(1) - latent.detach())
        return straight_through, torch.stack(codes, -1), loss

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        quantized, codes, rq_loss = self.quantize(x)
        reconstruction = F.mse_loss(self.decoder(quantized), x)
        return {
            "loss": reconstruction + rq_loss,
            "reconstruction": reconstruction,
            "quantization": rq_loss,
            "codes": codes,
        }


@torch.no_grad()
def preference_catalog_codes(model: PreferenceRQVAE, embeddings: torch.Tensor) -> torch.Tensor:
    """Source uses one-based collision suffixes in first-encounter catalog order."""
    model.eval()
    codes = model.quantize(embeddings)[1].cpu()
    counts: dict[tuple[int, ...], int] = {}
    suffix = []
    for row in codes.tolist():
        key = tuple(row)
        counts[key] = counts.get(key, 0) + 1
        # Suffix 256 would overlap EOS after offset 769. Never silently accept it.
        if counts[key] >= len(model.codebooks[0]):
            raise ValueError("Collision suffix overlaps EOS; RQ-VAE must be retrained")
        suffix.append(counts[key])
    return torch.cat([codes, torch.tensor(suffix)[:, None]], 1)
