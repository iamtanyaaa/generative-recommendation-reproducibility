"""eSASRec binding for temporal training and catalog scoring."""

import torch

from ..training_data import TrainingData
from .catalog import rank_scores
from .optimization import backward_objective


class ESASAdapter:
    """Native LiGR model, uniform negatives and exact positive-CE normalization."""

    full_batch_objective = False

    def __init__(self, profile: dict, data: TrainingData, device: str):
        from reproduced.esasrec.model import ESASRec

        self.profile, self.data, self.device = profile, data, device
        settings = {**profile["parameters"], **profile["architecture"]}
        settings["max_history"] = data.history
        self.model = ESASRec(len(data.catalog), settings).to(device)
        self.model.initialize_training_weights()
        self.shared_items = None

    def begin_batch(self):
        # Native item dropout draws ONE catalog mask for the effective batch.
        # Re-drawing it for each microbatch changes cross-row correlations.
        self.shared_items = self.model.item_dropout(
            self.model.item_embedding(
                torch.arange(len(self.model.item_embedding.weight), device=self.device)
            )
        )

    def end_batch(self):
        self.shared_items = None

    def objective(self, rows: torch.Tensor, update: int, total: int):
        # Return a numerator and its native denominator. Summing these across
        # microbatches avoids averaging unequal padding/positive-loss counts.
        del update, total
        from torch.nn import functional as functional

        inputs = rows[:, :-1]
        targets = rows[:, 1:].masked_fill(inputs.eq(0), 0)
        negatives = torch.randint(
            1,
            len(self.data.catalog) + 1,
            (*targets.shape, self.profile["parameters"]["negatives"]),
            device=self.device,
        )
        candidates = torch.cat([targets[..., None], negatives], dim=-1)
        if self.shared_items is None:
            logits = self.model(inputs, candidates)
        else:
            sessions = self.model.encode(inputs, self.shared_items)
            logits = (self.shared_items[candidates] @ sessions.unsqueeze(-1)).squeeze(-1)
        logits = logits.clone()
        logits[:, :, [0, 1]] = logits[:, :, [1, 0]]
        losses = functional.cross_entropy(
            logits.transpose(1, 2), targets.ne(0).long(), ignore_index=0, reduction="none"
        ) * targets.ne(0)
        return losses.sum(), int(losses.gt(0).sum())

    def _predict(self, histories: torch.Tensor, k: int) -> list[list[int]]:
        scores = self.model.catalog_scores(histories)[:, 1:]
        return rank_scores(scores, self.data.catalog.tolist(), k)

    def configure_optimizer(self):
        params = self.profile["parameters"]
        return torch.optim.Adam(
            self.model.parameters(),
            lr=params["learning_rate"],
            betas=tuple(self.profile["architecture"]["betas"]),
            eps=1e-8,
            weight_decay=params["weight_decay"],
        )

    def backward_batch(self, rows, micro, update, total):
        self.begin_batch()
        try:
            return backward_objective(
                self.model,
                self.objective,
                rows,
                micro,
                update,
                total,
                self.device,
                shared_graph=True,
            )
        finally:
            self.end_batch()

    def prepare_evaluation(self) -> None:
        pass

    def recommend(self, histories, k):
        return self._predict(self.data.histories(histories, self.device), k)
