from __future__ import annotations

from pathlib import Path

import torch

from .catalog import rank_scores
from .optimization import backward_objective


class SETAdapter:
    full_batch_objective = True

    def __init__(self, profile, data, device, cf, audio, base_model: Path):
        from reproduced.setrec.model import create_model

        self.profile, self.data, self.device = profile, data, device
        params, architecture = profile["parameters"], profile["architecture"]
        settings = {
            "n_cf": 1,
            "n_sem": params["semantic_queries"],
            "n_query": 1 + params["semantic_queries"],
            "alpha": params["alpha"],
            "layers": architecture["projection_layers"],
            "dropout_prob": architecture["projection_dropout"],
            "bn": False,
            "loss_type": architecture["loss_type"],
            "attention_mode": architecture["attention_mode"],
            "author_loss": True,
        }
        self.model = create_model(settings, cf, audio, base_model, device)
        self.assets = {"cf": cf.cpu(), "audio": audio.cpu()}

    def history_batch(self, histories, lengths=None):
        """Keep the release's batch-dynamic padding and prompt-relative positions."""
        if lengths is None:
            columns = torch.arange(histories.shape[1], device=histories.device)
            lengths = torch.where(histories.ne(0), histories.shape[1] - columns, 0).amax(1)
        length = max(2, int(lengths.max()))
        histories = histories[:, -length:]
        if histories.shape[1] < length:
            histories = torch.nn.functional.pad(histories, (length - histories.shape[1], 0))
        mask = histories.ne(0).repeat_interleave(self.model.n_query, dim=1).long()
        return histories, mask

    def objective(self, rows, update, total):
        del update, total
        ids, mask = self.history_batch(rows[:, :-1])
        labels = rows[:, -1:] - 1
        if ids.ne(0).any():
            loss = self.model(ids, mask, labels).loss
        else:
            # The release includes empty prefixes. Their item CE is defined,
            # but mean reconstruction error over no history vectors is not.
            # Keep the prompt-only CE and the empty auxiliary contribution zero.
            _, _, scores, _, _, _ = self.model.predict(ids, mask)
            scores = torch.cat(list(scores), dim=0)
            gold = labels.squeeze().repeat(1, self.model.n_query).squeeze()
            loss = self.model.criterion(scores, gold)
        return loss * len(rows), len(rows)

    def prepare_evaluation(self):
        from reproduced.setrec.retrieval import prepare_catalog

        prepare_catalog(self.model)

    def _predict(self, histories, k, lengths=None):
        from reproduced.setrec.retrieval import cached_scores

        histories, mask = self.history_batch(histories, lengths)
        scores = cached_scores(self.model, histories, mask, self.profile["parameters"]["beta"])
        return rank_scores(scores, self.data.catalog.tolist(), k)

    def recommend(self, histories, k):
        lengths = torch.tensor(
            [min(len(row), self.data.history) for row in histories], device=self.device
        )
        return self._predict(self.data.histories(histories, self.device), k, lengths)

    def configure_optimizer(self):
        params = self.profile["parameters"]
        return torch.optim.AdamW(
            self.model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
        )

    def backward_batch(self, rows, micro, update, total):
        return backward_objective(
            self.model, self.objective, rows, len(rows), update, total, self.device
        )
