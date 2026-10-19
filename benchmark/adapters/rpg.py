"""RPG's native dense/last-target windows and right-padded catalog scoring."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch.nn import functional as F

from ..native import native_config, token_namespace
from ..training_data import right_pad
from .catalog import audit_sids, rank_scores
from .optimization import backward_objective


class RPGAdapter:
    full_batch_objective = False

    def __init__(self, profile, data, device, codes, *, codebooks=None):
        from reproduced.rpg.model import RPG

        if profile.get("retrieval", "full_catalog") != "full_catalog":
            raise ValueError("Temporal RPG uses explicit full_catalog retrieval")
        self.profile, self.data, self.device = profile, data, device
        self.codes = codes.to(device)
        self.assets = {"codes": codes.cpu()}
        if codebooks is not None:
            self.assets["codebooks"] = codebooks.cpu()
        params = profile["parameters"]
        self.sid_audit = audit_sids(
            codes, len(data.catalog), params["sid_positions"], params["codebook_size"]
        )
        self.config = native_config(profile)
        self.config.update(device=device, accelerator=SimpleNamespace(is_main_process=True))
        dataset, tokenizer, _ = token_namespace(codes, params["codebook_size"], data.history)
        tokenizer.vocab_size -= 1
        dataset.split_data = {"train": {"item_seq": [(str(int(item)) for item in data.items)]}}
        self.model = RPG(self.config, dataset, tokenizer).to(device)

    def objective(self, rows, update, total):
        """Consume native [batch, history/labels, position] RPG windows."""
        del update, total
        history, labels = rows[:, 0].contiguous(), rows[:, 1].contiguous()
        lengths = history.ne(0).sum(1)
        count = int(labels.ne(-100).sum())
        loss = self.model(
            {
                "input_ids": history,
                "attention_mask": history.ne(0).long(),
                "seq_lens": lengths,
                "labels": labels,
            }
        ).loss
        return loss * count, count

    def recommend(self, histories, k):
        values = self.data.histories(histories, self.device)
        lengths = torch.tensor(
            [min(len(row), self.data.history) for row in histories], device=self.device
        )
        return self._predict(values, k, lengths=lengths)

    def _predict(self, histories, k, *, lengths=None):
        history, lengths = right_pad(histories, lengths)
        if bool(lengths.eq(0).any()):
            raise ValueError("RPG prediction requires a nonempty history span")
        outputs = self.model(
            {
                "input_ids": history,
                "attention_mask": history.ne(0).long(),
                "seq_lens": lengths,
            },
            return_loss=False,
        )
        states = outputs.final_states[
            torch.arange(len(history), device=history.device), lengths - 1
        ]
        states = F.normalize(states, dim=-1)
        embeddings = F.normalize(self.model.gpt2.wte.weight[1:-1], dim=-1)
        books = embeddings.view(
            self.codes.shape[1], self.profile["parameters"]["codebook_size"], -1
        )
        log_probs = (
            torch.einsum("bmd,mkd->bmk", states, books) / self.model.temperature
        ).log_softmax(-1)
        positions = torch.arange(self.codes.shape[1], device=self.device)[None, :]
        scores = torch.cat(
            [log_probs[:, positions, block].mean(-1) for block in self.codes.split(4096)], dim=1
        )
        return rank_scores(scores, self.data.catalog.tolist(), k)

    def configure_optimizer(self):
        params = self.profile["parameters"]
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=params["learning_rate"],
            weight_decay=params.get("weight_decay", 0.0),
        )

    def backward_batch(self, rows, micro, update, total):
        return backward_objective(
            self.model, self.objective, rows, micro, update, total, self.device
        )

    def prepare_evaluation(self) -> None:
        pass
