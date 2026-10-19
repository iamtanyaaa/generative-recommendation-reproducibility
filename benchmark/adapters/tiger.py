"""Temporal Preference Discerning TIGER inputs and native beam postprocessing.

The benchmark trains the encoder from the first update. The release's initial
encoder-eval phase before its first validation remains a separate source quirk.
"""

import torch

from reproduced.tiger.model import create_preference_model

from .catalog import audit_sids, resolve_sids
from .optimization import backward_objective


class TIGERAdapter:
    full_batch_objective = False

    def __init__(self, profile, data, device, codes, *, codebooks=None):
        from ..native import native_config

        self.profile, self.data, self.device = profile, data, device
        self.codes = codes.to(device)
        self.assets = {"codes": codes.cpu()}
        if codebooks is not None:
            self.assets["codebooks"] = codebooks.cpu()
        self.table = torch.cat([torch.full_like(self.codes[:1], -1), self.codes])
        params = profile["parameters"]
        suffix_size = profile["tokenizer"].get("collision_suffix_size", params["codebook_size"])
        self.sid_audit = audit_sids(
            codes,
            len(data.catalog),
            params["sid_positions"] + 1,
            [params["codebook_size"]] * params["sid_positions"] + [suffix_size],
        )
        if not self.sid_audit["singleton_items"]:
            raise ValueError("No singleton catalog SIDs: generated tuples cannot identify any item")
        self.config = native_config(profile)
        self.offsets = torch.tensor([1, 257, 513, 769], device=device)
        settings = {**profile["architecture"], "dropout_rate": params["dropout"]}
        self.model = create_preference_model(
            settings, codebooks, collision_suffix_size=suffix_size
        ).to(device)
        self.eos_token_id = self.model.config.eos_token_id

    def tiger_inputs(self, histories, *, lengths=None):
        """Right-pad SID histories and append EOS after their complete event span.

        Raw temporal query lengths preserve cold items at either span boundary.
        Training can infer its span because its compact catalog contains every item.
        """
        output = torch.zeros(
            (len(histories), self.data.history * 4 + 1), dtype=torch.long, device=self.device
        )
        for row, history in enumerate(histories):
            if lengths is None:
                active = history.ne(0).nonzero().flatten()
                length = len(history) - int(active[0]) if len(active) else 0
            else:
                length = int(lengths[row])
            if length:
                history = history[-length:]
                tokens = (self.table[history] + self.offsets).masked_fill(history[:, None].eq(0), 0)
                output[row, : tokens.numel()] = tokens.flatten()
                output[row, tokens.numel()] = self.eos_token_id
            else:
                output[row, 0] = self.eos_token_id
        return output, output.ne(0)

    def objective(self, rows, update, total):
        del update, total
        inputs, mask = self.tiger_inputs(rows[:, :-1])
        labels = self.table[rows[:, -1]] + self.offsets
        labels = torch.cat([labels, torch.full_like(labels[:, :1], self.eos_token_id)], dim=1)
        loss = self.model(input_ids=inputs, attention_mask=mask, labels=labels).loss
        return loss * len(rows), len(rows)

    def recommend(self, histories, k):
        lengths = [min(len(row), self.data.history) for row in histories]
        return self._predict(self.data.histories(histories, self.device), k, lengths=lengths)

    def _predict(self, histories, k, *, lengths=None):
        from reproduced.tiger.decoding import preference_beam_search

        # Four generated SID tokens are scored; adding a fifth EOS changes ranking.
        width = max(k, self.profile["parameters"]["beam_size"])
        inputs, mask = self.tiger_inputs(histories, lengths=lengths)
        beams = preference_beam_search(self.model, inputs, mask, width).cpu().tolist()
        catalog = (self.codes + self.offsets).cpu().tolist()
        ranked = resolve_sids(beams, self.data.catalog.tolist(), catalog)
        # Source removes invalid IDs from the entire beam, without deduplicating.
        return [[item for item in row if item != -1][:k] or row[:k] for row in ranked]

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
