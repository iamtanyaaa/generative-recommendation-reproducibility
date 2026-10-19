"""DiffGRM's right-padded native SID batches and filtered confidence beams."""

from __future__ import annotations

from bisect import bisect_right
from types import SimpleNamespace

import numpy as np
import torch

from ..native import native_config, token_namespace
from ..training_data import TrainingData, right_pad
from .catalog import audit_sids, resolve_sids
from .optimization import backward_objective


class DiffGRMTrainingData(TrainingData):
    """Causal prefixes with native minimum history, across the entire temporal train split."""

    def __init__(self, root, history, *, min_history=2, fit_splits=("train",)):
        if not 1 <= min_history <= history:
            raise ValueError("DiffGRM minimum history must lie inside the history window")
        super().__init__(root, history, dense=False, fit_splits=fit_splits)
        self.min_history = min_history
        self.ends = np.cumsum(np.maximum(np.diff(self.offsets) - min_history, 0))
        if not len(self):
            raise ValueError("DiffGRM needs a user with sufficient training history")

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        user = bisect_right(self.ends, index)
        local = index - (int(self.ends[user - 1]) if user else 0)
        start = int(self.offsets[user])
        end = start + local + self.min_history + 1
        start = max(start, end - self.history - 1)
        row = torch.zeros(self.history + 1, dtype=torch.long)
        row[-(end - start) :] = torch.from_numpy(self.items[start:end].astype(np.int64))
        return row


class DiffGRMAdapter:
    full_batch_objective = False

    def __init__(self, profile, data, device, codes, *, codebooks=None):
        from reproduced.diffgrm.model import DIFF_GRM

        self.profile, self.data, self.device = profile, data, device
        self.codes = codes.to(device)
        self.assets = {"codes": codes.cpu()}
        if codebooks is not None:
            self.assets["codebooks"] = codebooks.cpu()
        self.table = torch.cat([torch.full_like(self.codes[:1], -1), self.codes])
        params = profile["parameters"]
        size, positions = params["codebook_size"], params["sid_positions"]
        self.sid_audit = audit_sids(codes, len(data.catalog), positions, size)
        if not self.sid_audit["singleton_items"]:
            raise ValueError("No singleton catalog SIDs: generated tuples cannot identify any item")
        self.config = native_config(profile)
        self.config.update(device=device, accelerator=SimpleNamespace(is_main_process=True))
        dataset, tokenizer, _ = token_namespace(codes, size, data.history)
        # Old checkpoint profiles lack sid_offset and retain their trained embedding rows.
        tokenizer.sid_offset = params.get("sid_offset", 1)
        if tokenizer.sid_offset not in {1, 3}:
            raise ValueError("DiffGRM supports native SID offset 3 or legacy checkpoint offset 1")
        if tokenizer.sid_offset == 3:
            tokenizer.pad_token, tokenizer.bos_token, tokenizer.eos_token = 0, 1, 2
            tokenizer.mask_token = -1
        tokenizer.vocab_size = positions * size + 3
        self.tokens = codes.cpu() + torch.arange(positions) * size + tokenizer.sid_offset
        tokenizer.item2tokens = {
            str(index + 1): row for index, row in enumerate(self.tokens.tolist())
        }
        lookup = {}
        for item, row in enumerate(codes.cpu().tolist(), 1):
            key = tuple(row)
            lookup[key] = item if key not in lookup else None
        tokenizer.codebooks_to_item_id = lambda row: lookup.get(tuple(row))
        self.config["guided_probe_kv"] = profile["architecture"]["ocn"]
        self.config["dedup_strategy"] = "simple"
        beam = params["beam_size"]
        self.config["vectorized_beam_search"] = {
            **self.config["vectorized_beam_search"],
            "beam_act": beam,
            "beam_max": beam,
            "val": {"beam_act": beam, "beam_max": beam},
            "test": {"beam_act": beam, "beam_max": beam},
            "top_k_final": 20,
        }
        self.model = DIFF_GRM(self.config, dataset, tokenizer).to(device)
        # Guided views have a constant masked-token denominator; random corruption does not.
        self.full_batch_objective = self.model.masking_strategy == "random"

    def batch(self, histories, *, targets=None, lengths=None):
        histories, _ = right_pad(histories, lengths)
        batch = {"history_sid": self.table[histories], "history_mask": histories.ne(0)}
        if targets is not None:
            batch.update(decoder_input_ids=self.table[targets], decoder_labels=self.table[targets])
        return batch

    def objective(self, rows, update, total):
        del update, total
        loss = self.model(self.batch(rows[:, :-1], targets=rows[:, -1])).loss
        return loss * len(rows), len(rows)

    def recommend(self, histories, k):
        values = self.data.histories(histories, self.device)
        lengths = torch.tensor(
            [min(len(row), self.data.history) for row in histories], device=self.device
        )
        return self._predict(values, k, lengths=lengths)

    def _predict(self, histories, k, *, lengths=None):
        self.config["current_split"] = "val"
        generated = self.model.generate(self.batch(histories, lengths=lengths), k)
        if isinstance(generated, tuple):
            generated = generated[0]
        return resolve_sids(
            generated.cpu().tolist(), self.data.catalog.tolist(), self.codes.cpu().tolist()
        )

    def configure_optimizer(self):
        params = self.profile["parameters"]
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=params["learning_rate"],
            weight_decay=params.get("weight_decay", 0.0),
        )

    def backward_batch(self, rows, micro, update, total):
        return backward_objective(
            self.model,
            self.objective,
            rows,
            len(rows) if self.full_batch_objective else micro,
            update,
            total,
            self.device,
        )

    def prepare_evaluation(self) -> None:
        pass
