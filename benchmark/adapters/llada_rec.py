"""Temporal LLaDA-Rec binding preserving native left-padded next-item inputs."""

from types import SimpleNamespace

import torch

from reproduced.llada_rec.model import create_model

from .catalog import audit_sids, resolve_sids
from .optimization import backward_objective


class LLaDAAdapter:
    full_batch_objective = False

    def __init__(self, profile, data, device, codes, *, codebooks=None):
        from ..native import native_config, token_namespace

        self.profile, self.data, self.device = profile, data, device
        self.codes = codes.to(device)
        self.assets = {"codes": codes.cpu()}
        if codebooks is not None:
            self.assets["codebooks"] = codebooks.cpu()
        params = profile["parameters"]
        self.sid_audit = audit_sids(
            codes, len(data.catalog), params["sid_positions"], params["codebook_size"]
        )
        if not self.sid_audit["singleton_items"]:
            raise ValueError("No singleton catalog SIDs: generated tuples cannot identify any item")
        self.config = native_config(profile)
        self.config.update(
            device=device,
            accelerator=SimpleNamespace(is_main_process=True),
            his_mask_w=params["history_mask_weight"],
            gen_steps=params["generation_steps"],
            val_num_beams=params["beam_size"],
            num_beams=params["beam_size"],
        )
        dataset, tokenizer, self.tokens = token_namespace(
            codes, params["codebook_size"], data.history
        )
        self.model = create_model(self.config, dataset, tokenizer).to(device)

    def objective(self, rows, update, total):
        del update, total
        loss = self.model({"input_ids": rows[:, :-1], "labels": rows[:, -1:]}).loss
        return loss * len(rows), len(rows)

    def _predict(self, histories, k):
        beams = self.model.generate({"input_ids": histories, "split": "val"}, k)
        return resolve_sids(beams.cpu().tolist(), self.data.catalog.tolist(), self.tokens.tolist())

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

    def recommend(self, histories, k):
        return self._predict(self.data.histories(histories, self.device), k)
