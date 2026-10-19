from __future__ import annotations

from copy import deepcopy

import torch

from ..native import ROOT
from .catalog import audit_sids, resolve_sids
from .interface import BatchResult


class MaskAdapter:
    full_batch_objective = False

    def __init__(self, profile, data, device, codes):
        import yaml

        from reproduced.maskgr.model import create_model

        self.profile, self.data, self.device = profile, data, device
        params, architecture = profile["parameters"], profile["architecture"]
        suffix_size = profile["tokenizer"].get("collision_suffix_size", params["codebook_size"])
        self.sid_audit = audit_sids(
            codes,
            len(data.catalog),
            architecture["num_positions"],
            [params["codebook_size"]] * params["sid_positions"] + [suffix_size],
        )
        if not self.sid_audit["singleton_items"]:
            raise ValueError("No singleton catalog SIDs: generated tuples cannot identify any item")
        config = (
            deepcopy(profile.get("source_settings"))
            if "source_settings" in profile
            else yaml.safe_load((ROOT / profile["source_config"]).read_text())
        )
        config["model"].update(
            {
                key: architecture[key]
                for key in (
                    "num_positions",
                    "embedding_dim",
                    "n_heads",
                    "feedforward_dim",
                    "n_layers",
                )
            }
        )
        config["model"].update(
            vocab_size=params["codebook_size"],
            collision_suffix_size=suffix_size,
            dropout=params["dropout"],
        )
        config["loss"]["reduction"] = architecture["loss_reduction"]
        config["decoding"].update(
            beam_chunk_size=profile.get("runtime", {}).get("beam_chunk_size", 1),
            num_steps=params["generation_steps"],
            num_candidates=params["beam_size"],
            beam_score_dtype=architecture["beam_score_dtype"],
            unmasking_type=architecture["unmasking_type"],
            unmasking_temperature=architecture["unmasking_temperature"],
        )
        config["projection"] = architecture["projection"]
        self.model = create_model(config, codes).to(device)
        self.codes = codes.cpu()
        self.assets = {"codes": self.codes}

    def batch(self, rows, *, evaluate=False):
        from reproduced.maskgr.data import collate

        sequences = []
        for row in rows.cpu():
            if evaluate:
                active = row.ne(0).nonzero().flatten()
                row = row[int(active[0]) :] if len(active) else row[-1:]
                # Dummy target is masked by native collate before model access.
                codes = self.codes[(row - 1).clamp_min(0)].masked_fill(row[:, None].eq(0), -1)
                codes = torch.cat([codes, torch.zeros_like(codes[:1])])
            else:
                row = row[row.ne(0)]
                codes = self.codes[row - 1]
            sequences.append(codes.flatten())
        return collate(
            sequences,
            self.codes.shape[1],
            self.model.input_masking_token_id,
            evaluate=evaluate,
            max_tokens=self.profile["architecture"]["max_tokens"],
        )

    def backward_batch(self, rows, micro, update, total):
        del update, total
        from reproduced.maskgr.trainer import backward_batch

        value = backward_batch(self.model, self.batch(rows), micro)
        return None if value is None else BatchResult(value, 1)

    def _predict(self, histories, k):
        from reproduced.maskgr.data import move_batch
        from reproduced.maskgr.retrieval import recommend

        generated, _, _ = recommend(
            self.model, move_batch(self.batch(histories, evaluate=True), self.device)
        )
        offsets = self.model.position_offsets.cpu()
        return resolve_sids(
            generated[:, :k].cpu().tolist(),
            self.data.catalog.tolist(),
            (self.codes + offsets).tolist(),
        )

    def configure_optimizer(self):
        params = self.profile["parameters"]
        return torch.optim.AdamW(
            self.model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
        )

    def prepare_evaluation(self) -> None:
        pass

    def recommend(self, histories, k):
        return self._predict(self.data.histories(histories, self.device), k)
