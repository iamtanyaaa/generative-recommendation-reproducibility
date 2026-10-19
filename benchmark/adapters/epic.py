from __future__ import annotations

from copy import deepcopy

import torch

from ..native import ROOT
from .catalog import audit_sids
from .optimization import backward_objective


class EPICAdapter:
    full_batch_objective = True

    def __init__(self, profile, data, device, codes, *, stage="adapter", backbone=None):
        import yaml

        from reproduced.epic.model import (
            AuthorBackbone,
            AuthorEPIC,
            AuthorRecipe,
            EPICConfig,
            create_backbone,
        )

        self.profile, self.data, self.device = profile, data, device
        self.assets = {"codes": codes.cpu(), "stage": stage}
        params, architecture = profile["parameters"], profile["architecture"]
        self.sid_audit = audit_sids(
            codes, len(data.catalog), params["sid_positions"], params["codebook_size"]
        )
        source = (
            deepcopy(profile.get("source_settings"))
            if "source_settings" in profile
            else yaml.safe_load((ROOT / profile["source_config"]).read_text())
        )
        settings = {
            **source["backbone"],
            **architecture,
            "max_item_seq_len": data.history,
            "dropout_rate": architecture["dropout"],
            "his_mask_w": architecture["history_mask_weight"],
            "gen_steps": params["generation_steps"],
            "num_beams": params["beam_size"],
            "val_num_beams": params["beam_size"],
        }
        backbone = (
            backbone
            if backbone is not None
            else create_backbone(
                settings,
                [str(item) for item in data.catalog],
                codes,
                params["codebook_size"],
                torch.device(device),
            )
        )
        recipe = AuthorRecipe(**source["author_recipe"])
        adapter = {
            **source["adapter"],
            **{
                key: value
                for key, value in architecture.items()
                if key in EPICConfig.__dataclass_fields__
            },
            **{
                key: value
                for key, value in params.items()
                if key in EPICConfig.__dataclass_fields__
            },
            "hidden_dim": architecture["adapter_hidden_dim"],
        }
        self.model = (
            AuthorBackbone(backbone, recipe)
            if stage == "backbone"
            else AuthorEPIC(backbone, EPICConfig(**adapter), params["codebook_size"], recipe)
        ).to(device)
        self.stage, self.backbone, self.recipe = stage, backbone, recipe

    def objective(self, rows, update, total):
        del update, total
        loss = self.model({"input_ids": rows[:, :-1], "labels": rows[:, -1:]}).loss
        return loss * len(rows), len(rows)

    def _predict(self, histories, k):
        from reproduced.epic.model import generate_author
        from reproduced.epic.retrieval import ItemCatalog

        width = self.profile["parameters"]["beam_size"]
        if self.stage == "backbone":
            catalog = ItemCatalog(
                self.backbone.item_id2tokens[1:], self.profile["parameters"]["codebook_size"]
            )
            result = generate_author(self.backbone, catalog, histories, k, width, self.recipe)
        else:
            result = self.model.generate({"input_ids": histories}, k, width)
        return [
            [int(self.data.catalog[item - 1]) if item > 0 else -1 for item in row]
            for row in result.item_ids.cpu().tolist()
        ]

    def configure_optimizer(self):
        params = self.profile["parameters"]
        return torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=params["learning_rate"],
            weight_decay=params["weight_decay"],
        )

    def backward_batch(self, rows, micro, update, total):
        return backward_objective(
            self.model, self.objective, rows, len(rows), update, total, self.device
        )

    def prepare_evaluation(self) -> None:
        pass

    def recommend(self, histories, k):
        return self._predict(self.data.histories(histories, self.device), k)
