"""Native model composition for the explicitly named temporal benchmark variant."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]


def native_config(profile: dict) -> dict:
    import ast
    from copy import deepcopy

    import yaml

    if "resolved_native" in profile:
        return deepcopy(profile["resolved_native"])
    name = profile["model"]
    config = {}
    defaults = ROOT / "reproduced" / name / "defaults.yaml"
    if defaults.is_file():
        for section in yaml.safe_load(defaults.read_text()).values():
            config.update(section)
    config.update(yaml.safe_load((ROOT / profile["source_config"]).read_text()))
    config.update(profile["architecture"])
    config.update(profile["parameters"])
    params = profile["parameters"]
    config.update(
        max_item_seq_len=profile["max_history"],
        max_history_len=profile["max_history"],
        max_hist_len=profile["max_history"],
        n_codebook=params["sid_positions"],
        n_digit=params["sid_positions"],
    )
    if "dropout" in params:
        for key in ("resid_pdrop", "embd_pdrop", "attn_pdrop", "dropout_rate"):
            # RPG regularizes embeddings and attention; its released residual
            # dropout is independently zero. Keep an explicit native override.
            if name == "rpg" and key == "resid_pdrop":
                continue
            config[key] = params["dropout"]
    # Match native scalar conversion without executing config strings. PyYAML
    # reads unadorned scientific notation such as 1e-12 as a string.
    for key, value in config.items():
        if isinstance(value, str):
            try:
                config[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass
    return config


def token_namespace(codes: torch.Tensor, size: int, history: int):
    digits = codes.shape[1]
    tokens = codes.cpu() + torch.arange(digits) * size + 1
    dataset = SimpleNamespace(
        n_items=len(codes) + 1,
        item2id={str(index): index for index in range(1, len(codes) + 1)},
    )
    tokenizer = SimpleNamespace(
        n_digit=digits,
        codebook_size=size,
        codebook_sizes=[size] * digits,
        max_token_seq_len=history,
        eos_token=digits * size + 1,
        mask_token=digits * size + 2,
        padding_token=0,
        ignored_label=-100,
        vocab_size=digits * size + 3,
        item2tokens={str(index + 1): row for index, row in enumerate(tokens.tolist())},
    )
    return dataset, tokenizer, tokens
