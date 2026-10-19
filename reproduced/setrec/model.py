from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5Tokenizer
from transformers.modeling_outputs import SequenceClassifierOutputWithPast

from .query_decoder import QT5
from .tokenizer import AE


def generate_position_ids(total_length, i, j, n, device=None):

    assert i + j < total_length, "i + j should be smaller than total_length"

    vector = torch.arange(total_length, dtype=torch.long, device=device)

    middle_mask = (vector >= i) & (vector < total_length - j)

    vector[middle_mask] = i + torch.div((vector[middle_mask] - i), n, rounding_mode="floor")
    return vector


def new_compute_bias(self, seq_length, key_length, device=None, **kwargs):

    if device is None:
        device = self.relative_attention_bias.weight.device

    context_position = generate_position_ids(
        seq_length, self.n_instruct, self.n_response, self.n_query, device=device
    )[:, None]
    memory_position = generate_position_ids(
        key_length, self.n_instruct, self.n_response, self.n_query, device=device
    )[None, :]

    relative_position = memory_position - context_position
    relative_position_bucket = self._relative_position_bucket(
        relative_position,
        bidirectional=(not self.is_decoder),
        num_buckets=self.relative_attention_num_buckets,
        max_distance=self.relative_attention_max_distance,
    )
    values = self.relative_attention_bias(relative_position_bucket)
    values = values.permute([2, 0, 1]).unsqueeze(0)
    return values


def get_position_ids_for_qdecoder(self, seq_length, key_length, device=None, **kwargs):
    context_position = torch.zeros(seq_length, dtype=torch.long, device=device)[:, None]
    memory_position = torch.zeros(key_length, dtype=torch.long, device=device)[None, :]
    relative_position = memory_position - context_position
    relative_position_bucket = self._relative_position_bucket(
        relative_position,
        bidirectional=(not self.is_decoder),
        num_buckets=self.relative_attention_num_buckets,
        max_distance=self.relative_attention_max_distance,
    )
    values = self.relative_attention_bias(relative_position_bucket)
    values = values.permute([2, 0, 1]).unsqueeze(0)
    return values


class T54Rec(nn.Module):
    def __init__(self, **args):
        super(T54Rec, self).__init__()
        self.args = args
        self.n_query = args["n_query"]
        self.n_cf = args["n_cf"]
        self.n_sem = args["n_sem"]
        self.alpha = args["alpha"]

        print("Initializing language decoder ...")

        # Loading the backbone must not shift the released head initialization.
        # In HF 4.41, the missing query Embedding has no generic initializer.
        # CPU loading initializes the QT5 root's shared matrix (then loads its
        # pretrained values); device_map loading keeps that matrix on meta.
        # Current HF additionally initializes missing Embeddings. Isolate its
        # RNG consumption and reproduce the released initialization below.
        mapped = self.args["device_map"]
        devices = [
            value
            for value in (mapped.values() if isinstance(mapped, dict) else [])
            if isinstance(value, int) or torch.device(value).type == "cuda"
        ]
        with torch.random.fork_rng(devices=devices):
            self.t5_model, loading = QT5.from_pretrained(
                self.args["base_model"],
                local_files_only=True,
                cache_dir=args["cache_dir"],
                device_map=mapped,
                n_query=self.args["n_query"],
                output_loading_info=True,
            )
        missing = set(loading["missing_keys"])
        if missing != {"decoder.query_emb.weight"} or loading["mismatched_keys"]:
            raise ValueError(f"Expected complete T5 backbone with only missing queries: {loading}")
        if mapped is None:
            torch.empty_like(self.t5_model.shared.weight, device="cpu").normal_(
                mean=0.0, std=self.t5_model.config.initializer_factor
            )

        if args.get("inference", None) is None:
            nn.init.normal_(self.t5_model.decoder.query_emb.weight.data, mean=0, std=0.02)

        self.t5_model.config.use_cache = False
        if args.get("attention_mode", "release") != "release":
            raise ValueError("SETRec supports only the released attention recipe")

        self.t5_tokenizer = T5Tokenizer.from_pretrained(
            self.args["base_model"],
            use_fast=False,
            local_files_only=True,
            cache_dir=args["cache_dir"],
        )
        self.t5_tokenizer.pad_token_id = 0
        self.t5_tokenizer.padding_side = "left"
        self.instruct_ids, self.instruct_mask = self.t5_tokenizer(
            self.args["instruction_text"][0],
            truncation=True,
            padding=False,
            return_tensors="pt",
            add_special_tokens=False,
        ).values()
        self.response_ids, self.response_mask = self.t5_tokenizer(
            self.args["instruction_text"][1],
            truncation=True,
            padding=False,
            return_tensors="pt",
            add_special_tokens=False,
        ).values()
        self.input_dim = args["input_dim"]
        print("instruction:", self.args["instruction_text"][0])
        print("response_split:", self.args["instruction_text"][1])

        self.replace_position_func()
        print("Language decoder initialized.")

        self.m_item = self.args["m_item"]
        self.emb_dim = self.t5_model.config.hidden_size

        padding_embed = torch.zeros(1, self.input_dim)
        concat_embed = torch.cat([padding_embed, self.args["input_embeds"]], dim=0)
        self.input_embeds = nn.ModuleList([nn.Embedding.from_pretrained(concat_embed, freeze=True)])

        self.input_proj = nn.Linear(self.input_dim, self.t5_model.config.hidden_size)

        if self.n_sem:
            self.tokenizer = AE(
                in_dim=args["in_dim"],
                e_dim=self.t5_model.config.hidden_size * (self.n_query - self.n_cf),
                layers=args["layers"],
                dropout_prob=args["dropout_prob"],
                bn=args["bn"],
                loss_type=args["loss_type"],
                item_feature=args["item_feature"],
            )

        self.criterion = nn.CrossEntropyLoss(reduction="mean")

    def replace_position_func(self):

        for layer in self.t5_model.encoder.block:
            layer.layer[0].SelfAttention.n_query = self.n_query
            layer.layer[0].SelfAttention.n_instruct = self.instruct_ids.shape[-1]
            layer.layer[0].SelfAttention.n_response = self.response_ids.shape[-1]
            layer.layer[0].SelfAttention.compute_bias = new_compute_bias.__get__(
                layer.layer[0].SelfAttention
            )

        for layer in self.t5_model.decoder.block:
            layer.layer[0].SelfAttention.compute_bias = get_position_ids_for_qdecoder.__get__(
                layer.layer[0].SelfAttention
            )
            layer.layer[1].EncDecAttention.compute_bias = get_position_ids_for_qdecoder.__get__(
                layer.layer[1].EncDecAttention
            )

    def tokenize_all(self):

        idx_tensor = torch.arange(self.m_item, dtype=torch.long).to(next(self.parameters()).device)
        self.tokenizer.item_feature = self.tokenizer.item_feature.to(idx_tensor.device)
        sem_input = self.tokenizer.item_feature[idx_tensor]
        sem_emb, recon_emb = self.tokenizer(sem_input)

        sem_emb = sem_emb.view(sem_emb.shape[0], self.n_sem, -1)

        self.all_sem = sem_emb.transpose(0, 1)
        return recon_emb

    def get_batch_sem(self, item_id, all_recon_emb):

        item_sem_token = torch.zeros(
            item_id.shape[0], item_id.shape[1], self.n_sem, self.emb_dim, dtype=self.all_sem.dtype
        ).to(next(self.parameters()).device)

        non_zero_mask = self.batch_nonzero_mask
        non_zero_ids = item_id[non_zero_mask]

        item_sem_token[non_zero_mask] = self.all_sem.transpose(0, 1)[non_zero_ids - 1]

        sem_input = self.tokenizer.item_feature[non_zero_ids - 1]
        recon_emb = all_recon_emb[non_zero_ids - 1]

        sem_emb = self.all_sem.transpose(0, 1)[non_zero_ids - 1]
        return sem_input, sem_emb, recon_emb, item_sem_token

    def predict(self, inputs_id, inputs_mask, inference=False):
        self.batch_nonzero_mask = inputs_id != 0

        if not inference and self.n_sem:
            self.recon_all = self.tokenize_all()

        x, unique_sem_emb, x_hat, item_sem_token = None, None, None, None

        if self.n_sem:
            x, unique_sem_emb, x_hat, item_sem_token = self.get_batch_sem(inputs_id, self.recon_all)

        bs = inputs_id.shape[0]
        instruct_embeds = self.t5_model.shared(
            self.instruct_ids.to(next(self.parameters()).device)
        ).expand(bs, -1, -1)
        response_embeds = self.t5_model.shared(
            self.response_ids.to(next(self.parameters()).device)
        ).expand(bs, -1, -1)
        answer_embeds = self.t5_model.decoder.query_emb(
            self.t5_model.decoder.query_input_ids.to(next(self.parameters()).device)
        ).expand(bs, -1, -1)

        instruct_mask = self.instruct_mask.to(next(self.parameters()).device).expand(bs, -1)
        response_mask = self.response_mask.to(next(self.parameters()).device).expand(bs, -1)

        inputs = self.input_proj(self.input_embeds[0](inputs_id))

        inputs = inputs.unsqueeze(-2)
        inputs = torch.cat([inputs, item_sem_token], dim=2) if self.n_sem else inputs
        inputs = inputs.view(bs, -1, self.t5_model.config.hidden_size)

        inputs = torch.cat([instruct_embeds, inputs, response_embeds], dim=1)
        attention_mask = torch.cat([instruct_mask, inputs_mask, response_mask], dim=1)
        assert (
            attention_mask.size()[0] == inputs.size()[0]
            and attention_mask.size()[1] == inputs.size()[1]
        )

        outputs = self.t5_model(
            inputs_embeds=inputs,
            attention_mask=attention_mask,
            decoder_inputs_embeds=answer_embeds,
            return_dict=True,
            output_hidden_states=True,
        )

        query_output = outputs.decoder_hidden_states[-1][:, -self.n_query :]
        output_emb = query_output.transpose(0, 1)

        if not inference:
            idx_tensor = torch.arange(self.m_item, dtype=torch.long).to(
                next(self.parameters()).device
            )
            self.all_cf = self.input_proj(self.input_embeds[0](idx_tensor + 1)).unsqueeze(0)

            mat = torch.cat([self.all_cf, self.all_sem], dim=0) if self.n_sem else self.all_cf
            mat = mat.transpose(1, 2)
            output = torch.bmm(output_emb, mat)
            return output_emb, outputs, output, x, unique_sem_emb, x_hat

        if inference:
            mat = torch.cat([self.all_cf, self.all_sem], dim=0) if self.n_sem else self.all_cf
            mat = mat.transpose(1, 2)
            output = torch.bmm(output_emb, mat)
            weight = self.beta[:, None, None].to(self.t5_model.device)
            score = torch.sum(output * weight, dim=0).squeeze()
            return outputs, score, x, unique_sem_emb, x_hat

    def forward(self, inputs, inputs_mask, labels):
        _, outputs, scores, x, _, x_hat = self.predict(inputs, inputs_mask)

        loss = None
        logits = None
        if labels is not None:
            scores = torch.cat([_ for _ in scores], dim=0)
            all_item_gold = labels.squeeze().repeat(1, self.n_query).squeeze()
            loss = self.criterion(scores, all_item_gold)

            loss_ae = 0
            if self.n_sem and (x.numel() or self.args.get("author_loss", False)):
                loss_ae = F.mse_loss(x, x_hat, reduction="mean")

            loss += self.alpha * loss_ae

        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
        )


def create_model(
    settings: dict,
    cf_embeddings: torch.Tensor,
    semantic_embeddings: torch.Tensor,
    base_model: str | Path,
    device: str = "cpu",
    *,
    author_device_map: bool = False,
) -> T54Rec:
    """Load a local T5 checkpoint/tokenizer; embedding row i represents item i+1."""
    if (
        cf_embeddings.ndim != 2
        or semantic_embeddings.ndim != 2
        or len(cf_embeddings) != len(semantic_embeddings)
    ):
        raise ValueError("CF and semantic embeddings must be aligned [items, dimensions] matrices")
    if (
        settings["n_cf"] != 1
        or settings["n_sem"] < 1
        or settings["n_query"] != 1 + settings["n_sem"]
    ):
        raise ValueError("This source profile requires one CF query and n_sem semantic queries")
    return T54Rec(
        **settings,
        base_model=str(base_model),
        cache_dir=None,
        device_map={
            "": torch.device(device).index if torch.device(device).type == "cuda" else "cpu"
        }
        if author_device_map
        else None,
        input_embeds=cf_embeddings.cpu().float(),
        item_feature=semantic_embeddings.cpu().float(),
        input_dim=cf_embeddings.shape[1],
        in_dim=semantic_embeddings.shape[1],
        m_item=len(cf_embeddings),
        instruction_text=["What would user be likely to purchase next after buying items", "?;"],
    ).to(device)
