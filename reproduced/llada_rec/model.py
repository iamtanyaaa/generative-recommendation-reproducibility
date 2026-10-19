from __future__ import annotations

from dataclasses import dataclass
from logging import getLogger
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import torch.nn as nn

from reproduced.llada_rec.backbone import LLaDAConfig, LLaDAModelLM
from reproduced.llada_rec.backbone.modeling_llada import (
    CausalLMOutputWithPast,
    ModuleType,
    init_weights,
)
from reproduced.llada_rec.utils import log

if TYPE_CHECKING:
    from reproduced.llada_rec.data import AmazonReviews2023
    from reproduced.llada_rec.tokenizer import LLaDARecTokenizer


@dataclass
class LLaDARecOutPut:
    loss: torch.Tensor
    his_mask_loss: torch.Tensor
    target_mask_loss: torch.Tensor


class LLaDARec(nn.Module):
    def __init__(self, config: dict, dataset: AmazonReviews2023, tokenizer: LLaDARecTokenizer):
        super().__init__()
        self.config = config
        self.dataset = dataset
        self.tokenizer = tokenizer

        self.logger = getLogger()

        self.item_id2tokens = self._map_item_tokens().to(self.config["device"])
        self.posValidTokens = self.get_posValidToken().to(self.config["device"])

        self.mask_token_id = tokenizer.mask_token
        lladaconfig = LLaDAConfig(
            activation_type=config["activation_type"],
            attention_dropout=config["dropout_rate"],
            bias_for_layer_norm=config["bias_for_layer_norm"],
            block_type=config["block_type"],
            d_model=config["d_model"],
            mlp_ratio=config["mlp_ratio"],
            embedding_dropout=config["dropout_rate"],
            init_fn=config["init_fn"],
            layer_norm_type=config["layer_norm_type"],
            max_sequence_length=(config["max_item_seq_len"] + 1) * self.tokenizer.n_digit,
            n_heads=config["n_heads"],
            n_kv_heads=config["n_kv_heads"],
            n_layers=config["n_layers"],
            residual_dropout=config["dropout_rate"],
            rope=config["rope"],
            rope_theta=config["rope_theta"],
            weight_tying=config["weight_tying"],
            vocab_size=tokenizer.vocab_size,
            embedding_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.padding_token,
            eos_token_id=tokenizer.eos_token,
            mask_token_id=self.mask_token_id,
        )

        self.llada = LLaDAModelLM(lladaconfig)

        self.item_pos_emb = nn.Embedding(
            num_embeddings=config["max_item_seq_len"] + 1, embedding_dim=config["d_model"]
        )
        init_weights(self.llada.model.config, self.item_pos_emb, type_of_module=ModuleType.emb)

        self.temperature = self.config["temperature"]
        self.log("scale logits by temperature: {}".format(self.temperature))

        self.loss_fct = torch.nn.CrossEntropyLoss(
            ignore_index=tokenizer.ignored_label, reduction="none"
        )
        self.his_mask_w = self.config["his_mask_w"]

        self.gen_steps = config["gen_steps"]

        self.val_num_beams = config["val_num_beams"]
        self.log(f"using num beams: {self.val_num_beams} for validation")
        self.num_beams = config["num_beams"]

    def _map_item_tokens(self) -> torch.Tensor:
        """
        Maps item tokens to their corresponding item IDs.

        Returns:
            item_id2tokens (torch.Tensor): A tensor of shape (n_items, n_digit) where each row represents the semantic IDs of an item.
        """
        item_id2tokens = torch.zeros(
            (self.dataset.n_items, self.tokenizer.n_digit), dtype=torch.long
        )
        for item in self.tokenizer.item2tokens:
            item_id = self.dataset.item2id[item]
            item_id2tokens[item_id] = torch.LongTensor(self.tokenizer.item2tokens[item])
        return item_id2tokens

    def get_posValidToken(self) -> torch.Tensor:
        posValidTokens = {}

        for item in self.tokenizer.item2tokens:
            cur_tokens = self.tokenizer.item2tokens[item]
            for pos in range(len(cur_tokens)):
                if pos not in posValidTokens.keys():
                    posValidTokens[pos] = set()
                posValidTokens[pos].add(cur_tokens[pos])
        max_token_num = 0

        for pos in posValidTokens:
            posValidTokens[pos] = sorted(list(posValidTokens[pos]))
            max_token_num = max(max_token_num, len(posValidTokens[pos]))

        posValidTokens_pt = torch.zeros((len(posValidTokens), max_token_num), dtype=torch.long)

        for pos in posValidTokens:
            posValidTokens_pt[pos, : len(posValidTokens[pos])] = torch.LongTensor(
                posValidTokens[pos]
            )

        return posValidTokens_pt

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(
            p.numel() for p in self.llada.get_input_embeddings().parameters() if p.requires_grad
        )
        return (
            f"#Embedding parameters: {emb_params}\n"
            f"#Non-embedding parameters: {total_params - emb_params}\n"
            f"#Total trainable parameters: {total_params}\n"
        )

    def add_item_pos_emb(self, input_ids: torch.Tensor) -> torch.Tensor:
        item_seq_len = input_ids.shape[1] // self.tokenizer.n_digit
        item_pos_idx = torch.arange(item_seq_len, device=input_ids.device)

        token_pos_idx = item_pos_idx.repeat_interleave(repeats=self.tokenizer.n_digit, dim=0)

        token_pos_emb = self.item_pos_emb(token_pos_idx)
        token_pos_emb = token_pos_emb.unsqueeze(0).expand((input_ids.shape[0], -1, -1))

        input_embeds = self.llada.model.transformer.wte(input_ids)

        return input_embeds + token_pos_emb

    def llada_forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
    ) -> CausalLMOutputWithPast:
        inputs_embeds = self.add_item_pos_emb(input_ids)
        input_ids = None

        return self.llada(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            attention_bias=attention_bias,
            output_hidden_states=True,
        )

    def his_mask_loss(
        self,
        input_tokens,
        input_attention_mask,
    ) -> CausalLMOutputWithPast:
        masked_input_tokens, masked_indices, p_mask = self.get_masked_seqs(
            input_tokens, input_attention_mask
        )

        outputs = self.llada_forward(
            input_ids=masked_input_tokens, attention_mask=input_attention_mask.long()
        )

        logits = outputs.logits
        logits = logits / self.temperature

        input_tokens = input_tokens.masked_fill(~input_attention_mask, self.tokenizer.ignored_label)

        token_loss = (
            self.loss_fct(logits[masked_indices], input_tokens[masked_indices])
            / p_mask[masked_indices]
        )
        loss = token_loss.sum() / (input_tokens.shape[0] * input_tokens.shape[1])
        outputs.loss = loss

        return outputs

    def target_mask_loss(
        self,
        input_tokens,
        input_attention_mask,
        label_tokens,
        label_attention_mask,
    ) -> CausalLMOutputWithPast:

        masked_label_tokens, masked_indices, p_mask = self.get_masked_seqs(
            label_tokens, label_attention_mask, is_target=True
        )

        final_inputs_ids = torch.cat([input_tokens, masked_label_tokens], dim=1)
        final_attention_mask = torch.cat([input_attention_mask, label_attention_mask], dim=1)

        outputs = self.llada_forward(
            input_ids=final_inputs_ids, attention_mask=final_attention_mask.long()
        )

        logits = outputs.logits
        logits = logits[:, -masked_label_tokens.shape[1] :, :]

        logits = logits / self.temperature

        label_tokens = label_tokens.masked_fill(~label_attention_mask, self.tokenizer.ignored_label)

        token_loss = (
            self.loss_fct(logits[masked_indices], label_tokens[masked_indices])
            / p_mask[masked_indices]
        )
        loss = token_loss.sum() / (label_tokens.shape[0] * label_tokens.shape[1])
        outputs.loss = loss

        return outputs

    def forward(self, batch: dict):
        input_tokens = self.item_id2tokens[batch["input_ids"]]
        input_tokens = input_tokens.reshape((input_tokens.shape[0], -1))
        input_attention_mask = input_tokens != 0

        assert "labels" in batch, "The batch must contain the labels."
        label_tokens = self.item_id2tokens[batch["labels"].squeeze(1)]
        label_tokens = label_tokens.reshape((label_tokens.shape[0], -1))
        label_attention_mask = torch.ones_like(label_tokens, device=label_tokens.device).bool()

        his_inputs = torch.cat([input_tokens, label_tokens], dim=1)
        his_attention_mask = torch.cat([input_attention_mask, label_attention_mask], dim=1)
        his_outputs = self.his_mask_loss(his_inputs, his_attention_mask)
        his_loss = his_outputs.loss

        target_outputs = self.target_mask_loss(
            input_tokens, input_attention_mask, label_tokens, label_attention_mask
        )
        target_loss = target_outputs.loss

        loss = target_loss + self.his_mask_w * his_loss

        return LLaDARecOutPut(loss=loss, his_mask_loss=his_loss, target_mask_loss=target_loss)

    def get_masked_seqs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        is_target: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if is_target:
            return self.get_masked_targets(input_ids, attention_mask)
        else:
            return self.get_masked_seqs_his(input_ids, attention_mask)

    def get_masked_seqs_his(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, sequence_length = input_ids.shape

        masked_num = torch.randint(
            low=0,
            high=self.tokenizer.n_digit + 1,
            size=(batch_size, sequence_length // self.tokenizer.n_digit),
            device=input_ids.device,
        )

        masked_prob = masked_num / self.tokenizer.n_digit
        masked_prob = torch.repeat_interleave(masked_prob, self.tokenizer.n_digit, dim=1)

        masked_indices = (
            torch.rand((batch_size, sequence_length), device=input_ids.device) < masked_prob
        )

        noisy_batch = torch.where(masked_indices, self.mask_token_id, input_ids)

        noisy_batch = noisy_batch.masked_fill(~attention_mask, 0)
        masked_indices = masked_indices.masked_fill(~attention_mask, False)

        return noisy_batch, masked_indices, masked_prob

    def get_masked_targets(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, sequence_length = input_ids.shape

        mask_num = torch.randint(
            1, self.tokenizer.n_digit + 1, (batch_size,), device=input_ids.device
        )
        p_mask = mask_num / self.tokenizer.n_digit

        rand_scores = torch.rand((batch_size, sequence_length), device=input_ids.device)
        rand_scores = rand_scores.masked_fill(attention_mask == 0, 2.0)
        sorted_idx = torch.argsort(rand_scores, dim=1)  # (b, l)

        sort_input_ids = input_ids.clone()
        sort_input_ids = sort_input_ids[torch.arange(batch_size).unsqueeze(1), sorted_idx]
        sort_mask_pos = (
            torch.arange(sequence_length, device=input_ids.device)[None, :] < mask_num[:, None]
        )
        sort_input_ids[sort_mask_pos] = self.mask_token_id

        masked_input_ids = input_ids.clone()
        masked_input_ids[torch.arange(batch_size).unsqueeze(1), sorted_idx] = sort_input_ids

        mask_positions = torch.zeros_like(input_ids, dtype=torch.bool)
        mask_positions[masked_input_ids == self.mask_token_id] = True

        return masked_input_ids, mask_positions, p_mask[:, None].repeat(1, sequence_length)

    def log(self, message, level="info"):
        return log(message, self.config["accelerator"], self.logger, level=level)

    def generate(self, batch, n_return_sequences=1):
        """Decode SID candidates with the native reveal and beam settings."""
        from .decoding import generate

        return generate(self, batch, n_return_sequences)


def create_model(
    config: dict, dataset: "AmazonReviews2023", tokenizer: "LLaDARecTokenizer"
) -> "LLaDARec":
    """Restore the native cache setting dropped by Transformers 5 config loading."""
    from reproduced.llada_rec.model import LLaDARec

    model = LLaDARec(config, dataset, tokenizer)
    # Native LLaDAConfig defaults to False; masked diffusion does not use a KV cache.
    model.llada.config.use_cache = False
    return model
