"""EPIC author release over the frozen LLaDA backbone.

See README.md for source and recipe details.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from reproduced.epic.retrieval import CandidateSupport, ItemCatalog, masked_softmax

if TYPE_CHECKING:
    from reproduced.epic.decoding import RecommendationBatch
    from reproduced.llada_rec.backbone.modeling_llada import CausalLMOutputWithPast
    from reproduced.llada_rec.model import LLaDARec


@dataclass(frozen=True)
class EPICConfig:
    """Adapter settings; architecture details absent from the paper use its release."""

    hidden_dim: int = 128
    candidate_budget: int = 128
    recent_k: int = 8
    posterior_temperature: float = 0.1
    history_temperature: float = 0.25
    item_loss_weight: float = 0.05
    sid_kernel_weight: float = 0.05
    sid_kernel_temperature: float = 0.1
    feedback_strength: float = 0.25
    feedback_clip: float = 8.0
    epsilon: float = 1e-12
    gate_hidden_dim: int = 32
    candidate_chunk_size: int = 64

    def __post_init__(self) -> None:
        for name in ("hidden_dim", "recent_k", "gate_hidden_dim", "candidate_chunk_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.candidate_budget < 2:
            raise ValueError("candidate_budget must be at least two")
        for name in (
            "posterior_temperature",
            "history_temperature",
            "sid_kernel_temperature",
            "feedback_clip",
            "epsilon",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("item_loss_weight", "sid_kernel_weight", "feedback_strength"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


def create_backbone(
    settings: dict, item_ids: list[str], codes: Tensor, codebook_size: int, device: torch.device
) -> LLaDARec:
    """Build the original LLaDA architecture from a fixed external SID mapping."""
    from types import SimpleNamespace

    from reproduced.llada_rec.model import create_model

    heads = codes.shape[1]
    tokens = codes + torch.arange(heads) * codebook_size + 1
    dataset = SimpleNamespace(
        n_items=len(item_ids) + 1, item2id={item: row + 1 for row, item in enumerate(item_ids)}
    )
    tokenizer = SimpleNamespace(
        n_digit=heads,
        vocab_size=heads * codebook_size + 3,
        padding_token=0,
        eos_token=heads * codebook_size + 1,
        mask_token=heads * codebook_size + 2,
        ignored_label=-100,
        item2tokens=dict(zip(item_ids, tokens.tolist())),
    )
    config = {**settings, "device": device, "accelerator": SimpleNamespace(is_main_process=True)}
    return create_model(config, dataset, tokenizer).to(device)


# Released tuple-simplex training and hybrid catalog decoding.


@dataclass(frozen=True)
class AuthorRecipe:
    soft_diffusion_strength: float = 0.35
    soft_diffusion_prob: float = 0.5
    soft_diffusion_neighbors: int = 4
    soft_view_consistency_w: float = 0.05
    soft_view_temperature: float = 1.0
    subset_resolved_tokens: int = 3
    catalog_decode_weight_min: float = 0.1
    catalog_decode_weight_max: float = 0.6

    def __post_init__(self) -> None:
        if not 0 <= self.soft_diffusion_strength <= 1 or not 0 <= self.soft_diffusion_prob <= 1:
            raise ValueError("Soft strength/probability must be in [0, 1]")
        if self.soft_diffusion_neighbors < 1 or self.soft_view_temperature <= 0:
            raise ValueError("Soft neighbors and view temperature must be positive")
        if self.soft_view_consistency_w < 0 or not 0 <= self.subset_resolved_tokens <= 4:
            raise ValueError("Invalid consistency weight or resolved-token count")
        if not 0 <= self.catalog_decode_weight_min <= self.catalog_decode_weight_max:
            raise ValueError("Invalid adaptive catalog fusion bounds")


def soft_embeddings(
    backbone: LLaDARec,
    tuples: Tensor,
    noisy: Tensor,
    masked: Tensor,
    probability: Tensor,
    recipe: AuthorRecipe,
) -> Tensor:
    """Label-free tuple-simplex corruption with shared group Dirichlet weights."""
    embedding = backbone.llada.get_input_embeddings()
    positions = masked.nonzero(as_tuple=False)
    if not positions.numel():
        return embedding(noisy)
    heads = tuples.shape[1]
    item_count = noisy.shape[1] // heads
    groups = positions[:, 0] * item_count + positions[:, 1] // heads
    unique, inverse = torch.unique(groups, sorted=True, return_inverse=True)
    selected = torch.rand(len(unique), device=noisy.device) < recipe.soft_diffusion_prob
    keep = selected[inverse]
    if not keep.any():
        return embedding(noisy)
    positions = positions[keep]
    _, inverse = torch.unique(unique[inverse[keep]], sorted=True, return_inverse=True)
    group_count = int(inverse.max()) + 1
    hierarchy = positions[:, 1] % heads
    neighbors = recipe.soft_diffusion_neighbors
    sampled = tuples[torch.randint(len(tuples), (group_count, neighbors), device=noisy.device)]
    codes = sampled[inverse].gather(2, hierarchy[:, None, None].expand(-1, neighbors, 1))
    candidates = embedding(codes.squeeze(-1))
    mass = -torch.log(
        torch.rand(group_count, neighbors, device=noisy.device, dtype=candidates.dtype).clamp_min(
            1e-6
        )
    )
    weights = mass / mass.sum(-1, keepdim=True)
    simplex = (candidates * weights[inverse, :, None]).sum(1).detach()
    strength = recipe.soft_diffusion_strength * (
        1 - probability[positions[:, 0], positions[:, 1]].clamp(0, 1)
    )
    hard = embedding(noisy[positions[:, 0], positions[:, 1]])
    replacement = (1 - strength[:, None]) * hard + strength[:, None] * simplex
    result = embedding(noisy).clone()
    result[positions[:, 0], positions[:, 1]] = replacement
    return result


def backbone_forward(
    backbone: LLaDARec, ids: Tensor, attention: Tensor, embeddings: Tensor | None = None
) -> CausalLMOutputWithPast:
    """Honor supplied soft embeddings before adding native item positions.

    The unchanged native LLaDA llada_forward discards its inputs_embeds argument;
    EPIC uses this local composition instead of modifying the shared baseline.
    """
    if embeddings is None:
        embeddings = backbone.llada.get_input_embeddings()(ids)
    position = torch.arange(ids.shape[1] // backbone.tokenizer.n_digit, device=ids.device)
    position = position.repeat_interleave(backbone.tokenizer.n_digit)
    return backbone.llada(
        input_ids=None,
        inputs_embeds=embeddings + backbone.item_pos_emb(position),
        attention_mask=attention.long(),
        output_hidden_states=True,
    )


def view_js(first: Tensor, second: Tensor, masked: Tensor, temperature: float) -> Tensor:
    first = (first[masked] / temperature).log_softmax(-1)
    second = (second[masked] / temperature).log_softmax(-1)
    mixture = torch.logaddexp(first, second) - math.log(2)
    return (
        0.5
        * (
            (first.exp() * (first - mixture)).sum(-1) + (second.exp() * (second - mixture)).sum(-1)
        ).mean()
    )


def recipe_losses(
    backbone, tuples: Tensor, batch: dict, recipe: AuthorRecipe, adapter: AuthorEPIC | None = None
):
    """Author ordering: history corruption/pass, target two views, item feedback."""
    history = backbone.item_id2tokens[batch["input_ids"]].flatten(1)
    labels = batch["labels"].reshape(-1)
    clean = backbone.item_id2tokens[labels]
    all_ids = torch.cat((history, clean), 1)
    valid = all_ids.ne(0)
    noisy, masked, probability = backbone.get_masked_seqs_his(all_ids, valid)
    embedded = soft_embeddings(backbone, tuples, noisy, masked, probability, recipe)
    output = backbone_forward(backbone, noisy, valid, embedded)
    history_loss = F.cross_entropy(
        (output.logits / backbone.temperature)[masked], all_ids[masked], reduction="none"
    )
    history_loss = (history_loss / probability[masked]).sum() / all_ids.numel()

    partial, masked, probability = backbone.get_masked_targets(clean, torch.ones_like(clean).bool())
    embedded = soft_embeddings(backbone, tuples, partial, masked, probability, recipe)
    ids = torch.cat((history, partial), 1)
    attention = torch.cat((history.ne(0), torch.ones_like(partial).bool()), 1)
    embedded = torch.cat((backbone.llada.get_input_embeddings()(history), embedded), 1)
    output = backbone_forward(backbone, ids, attention, embedded)
    logits = output.logits[:, -tuples.shape[1] :] / backbone.temperature
    objective = logits
    penalty = logits.new_zeros(())
    if recipe.soft_view_consistency_w:
        with torch.no_grad():
            embedded = soft_embeddings(backbone, tuples, partial, masked, probability, recipe)
            embedded = torch.cat((backbone.llada.get_input_embeddings()(history), embedded), 1)
            teacher = backbone_forward(backbone, ids, attention, embedded)
            teacher = teacher.logits[:, -tuples.shape[1] :] / backbone.temperature
        penalty = view_js(logits, teacher, masked, recipe.soft_view_temperature)
        objective = 0.5 * (logits + teacher)
    item_loss = logits.new_zeros(())
    frontier = masked.new_zeros((), dtype=torch.long)
    if adapter is not None:
        conditioned = adapter.refine_logits(
            objective, output.hidden_states[-1][:, -tuples.shape[1] :], partial, batch["input_ids"]
        )
        objective = conditioned.logits
        item_loss, frontier = adapter.item_loss(conditioned, labels, masked)
    # Without an item adapter the released target CE uses the first view;
    # averaging is consumed by EPIC feedback, not by backbone-only training.
    training_logits = objective if adapter is not None else logits
    token_loss = F.cross_entropy(training_logits[masked], clean[masked], reduction="none")
    token_loss = (token_loss / probability[masked]).sum() / clean.numel()
    target_loss = token_loss + recipe.soft_view_consistency_w * penalty
    if adapter is not None:
        target_loss = target_loss + adapter.settings.item_loss_weight * item_loss
    loss = target_loss + backbone.his_mask_w * history_loss
    return AuthorOutput(loss, token_loss, item_loss, frontier, history_loss, target_loss, penalty)


@dataclass
class AuthorOutput:
    loss: Tensor
    token_loss: Tensor
    item_loss: Tensor
    frontier_examples: Tensor
    his_mask_loss: Tensor
    target_mask_loss: Tensor
    consistency_loss: Tensor


@dataclass
class AuthorConditioning:
    logits: Tensor
    posterior: Tensor
    support: CandidateSupport
    gates: Tensor
    scores: Tensor


class AuthorBackbone(nn.Module):
    """Train only the existing backbone with the released soft-view objective."""

    def __init__(self, backbone: LLaDARec, recipe: AuthorRecipe) -> None:
        super().__init__()
        self.backbone = backbone
        self.recipe = recipe
        self.register_buffer(
            "tuples", torch.unique(backbone.item_id2tokens[1:], dim=0), persistent=False
        )

    def forward(self, batch: dict[str, Tensor]) -> AuthorOutput:
        return recipe_losses(self.backbone, self.tuples, batch, self.recipe)


class AuthorEPIC(nn.Module):
    """Released item-reasoning adapter composed with a frozen LLaDA backbone."""

    def __init__(
        self, backbone: LLaDARec, settings: EPICConfig, codebook_size: int, recipe: AuthorRecipe
    ) -> None:
        nn.Module.__init__(self)
        self.settings = settings
        self.backbone = backbone.requires_grad_(False)
        for name in ("item_id2tokens", "posValidTokens"):
            if name not in backbone._buffers:
                table = getattr(backbone, name)
                delattr(backbone, name)
                backbone.register_buffer(name, table, persistent=False)
        self.catalog = ItemCatalog(backbone.item_id2tokens[1:], codebook_size)
        self.num_positions = self.catalog.tokens.shape[1]
        dimension = backbone.llada.get_input_embeddings().embedding_dim
        hidden = settings.hidden_dim
        # Construction and subsequent initialization order match the release;
        # no unused ablation modules consume the experiment's random stream.
        self.head_embedding = nn.Embedding(self.num_positions, dimension)
        self.tuple_encoder = nn.Sequential(
            nn.LayerNorm(self.num_positions * dimension),
            nn.Linear(self.num_positions * dimension, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.query_encoder = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.gate = nn.Sequential(
            nn.Linear(dimension + 5, settings.gate_hidden_dim),
            nn.SiLU(),
            nn.Linear(settings.gate_hidden_dim, 1),
        )
        self.pair_projection = nn.Linear(dimension, hidden, bias=False)
        self.pair_output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden))
        self.pair_scale = nn.Parameter(torch.zeros(()))
        self.transition = nn.Sequential(
            nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )
        self.transition_scale = nn.Parameter(torch.zeros(()))
        self.recency_bias = nn.Parameter(torch.zeros(settings.recent_k))
        self.history_gru = nn.GRUCell(hidden, hidden)
        self.history_scale = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.head_embedding.weight, std=0.02)
        for child in (
            self.tuple_encoder,
            self.query_encoder,
            self.gate,
            self.pair_projection,
            self.pair_output,
            self.transition,
        ):
            for module in child.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        for name, parameter in self.history_gru.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.zeros_(parameter)
        self.recipe = recipe
        self.residual_scale = nn.Parameter(torch.zeros(()))  # published, unused learned-gate scalar
        self.resolution_catalog = self.catalog
        unique, inverse = torch.unique(self.catalog.tokens, dim=0, return_inverse=True)
        self.catalog = ItemCatalog(unique, codebook_size)
        self.register_buffer(
            "item_to_tuple", torch.cat((inverse.new_tensor([-1]), inverse)), persistent=False
        )

    def _apply(self, fn, recurse: bool = True):
        result = super()._apply(fn, recurse=recurse)
        self.backbone.config["device"] = self.catalog.tokens.device
        return result

    def train(self, mode: bool = True) -> AuthorEPIC:
        # Author trainable_parameter_mode freezes weights, not training-mode dropout.
        nn.Module.train(self, mode)
        return self

    def raw_items(self, tokens: Tensor) -> Tensor:
        embedding = self.backbone.llada.get_input_embeddings()(tokens) + self.head_embedding.weight
        base = self.tuple_encoder(embedding.flatten(-2))
        projected = self.pair_projection(embedding)
        pair = (projected.sum(-2).square() - projected.square().sum(-2)) / (
            self.num_positions * (self.num_positions - 1)
        )
        return base + self.pair_scale.tanh() * self.pair_output(pair)

    def encode_items(self, tokens: Tensor) -> Tensor:
        return F.normalize(self.raw_items(tokens), dim=-1)

    def encode_context(self, hidden: Tensor, history_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        items = self.raw_items(self.backbone.item_id2tokens[history_ids])
        valid = history_ids.ne(0)
        state = items.new_zeros(len(items), self.settings.hidden_dim)
        for position in range(items.shape[1]):
            proposed = self.history_gru(items[:, position], state)
            state = torch.where(valid[:, position, None], proposed, state)
        query = F.normalize(
            self.query_encoder(hidden.mean(1)) + self.history_scale.tanh() * state, dim=-1
        )
        positions = torch.arange(history_ids.shape[1], device=history_ids.device)
        positions = positions[None].expand_as(history_ids).masked_fill(~valid, -1)
        indices = positions.topk(
            min(self.settings.recent_k, history_ids.shape[1]), sorted=True
        ).indices
        recent_ids = history_ids.gather(1, indices)
        recent_valid = recent_ids.ne(0)
        recent = (
            self.encode_items(self.backbone.item_id2tokens[recent_ids]) * recent_valid[..., None]
        )
        return query, recent, recent_valid

    def candidate_scores(
        self, hidden: Tensor, history_ids: Tensor, support: CandidateSupport
    ) -> Tensor:
        query, recent, recent_valid = self.encode_context(hidden, history_ids)
        attention = torch.einsum("bd,brd->br", query, recent) / self.settings.history_temperature
        attention = attention + self.recency_bias[None, : recent.shape[1]]
        attention = masked_softmax(attention, recent_valid)
        attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-12)
        chunks = []
        # The published chunk size applies to execution rows, not candidates.
        for start in range(0, len(query), self.settings.candidate_chunk_size):
            stop = start + self.settings.candidate_chunk_size
            items = self.encode_items(self.catalog.tokens[support.indices[start:stop]])
            score = torch.einsum("bd,bkd->bk", query[start:stop], items)
            history = recent[start:stop, None]
            feature = torch.cat(
                (items[:, :, None] * history, (items[:, :, None] - history).abs()), -1
            )
            transition = (self.transition(feature).squeeze(-1) * attention[start:stop, None]).sum(
                -1
            )
            score = score + self.transition_scale.tanh() * transition
            chunks.append(score)
        return (torch.cat(chunks) / self.settings.posterior_temperature).masked_fill(
            ~support.valid, -torch.inf
        )

    def select_candidates(self, target: Tensor, logits: Tensor) -> CandidateSupport:
        visible = target.ne(self.backbone.mask_token_id) & target.ne(0)
        compatible = (target[:, None].eq(self.catalog.tokens[None]) | ~visible[:, None]).all(-1)
        empty = ~compatible.any(-1)
        compatible[empty] = True
        counts = compatible.sum(-1)
        scores = catalog_scores(logits.detach(), self.catalog.tokens)
        indices = (
            scores.masked_fill(~compatible, -torch.inf)
            .topk(min(self.settings.candidate_budget, len(self.catalog.tokens)), sorted=False)
            .indices
        )
        return CandidateSupport(indices, compatible.gather(1, indices), counts)

    def refine_logits(
        self, logits: Tensor, hidden: Tensor, target: Tensor, history_ids: Tensor
    ) -> AuthorConditioning:
        support = self.select_candidates(target, logits)
        scores = self.candidate_scores(hidden, history_ids, support)
        posterior = scores.softmax(-1).masked_fill(~support.valid, 0)
        codes = self.catalog.tokens[support.indices].transpose(1, 2)
        marginal = logits.new_zeros(logits.shape, dtype=torch.float32)
        marginal.scatter_add_(2, codes, posterior[:, None].expand_as(codes))
        probability = logits.float().softmax(-1)
        entropy = -(posterior * posterior.clamp_min(1e-12).log()).sum(-1)
        entropy /= support.valid.sum(-1).clamp_min(2).float().log()
        top = posterior.topk(min(2, posterior.shape[1]), dim=-1).values
        margin = top[:, 0] - (top[:, 1] if top.shape[1] > 1 else 0)
        masked = target.eq(self.backbone.mask_token_id)
        ambiguity = support.counts.float().clamp_min(1).log() / math.log(
            max(2, len(self.catalog.tokens))
        )
        shared = torch.stack((ambiguity, entropy, margin, masked.float().mean(-1)), -1)
        token_entropy = -(probability * probability.clamp_min(1e-12).log()).sum(-1)
        token_entropy /= math.log(logits.shape[-1])
        features = torch.cat(
            (hidden, shared[:, None].expand(-1, self.num_positions, -1), token_entropy[..., None]),
            -1,
        )
        gates = self.settings.feedback_strength * self.gate(features).tanh().squeeze(-1) * masked
        residual = (
            marginal.clamp_min(1e-12).log() - logits.detach().float().log_softmax(-1)
        ).clamp(-self.settings.feedback_clip, self.settings.feedback_clip)
        refined = (logits.float() + gates[..., None] * residual).to(logits.dtype)
        return AuthorConditioning(refined, posterior, support, gates, scores)

    def item_loss(
        self, conditioned: AuthorConditioning, labels: Tensor, masked: Tensor
    ) -> tuple[Tensor, Tensor]:
        support = conditioned.support
        eligible = (support.counts >= 2) & (support.counts <= self.settings.candidate_budget)
        if not eligible.any():
            return conditioned.posterior.sum() * 0, eligible.sum()
        target = self.item_to_tuple[labels.reshape(-1)]
        match = support.indices[eligible].eq(target[eligible, None]) & support.valid[eligible]
        if not match.any(-1).all():
            raise ValueError("Gold SID missing from exact frontier")
        log_prob = (
            conditioned.scores[eligible].log_softmax(-1).masked_fill(~support.valid[eligible], 0)
        )
        nll = F.cross_entropy(
            conditioned.scores[eligible], match.long().argmax(-1), reduction="none"
        )
        distance = (
            self.catalog.tokens[support.indices[eligible]]
            .ne(self.catalog.tokens[target[eligible, None]])
            .float()
            .mean(-1)
        )
        kernel = masked_softmax(
            -distance / self.settings.sid_kernel_temperature, support.valid[eligible]
        )
        smooth = -(kernel * log_prob).sum(-1)
        return (
            nll + self.settings.sid_kernel_weight * masked[eligible].float().mean(-1) * smooth
        ).mean(), eligible.sum()

    def forward(self, batch: dict[str, Tensor]) -> AuthorOutput:
        return recipe_losses(self.backbone, self.catalog.tokens, batch, self.recipe, self)

    def generate(
        self, batch: dict[str, Tensor], k: int, num_beams: int, measure_time: bool = False
    ) -> RecommendationBatch:
        return generate_author(
            self.backbone,
            self.resolution_catalog,
            batch["input_ids"],
            k,
            num_beams,
            self.recipe,
            self,
            measure_time,
        )


def catalog_scores(logits: Tensor, tokens: Tensor, unresolved: Tensor | None = None) -> Tensor:
    log_probability = logits.float().log_softmax(-1)
    result = logits.new_zeros((len(logits), len(tokens)), dtype=torch.float32)
    for head in range(tokens.shape[1]):
        contribution = log_probability[:, head, tokens[:, head]]
        if unresolved is not None:
            contribution = contribution * unresolved[:, head, None]
        result = result + contribution
    return result


@torch.no_grad()
def generate_author(
    backbone: LLaDARec,
    catalog: ItemCatalog,
    history_ids: Tensor,
    k: int,
    num_beams: int,
    recipe: AuthorRecipe,
    adapter: AuthorEPIC | None = None,
    measure_time: bool = False,
) -> RecommendationBatch:
    """Release beam decoder with exact tuple constraints and hybrid completion."""
    import time

    from reproduced.epic.decoding import RecommendationBatch
    from reproduced.llada_rec.decoding import get_transfer_index, prepare_beam_search_inputs

    if not 1 <= k <= num_beams:
        raise ValueError("Require 1 <= k <= beams")
    if backbone.training:
        raise ValueError("Call eval() before recommendation")

    def clock():
        if measure_time and history_ids.device.type == "cuda":
            torch.cuda.synchronize(history_ids.device)
        return time.perf_counter() if measure_time else 0.0

    start = clock()
    heads = backbone.tokenizer.n_digit
    tuples = torch.unique(catalog.tokens, dim=0)
    history = backbone.item_id2tokens[history_ids].flatten(1)
    mask = torch.full(
        (len(history), heads), backbone.mask_token_id, device=history.device, dtype=torch.long
    )
    guide_ids = torch.cat((history, mask), 1)

    def predict(ids, items):
        output = backbone_forward(backbone, ids, ids.ne(0))
        logits = output.logits / backbone.temperature
        if adapter is not None:
            refined = adapter.refine_logits(
                logits[:, -heads:], output.hidden_states[-1][:, -heads:], ids[:, -heads:], items
            )
            logits = torch.cat((logits[:, :-heads], refined.logits), 1)
        return logits

    guide = predict(guide_ids, history_ids)[:, -heads:]
    batch_size = len(history)
    ids, attention, scores, offsets = prepare_beam_search_inputs(
        backbone, history, history.ne(0), batch_size, num_beams
    )
    beam_history = history_ids.repeat_interleave(num_beams, 0)
    for _ in range(recipe.subset_resolved_tokens):
        logits = predict(ids, beam_history)
        transfer = get_transfer_index(backbone, ids, logits, 1).squeeze(-1)
        valid_tokens = backbone.posValidTokens[transfer - history.shape[1]]
        valid_tokens = valid_tokens.masked_fill(valid_tokens.eq(0), backbone.mask_token_id)
        target = ids[:, -heads:]
        compatible = (
            target[:, None].eq(tuples[None]) | target[:, None].eq(backbone.mask_token_id)
        ).all(-1)
        head_tokens = tuples[:, transfer - history.shape[1]].T
        counts = logits.new_zeros(len(ids), logits.shape[-1])
        counts.scatter_add_(1, head_tokens, compatible.float())
        allowed = counts.gather(1, valid_tokens).gt(0)
        fallback = ~allowed.any(-1)
        allowed[fallback] = valid_tokens[fallback].ne(backbone.mask_token_id)
        next_logits = logits[torch.arange(len(ids), device=ids.device), transfer]
        next_scores = next_logits.log_softmax(-1).gather(1, valid_tokens)
        next_scores = next_scores.masked_fill(
            ~allowed | valid_tokens.eq(backbone.mask_token_id), -torch.inf
        )
        width = next_scores.shape[-1]
        next_scores = (next_scores + scores[:, None]).reshape(batch_size, -1)
        best_scores, flat = next_scores.topk(2 * num_beams, sorted=True)
        parent = (flat[:, :num_beams] // width).reshape(-1) + offsets
        choices = (flat[:, :num_beams] % width).reshape(-1)
        selected_token = valid_tokens[parent].gather(1, choices[:, None]).squeeze(1)
        transfer = transfer[parent]
        ids = ids[parent]
        ids[torch.arange(len(ids), device=ids.device), transfer] = selected_token
        scores = best_scores[:, :num_beams].reshape(-1)
    completion = predict(ids, beam_history)[:, -heads:]
    target = ids[:, -heads:]
    unresolved = target.eq(backbone.mask_token_id)
    compatible = (target[:, None].eq(tuples[None]) | unresolved[:, None]).all(-1)
    completion_scores = catalog_scores(completion, tuples, unresolved).masked_fill(
        ~compatible, -torch.inf
    )
    item_scores = (scores[:, None] + completion_scores).reshape(batch_size, num_beams, -1).amax(1)
    if torch.isfinite(item_scores).sum(-1).min() < k:
        raise RuntimeError("Subset-resolved decoding found fewer compatible tuples than requested")
    combined = fuse_catalog_scores(item_scores, guide, tuples, recipe)
    selected_scores, selected = combined.topk(k, sorted=True)
    sids = tuples[selected]
    items, preimages = catalog.resolve(sids)
    trace = dict(
        num_model_calls=recipe.subset_resolved_tokens + 2,
        num_decoding_rounds=recipe.subset_resolved_tokens + 1,
        num_invalid_sids=int(preimages.eq(0).sum()),
        num_ambiguous_sids=int(preimages.gt(1).sum()),
        num_duplicate_items=0,
    )
    if measure_time:
        trace["timings"] = {"total": clock() - start}
    return RecommendationBatch(items, selected_scores, sids, trace)


def fuse_catalog_scores(
    item_scores: Tensor, guide_logits: Tensor, tuples: Tensor, recipe: AuthorRecipe
) -> Tensor:
    """Source preselection fusion: both expert choices use compatible support."""
    guide_scores = catalog_scores(guide_logits, tuples).masked_fill(
        ~torch.isfinite(item_scores), -torch.inf
    )
    probability = guide_logits.float().softmax(-1)
    entropy = -(probability * probability.clamp_min(1e-12).log()).sum(-1)
    reliability = (1 - entropy / math.log(guide_logits.shape[-1])).clamp(0, 1).mean(-1)
    disagreement = item_scores.argmax(-1).ne(guide_scores.argmax(-1)).float()
    weight = recipe.catalog_decode_weight_min + (
        recipe.catalog_decode_weight_max - recipe.catalog_decode_weight_min
    ) * reliability * (0.5 + 0.5 * disagreement)
    combined = item_scores + weight[:, None] * guide_scores
    return combined
