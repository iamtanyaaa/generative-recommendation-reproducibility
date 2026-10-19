"""Single-process orchestration around the selected GRID computations."""

import json
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .quantization.collision import deduplicate_rows_in_tensor
from .quantization.distance import SquaredEuclideanDistance
from .quantization.initializers import KMeansPlusPlusInitInitializer
from .quantization.mini_batch_kmeans import MiniBatchKMeans
from .quantization.residual_quantization import ResidualQuantization


def read_items(paths: list[Path]) -> tuple[np.ndarray, list[str]]:
    """Read native item IDs/text; preserve supplied text and reject ambiguous mappings."""

    def rows(path: Path) -> Iterator[dict]:
        if path.suffix == ".jsonl":
            with path.open() as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
        elif path.name.endswith(".tfrecord.gz"):
            try:
                import tensorflow as tf
            except ImportError as exc:
                raise RuntimeError(
                    "TFRecord input needs TensorFlow in the preparation environment; "
                    "JSONL input does not"
                ) from exc
            for record in tf.data.TFRecordDataset(str(path), compression_type="GZIP"):
                features = tf.train.Example.FromString(record.numpy()).features.feature
                if (
                    "id" not in features
                    or "text" not in features
                    or features["id"].WhichOneof("kind") != "int64_list"
                    or features["text"].WhichOneof("kind") != "bytes_list"
                ):
                    raise ValueError("Native items require integer id and bytes text")
                ids, texts = features["id"].int64_list.value, features["text"].bytes_list.value
                if len(ids) != 1 or len(texts) != 1:
                    raise ValueError("Each native item record must contain exactly one id and text")
                yield {"id": int(ids[0]), "text": texts[0].decode("utf-8")}
        else:
            raise ValueError("Item inputs must be .jsonl or .tfrecord.gz files")

    items: dict[int, str] = {}
    for path in paths:
        for row in rows(path):
            key, text = row["id"], row["text"]
            if type(key) is not int or key < 0 or not isinstance(text, str):
                raise ValueError("Expected a nonnegative integer id and string text")
            if key in items:
                raise ValueError(f"Duplicate item ID: {key}")
            items[key] = text
    if not items or sorted(items) != list(range(len(items))):
        raise ValueError(
            "GRID native item IDs must cover 0..N-1 without gaps; do not silently reindex"
        )
    return np.arange(len(items)), [items[index] for index in range(len(items))]


@torch.no_grad()
def encode_texts(
    texts: list[str],
    tokenizer,
    encoder: torch.nn.Module,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    """GRID T5 encoder + right-padded mean pooling including EOS, without normalization."""
    if tokenizer.padding_side != "right":
        raise ValueError("GRID mean aggregation assumes right padding")
    encoder.to(device=device, dtype=torch.float32).eval()
    result = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(
            texts[start : start + batch_size],
            max_length=max_length,
            padding="max_length",
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        ids = tokens["input_ids"].to(device)
        mask = tokens["attention_mask"].to(device)
        states = encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        weights = mask.to(states.dtype).unsqueeze(-1)
        pooled = (states * weights).sum(1) / weights.sum(1).clamp(min=1)
        result.append(pooled.cpu())
    return torch.cat(result)


def create_quantizer(settings: dict, dimensions: int, device: torch.device) -> ResidualQuantization:
    """Build native mini-batch k-means layers and their k-means++ initializers."""
    layers = torch.nn.ModuleList()
    for _ in range(settings["num_codebooks"]):
        distance = SquaredEuclideanDistance()
        layers.append(
            MiniBatchKMeans(
                n_clusters=settings["codebook_size"],
                n_features=dimensions,
                distance_function=distance,
                initializer=KMeansPlusPlusInitInitializer(
                    settings["codebook_size"], distance, initialize_on_cpu=False
                ),
                init_buffer_size=settings["init_buffer_size"],
                optimizer=None,
            )
        )
    model = ResidualQuantization(layers, normalize_residuals=settings["normalize_residuals"]).to(
        device
    )
    for layer in layers:
        layer.on_train_start()
    return model


def fit_quantizer(
    embeddings: torch.Tensor,
    settings: dict,
    device: torch.device,
    report: Callable[[dict, int], None],
) -> ResidualQuantization:
    """Native layer transitions/SGD updates; local shuffled batches replace Lightning/DDP."""
    model = create_quantizer(settings, embeddings.shape[1], device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=settings["learning_rate"])
    loader = torch.utils.data.DataLoader(
        embeddings, batch_size=settings["batch_size"], shuffle=True, drop_last=False
    )
    steps_per_layer = settings["max_steps"] // settings["num_codebooks"]
    step, batches = 0, 0
    for _ in range(settings["max_epochs"]):
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            precision = (
                torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                if settings["precision"] == "bf16-mixed"
                else nullcontext()
            )
            with precision:
                _, _, _, loss = model(batch.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite GRID quantization loss")
            layer = model.quantization_layer_list[model.current_layer]
            # GRID's raw initialization optimizer does not increment Lightning global_step.
            initialized = layer.is_initialized
            active_optimizer = (
                optimizer if initialized else torch.optim.SGD(model.parameters(), lr=0.5)
            )
            loss.backward()
            active_optimizer.step()
            step += int(initialized)
            batches += 1
            report(
                {
                    "quantization/loss": loss.item(),
                    "quantization/layer": model.current_layer,
                    "quantization/optimizer_steps": step,
                },
                batches,
            )
            if (
                initialized
                and step % steps_per_layer == 0
                and model.current_layer < model.n_layers - 1
            ):
                model.current_layer += 1
            if step >= settings["max_steps"]:
                break
        if step >= settings["max_steps"]:
            break
    if step < settings["max_steps"] or not all(
        layer.is_initialized for layer in model.quantization_layer_list
    ):
        raise RuntimeError(
            "GRID training budget did not initialize/train all layers; "
            "check max_epochs, max_steps, batch_size and init_buffer_size"
        )
    return model.eval()


@torch.no_grad()
def assign_sids(
    model: ResidualQuantization,
    embeddings: torch.Tensor,
    batch_size: int,
    vocab_size: int,
    *,
    collision_suffix_size: int | None = None,
) -> tuple[torch.Tensor, dict]:
    """Assign residual codes, append native collision digit and return [positions, items]."""
    model.eval()
    codes = torch.cat(
        [model(batch.to(model.device))[0].cpu() for batch in embeddings.split(batch_size)]
    )
    complete = deduplicate_rows_in_tensor(codes)
    suffix_size = vocab_size if collision_suffix_size is None else collision_suffix_size
    if bool(((codes < 0) | (codes >= vocab_size)).any()):
        raise ValueError("GRID semantic codes exceed the configured codebook size")
    if int(complete[:, -1].max()) >= suffix_size:
        raise ValueError(
            f"GRID collision digit exceeds capacity {suffix_size - 1}: {int(complete[:, -1].max())}; "
            "increase collision_suffix_size explicitly; do not clip or wrap codes"
        )
    unique = torch.unique(codes, dim=0).shape[0]
    stats = {
        "num_items": len(codes),
        "num_positions": complete.shape[1],
        "unique_quantized_sids": unique,
        "colliding_items_beyond_first": len(codes) - unique,
        "max_collision_digit": int(complete[:, -1].max()),
        "collision_suffix_size": suffix_size,
        "unique_final_sids": torch.unique(complete, dim=0).shape[0],
    }
    return complete.t().contiguous(), stats
