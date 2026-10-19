"""Fit native SID models on the train catalog's prepared audio vectors only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .features import prepare_features


def neural_sid_statistics(model, values: torch.Tensor, batch_size: int, device: str) -> dict:
    """Measure nearest-code identity on fitting items, without recommendation labels."""
    with torch.no_grad():
        codes = torch.cat(
            [
                model.get_indices(batch.to(device), use_sk=False).cpu()
                for batch in values.split(batch_size)
            ]
        )
    return code_statistics(codes)


def code_statistics(codes: torch.Tensor) -> dict:
    _, counts = torch.unique(codes.cpu(), dim=0, return_counts=True)
    return {
        "items": len(codes),
        "unique_tuples": len(counts),
        "collision_rate": 1.0 - len(counts) / len(codes),
        "singleton_items": int(counts.eq(1).sum()),
        "largest_collision": int(counts.max()),
        "occupied_codes_per_position": [len(torch.unique(column)) for column in codes.T],
    }


def append_tiger_suffix(codes: torch.Tensor, suffix_size: int) -> torch.Tensor:
    """Assign native one-based collision digits in the fitting catalog's item order."""
    counts, suffix = {}, []
    for row in codes.tolist():
        key = tuple(row)
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= suffix_size:
            raise ValueError(
                f"TIGER collision suffix {counts[key]} exceeds capacity {suffix_size - 1}; "
                "increase collision_suffix_size explicitly; do not clip or wrap codes"
            )
        suffix.append(counts[key])
    return torch.cat([codes, codes.new_tensor(suffix)[:, None]], 1)


def fit_audio_tokenizer(
    profile: dict,
    root: Path,
    output: Path,
    device: str,
    seed: int,
    *,
    fit_splits: tuple[str, ...] = ("train",),
    feature_cache: Path | None = None,
):
    settings = profile["tokenizer"]
    vectors, statistics = prepare_features(
        profile,
        root,
        output,
        fit_splits=fit_splits,
        cache=feature_cache,
    )
    if settings["algorithm"] in {"rqvae", "grid"} and statistics["imputed_items"] >= settings.get(
        "collision_suffix_size", settings["codebook_size"]
    ):
        raise ValueError(
            "Mean-imputed items exceed the configured TIGER/GRID collision suffix capacity; "
            "increase collision_suffix_size explicitly before tokenizer training"
        )
    if settings["algorithm"] == "grid":
        from reproduced.maskgr.grid import assign_sids, fit_quantizer

        settings = {
            **settings,
            "num_codebooks": settings["semantic_codebooks"],
            "max_steps": settings["max_updates"],
            "inference_batch_size": 2048,
        }
        # Include initialization batches in the epoch cap; global_step counts
        # only trained GRID updates, independently for each residual layer.
        batches = max(1, (len(vectors) + settings["batch_size"] - 1) // settings["batch_size"])
        settings["max_epochs"] = max(
            settings["max_epochs"],
            (settings["max_steps"] + 8 * settings["num_codebooks"] + batches - 1) // batches,
        )
        x = torch.tensor(np.asarray(vectors), dtype=torch.float32)
        with (output / "tokenizer_metrics.jsonl").open("w", buffering=1) as log:
            model = fit_quantizer(
                x,
                settings,
                torch.device(device),
                lambda row, step: log.write(json.dumps({"batch": step, **row}) + "\n"),
            )
        codes, report = assign_sids(
            model,
            x,
            settings["inference_batch_size"],
            settings["codebook_size"],
            collision_suffix_size=settings.get("collision_suffix_size"),
        )
        torch.save({"model": model.state_dict(), "settings": settings}, output / "tokenizer.pt")
        (output / "tokenizer_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        return codes.T.contiguous(), None
    if settings["algorithm"] == "opq":
        codes = fit_opq(settings, vectors, output, seed)
        return torch.from_numpy(codes), None
    if settings["algorithm"] not in {"rqvae", "multihead_vqvae"}:
        raise ValueError(f"No temporal tokenizer adapter: {settings['algorithm']}")
    return fit_neural(settings, vectors, output, device, seed)


def fit_opq(settings, vectors, output: Path, seed: int):
    """Fit arbitrary-K product quantization; byte PQ uses native FAISS OPQ."""
    if settings["codebook_size"] & (settings["codebook_size"] - 1):
        from .opq import OPQTokenizer, TokenizerConfig

        config = TokenizerConfig(
            num_positions=settings["semantic_positions"],
            codebook_size=settings["codebook_size"],
            subvector_dim=settings["subvector_dim"],
            opq_iterations=settings["opq_iterations"],
            kmeans_iterations=settings["kmeans_iterations"],
            max_train_items=settings["max_train_items"],
            input_projection=settings["input_projection"],
            seed=seed,
        )
        model = OPQTokenizer(config).fit(vectors)
        model.save(output / "tokenizer.npz")
        return model.encode(vectors)
    import faiss

    rng = np.random.default_rng(seed)
    sample = np.asarray(
        vectors[
            rng.choice(len(vectors), min(len(vectors), settings["max_train_items"]), replace=False)
        ],
        dtype=np.float32,
    )
    projection_kind = settings.get("input_projection", "pca")
    if projection_kind == "none":
        if settings.get("pca_dim", 0) != 0 or settings.get("whiten", False):
            raise ValueError("Unprojected OPQ requires pca_dim=0 and whiten=false")
        dimension = vectors.shape[1]
        values = np.ascontiguousarray(vectors, dtype=np.float32)
        training = np.ascontiguousarray(sample, dtype=np.float32)
    elif projection_kind == "pca":
        dimension = settings["pca_dim"]
        if not 1 <= dimension <= min(sample.shape):
            raise ValueError("PCA dimension exceeds the train-catalog support")
        from sklearn.decomposition import PCA

        projection = PCA(
            n_components=dimension,
            whiten=settings.get("whiten", False),
            svd_solver="full",
            random_state=seed,
        ).fit(sample)
        values = np.ascontiguousarray(projection.transform(vectors), dtype=np.float32)
        training = np.ascontiguousarray(projection.transform(sample), dtype=np.float32)
        np.savez_compressed(
            output / "projection.npz",
            mean=projection.mean_,
            components=projection.components_,
            variance=projection.explained_variance_,
            whiten=np.asarray(settings.get("whiten", False)),
        )
    else:
        raise ValueError(f"Unsupported FAISS OPQ input projection: {projection_kind}")
    if settings.get("normalize_after_projection", False):
        faiss.normalize_L2(values)
        faiss.normalize_L2(training)
    positions, size = settings["semantic_positions"], settings["codebook_size"]
    if dimension % positions or settings["subvector_dim"] != dimension // positions:
        raise ValueError("OPQ input dimension must match its SID subspaces")
    bits = size.bit_length() - 1
    if not 1 <= bits <= 8 or len(sample) < size:
        raise ValueError("FAISS PQ needs 2..256 centroids and at least K train items")
    opq = faiss.OPQMatrix(dimension, positions)
    opq.niter = settings["opq_iterations"]
    opq.niter_pq = settings["kmeans_iterations"]
    opq.niter_pq_0 = settings["kmeans_iterations"]
    opq.pq = faiss.ProductQuantizer(dimension, positions, bits)
    opq.pq.cp.niter = settings["kmeans_iterations"]
    opq.pq.cp.seed = seed
    opq.train(training)
    rotated = opq.apply_py(values)
    pq = faiss.ProductQuantizer(dimension, positions, bits)
    pq.cp.niter, pq.cp.seed = settings["kmeans_iterations"], seed
    training = opq.apply_py(training)
    pq.train(training)
    faiss.write_VectorTransform(opq, str(output / "rotation.faiss"))
    faiss.write_ProductQuantizer(pq, str(output / "codebooks.faiss"))
    packed = pq.compute_codes(rotated)
    if bits == 8:
        return packed.astype(np.int64)
    codes = np.empty((len(packed), positions), dtype=np.int64)
    for index, row in enumerate(packed):
        reader = faiss.BitstringReader(faiss.swig_ptr(row), len(row))
        codes[index] = [reader.read(bits) for _ in range(positions)]
    return codes


def fit_neural(settings, vectors, output: Path, device: str, seed: int):
    """Train-item holdout selects quantization loss, never recommendation test labels."""
    x = torch.tensor(np.asarray(vectors), dtype=torch.float32)
    standardize = settings.get("standardize", False)
    mean = x.mean(0) if standardize else torch.zeros(x.shape[1])
    scale = x.std(0, unbiased=False).clamp_min(1e-8) if standardize else torch.ones(x.shape[1])
    x = (x - mean) / scale
    rq = settings["algorithm"] == "rqvae"
    size, positions = settings["codebook_size"], settings["semantic_positions"]
    if len(x) < max(size, 3):
        raise ValueError("Train catalog is too small for the configured neural codebooks")
    if rq:
        from reproduced.tiger.tokenizer import PreferenceRQVAE

        model = PreferenceRQVAE(
            x.shape[1],
            settings["hidden_dims"],
            settings["latent_dim"],
            positions,
            size,
            settings["dropout"],
            settings["commitment_weight"],
        ).to(device)
        # Native initialization, with bounded nearest-centroid workspaces. The
        # default native helper allocates [catalog, K, latent_dim] in one call.
        from sklearn.cluster import KMeans

        with torch.no_grad():
            residual = torch.cat(
                [model.encoder(batch.to(device)).cpu() for batch in x.split(settings["batch_size"])]
            )
            for book in model.codebooks:
                centers = (
                    KMeans(n_clusters=size, n_init="auto", random_state=seed)
                    .fit(residual.numpy())
                    .cluster_centers_
                )
                book.copy_(torch.as_tensor(centers, device=device))
                ids = torch.cat(
                    [
                        torch.cdist(batch, book.cpu()).argmin(-1)
                        for batch in residual.split(settings["batch_size"])
                    ]
                )
                residual -= book.detach().cpu()[ids]
    else:
        from reproduced.llada_rec.vq import MultiHeadVQVAE

        model = MultiHeadVQVAE(
            in_dim=x.shape[1],
            num_emb_list=[size] * positions,
            e_dim=settings["latent_dim"],
            layers=settings["hidden_dims"],
            dropout_prob=settings["dropout"],
            bn=False,
            loss_type="mse",
            quant_loss_weight=settings["quantization_weight"],
            beta=settings["commitment_weight"],
            kmeans_init=settings["kmeans_init"],
            kmeans_iters=settings["kmeans_iterations"],
            sk_epsilons=[0.0] * (positions - 1) + [settings["sinkhorn_epsilon"]],
            sk_iters=settings["sinkhorn_iterations"],
        ).to(device)
    permutation = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    count = max(1, min(len(x) - size, round(len(x) * settings["validation_fraction"])))
    validation, train = x[permutation[:count]], x[permutation[count:]]
    loader = torch.utils.data.DataLoader(train, batch_size=settings["batch_size"], shuffle=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )

    def loss(batch):
        if rq:
            return model(batch)["loss"]
        reconstructed, quantized, *_ = model(batch)
        return model.compute_loss(reconstructed, quantized, batch)[0]

    selection = settings.get("checkpoint_selection", "loss" if rq else "collision")
    if selection not in {"loss", "collision"} or (rq and selection != "loss"):
        raise ValueError("Unsupported neural tokenizer checkpoint criterion")
    best, stalled, update, selected_update = float("inf"), 0, 0, 0
    iterator = iter(loader)
    with (output / "tokenizer_metrics.jsonl").open("w", buffering=1) as log:
        while update < settings["max_updates"]:
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            value = loss(batch.to(device))
            if not torch.isfinite(value):
                raise FloatingPointError("Nonfinite tokenizer loss")
            value.backward()
            if not rq:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            update += 1
            if update % 200 == 0 or update == settings["max_updates"]:
                model.eval()
                with torch.no_grad():
                    measured = sum(
                        float(loss(b.to(device))) * len(b)
                        for b in validation.split(settings["batch_size"])
                    ) / len(validation)
                if not np.isfinite(measured):
                    raise FloatingPointError("Nonfinite tokenizer validation loss")
                statistics = (
                    neural_sid_statistics(model, x, settings["batch_size"], device)
                    if not rq
                    else {}
                )
                row = {"update": update, "validation_loss": measured, **statistics}
                log.write(json.dumps(row) + "\n")
                print(json.dumps({"tokenizer": row}), flush=True)
                objective = measured if selection == "loss" else statistics["collision_rate"]
                if objective < best:
                    best, stalled, selected_update = objective, 0, update
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "mean": mean,
                            "scale": scale,
                            "settings": settings,
                            "checkpoint_selection": selection,
                            "selected_update": selected_update,
                            "sid_audit": statistics,
                        },
                        output / "tokenizer.pt",
                    )
                else:
                    stalled += 1
                if stalled >= settings["patience_validations"]:
                    break
    model.load_state_dict(
        torch.load(output / "tokenizer.pt", map_location=device, weights_only=True)["model"]
    )
    model.eval()
    with torch.no_grad():
        if rq:
            codes = torch.cat(
                [
                    model.quantize(batch.to(device))[1].cpu()
                    for batch in x.split(settings["batch_size"])
                ]
            )
            semantic_statistics = code_statistics(codes)
            suffix_size = settings.get("collision_suffix_size", size)
            codes = append_tiger_suffix(codes, suffix_size)
            books = torch.stack(list(model.codebooks)).detach().cpu()
        else:
            from reproduced.llada_rec.quantizer import MultiHeadVQVAETokenizer

            native = object.__new__(MultiHeadVQVAETokenizer)
            native.config = dict(
                vqvae_batch_size=settings["batch_size"],
                vqvae_num_workers=0,
                device=device,
                vqvae_sk_epsilon=settings["sinkhorn_epsilon"],
                vqvae_sk_iters=settings["sinkhorn_iterations"],
            )
            native.id2item = [None] + [str(i) for i in range(1, len(x) + 1)]
            native.log = lambda *args, **kwargs: None
            native._generate_semantic_id(model, x, str(output / "codes.json"))
            saved = json.loads((output / "codes.json").read_text())
            codes = torch.tensor([saved[str(i)] for i in range(1, len(x) + 1)])
            (output / "codes.json").unlink()
            books = None
    report = {
        "algorithm": settings["algorithm"],
        "checkpoint_selection": selection,
        "selected_update": selected_update,
        "standardize": standardize,
        **code_statistics(codes),
    }
    if rq:
        report.update(
            semantic_sids=semantic_statistics,
            collision_suffix_size=suffix_size,
            max_collision_digit=int(codes[:, -1].max()),
        )
    (output / "tokenizer_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    if not rq and not report["singleton_items"]:
        raise ValueError(
            "Collapsed multihead VQ catalog: no singleton SIDs after collision repair; "
            "see tokenizer_metrics.json. Recommendation training was not started."
        )
    return codes, books
