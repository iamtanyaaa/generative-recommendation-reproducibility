"""OPQ with arbitrary centroid counts for temporal SID construction.

Consumes saved semantic vectors; never invokes or downloads a language model.
Unlike byte-packed FAISS PQ, independent K-means supports non-power-of-two K.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin


@dataclass(frozen=True)
class TokenizerConfig:
    """Explicit OPQ fitting and input-projection settings."""

    num_positions: int
    codebook_size: int
    subvector_dim: int
    opq_iterations: int
    kmeans_iterations: int
    max_train_items: int
    input_projection: str
    seed: int

    def __post_init__(self) -> None:
        for name in (
            "num_positions",
            "codebook_size",
            "subvector_dim",
            "opq_iterations",
            "kmeans_iterations",
            "max_train_items",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.max_train_items < self.codebook_size or self.input_projection not in (
            "none",
            "pca",
        ):
            raise ValueError("Invalid OPQ training sample budget or input projection")


class OPQTokenizer:
    """Alternating product K-means and orthogonal Procrustes rotation.

    Vectors [N,E] -> optional PCA [N,L*d] -> rotation -> L independent
    nearest-centroid assignments [N,L]. No residual/extra collision digit.
    """

    def __init__(self, config: TokenizerConfig):
        self.config = config
        self.mean: np.ndarray | None = None
        self.projection: np.ndarray | None = None
        self.rotation: np.ndarray | None = None
        self.centroids: np.ndarray | None = None
        self.training_mse: list[float] = []

    @staticmethod
    def _vectors(embeddings: np.ndarray) -> np.ndarray:
        values = np.ascontiguousarray(embeddings, dtype=np.float32)
        if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
            raise ValueError("Expected finite, nonempty embeddings [items, dimension]")
        return values

    def fit(self, embeddings: np.ndarray) -> OPQTokenizer:
        """Fit only on the explicitly supplied catalog; sampling uses a local RNG."""
        values = self._vectors(embeddings)
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        if len(values) > cfg.max_train_items:
            values = values[rng.choice(len(values), cfg.max_train_items, replace=False)]
        dimension = cfg.num_positions * cfg.subvector_dim
        if len(values) < cfg.codebook_size:
            raise ValueError("OPQ needs at least codebook_size training items")
        if values.shape[1] == dimension:
            self.mean = values.mean(axis=0)
            self.projection = np.eye(dimension, dtype=np.float32)
        elif cfg.input_projection == "pca" and dimension <= min(values.shape):
            from sklearn.decomposition import PCA

            pca = PCA(n_components=dimension, svd_solver="randomized", random_state=cfg.seed)
            pca.fit(values)
            self.mean = pca.mean_.astype(np.float32)
            self.projection = pca.components_.T.copy().astype(np.float32)
        else:
            raise ValueError(
                f"Need {dimension}-dimensional vectors, or explicitly configured PCA with "
                "enough input dimensions and training items; no padding/repeated features"
            )
        values = np.ascontiguousarray((values - self.mean) @ self.projection)
        self.rotation = np.eye(dimension, dtype=np.float32)
        self.centroids = np.zeros(
            (cfg.num_positions, cfg.codebook_size, cfg.subvector_dim), dtype=np.float32
        )
        self.training_mse = []
        for iteration in range(cfg.opq_iterations):
            rotated = np.ascontiguousarray(values @ self.rotation)
            reconstructed = np.empty_like(rotated)
            for position in range(cfg.num_positions):
                start = position * cfg.subvector_dim
                block = np.ascontiguousarray(rotated[:, start : start + cfg.subvector_dim])
                cluster = KMeans(
                    n_clusters=cfg.codebook_size,
                    max_iter=cfg.kmeans_iterations,
                    n_init=1,
                    random_state=cfg.seed + position,
                    algorithm="lloyd",
                    init=self.centroids[position].copy() if iteration else "k-means++",
                ).fit(block)
                self.centroids[position] = cluster.cluster_centers_
                reconstructed[:, start : start + cfg.subvector_dim] = cluster.cluster_centers_[
                    cluster.labels_
                ]
            self.training_mse.append(float(np.mean((rotated - reconstructed) ** 2)))
            if iteration + 1 < cfg.opq_iterations:
                left, _, right = svd(values.T @ reconstructed, full_matrices=False)
                self.rotation = np.ascontiguousarray(left @ right, dtype=np.float32)
        return self

    def encode(self, embeddings: np.ndarray) -> np.ndarray:
        """Return nearest-centroid local codes [N,L], independent of any generator."""
        if self.centroids is None:
            raise ValueError("Fit or load the tokenizer first")
        values = self._vectors(embeddings)
        if values.shape[1] != len(self.mean):
            raise ValueError("Embedding dimension differs from fitted tokenizer")
        rotated = np.ascontiguousarray(((values - self.mean) @ self.projection) @ self.rotation)
        codes = np.empty((len(values), self.config.num_positions), dtype=np.int64)
        for position, centroids in enumerate(self.centroids):
            start = position * self.config.subvector_dim
            codes[:, position] = pairwise_distances_argmin(
                rotated[:, start : start + self.config.subvector_dim], centroids
            )
        return codes

    def save(self, path: Path) -> None:
        """Save fitted transforms/codebooks without pickle or embedded raw vectors."""
        if self.centroids is None:
            raise ValueError("Fit the tokenizer before saving")
        np.savez_compressed(
            path,
            config=json.dumps(asdict(self.config)),
            mean=self.mean,
            projection=self.projection,
            rotation=self.rotation,
            centroids=self.centroids,
            training_mse=np.asarray(self.training_mse),
        )

    @classmethod
    def load(cls, path: Path) -> OPQTokenizer:
        """Restore a tokenizer artifact produced by save()."""
        with np.load(path, allow_pickle=False) as saved:
            result = cls(TokenizerConfig(**json.loads(str(saved["config"]))))
            for name in ("mean", "projection", "rotation", "centroids"):
                setattr(result, name, saved[name].copy())
            result.training_mse = saved["training_mse"].tolist()
        return result
