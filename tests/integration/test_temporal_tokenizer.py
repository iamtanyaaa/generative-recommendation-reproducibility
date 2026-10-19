"""Actual train-audio joins and native tokenizer fitting, without network access."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from benchmark.features import audit_audio
from benchmark.tokenizer import append_tiger_suffix, fit_audio_tokenizer, fit_neural, fit_opq


class TemporalTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_audio_cache_aligns_train_catalog_and_rejects_missing_vectors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            data.mkdir()
            pq.write_table(
                pa.table({"item_id": [7, 11, 99], "raw_item_id": ["a", "b", "c"]}),
                data / "item_mapping.parquet",
            )
            pq.write_table(pa.table({"item_id": [11, 7, 7]}), data / "train.parquet")
            pq.write_table(
                pa.table(
                    {
                        "raw_item_id": ["b", "c", "a"],
                        "normalized_embed": [[2.0, 0.0], [float("nan")], [0.0, 1.0]],
                    }
                ),
                data / "item_metadata.parquet",
            )
            report = audit_audio(data, dimension=2, output=root / "audio.npy")
            self.assertTrue(report["cache_written"])
            np.testing.assert_array_equal(np.load(root / "audio.npy"), [[0.0, 1.0], [2.0, 0.0]])
            pq.write_table(
                pa.table({"raw_item_id": ["a"], "normalized_embed": [[0.0, 1.0]]}),
                data / "item_metadata.parquet",
            )
            with self.assertRaisesRegex(ValueError, "incomplete"):
                audit_audio(data, dimension=2, output=root / "missing.npy")
            self.assertFalse((root / "missing.npy").exists())

    def test_large_collision_groups_keep_semantic_codes_and_unique_suffixes(self):
        from reproduced.maskgr.grid import assign_sids

        semantic = torch.zeros(11462, 3, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "capacity 255"):
            append_tiger_suffix(semantic, 256)
        tiger = append_tiger_suffix(semantic, 16384)
        torch.testing.assert_close(tiger[:, :3], semantic)
        torch.testing.assert_close(tiger[:, -1], torch.arange(1, 11463))
        self.assertEqual(len(torch.unique(tiger, dim=0)), len(semantic))
        maximum = append_tiger_suffix(torch.zeros(16383, 3, dtype=torch.long), 16384)
        self.assertEqual(maximum[-1, -1].item(), 16383)
        with self.assertRaisesRegex(ValueError, "capacity 16383"):
            append_tiger_suffix(torch.zeros(16384, 3, dtype=torch.long), 16384)

        quantizer = Mock(side_effect=lambda batch: (torch.zeros(len(batch), 4, dtype=torch.long),))
        quantizer.device = "cpu"
        vectors = torch.ones(11462, 2)
        with self.assertRaisesRegex(ValueError, "capacity 255"):
            assign_sids(quantizer, vectors, 1024, 256)
        maskgr, report = assign_sids(quantizer, vectors, 1024, 256, collision_suffix_size=16384)
        self.assertEqual(maskgr.shape, (5, 11462))
        self.assertTrue(maskgr[:4].eq(0).all())
        torch.testing.assert_close(maskgr[-1], torch.arange(1, 11463))
        self.assertEqual(report["unique_final_sids"], 11462)
        with self.assertRaisesRegex(ValueError, "capacity 16383"):
            assign_sids(quantizer, torch.ones(16384, 2), 1024, 256, collision_suffix_size=16384)

    def test_grid_wrapper_fits_prepared_audio_and_exports_collision_suffix(self):
        vectors = np.random.default_rng(29).normal(size=(32, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / "data", root / "output"
            data.mkdir()
            output.mkdir()
            ids = list(range(1, 33))
            raw_ids = [str(i) for i in ids]
            pq.write_table(
                pa.table({"item_id": ids, "raw_item_id": raw_ids}),
                data / "item_mapping.parquet",
            )
            pq.write_table(pa.table({"item_id": ids}), data / "train.parquet")
            pq.write_table(
                pa.table({"raw_item_id": raw_ids, "normalized_embed": vectors.tolist()}),
                data / "item_metadata.parquet",
            )
            profile = dict(
                features=dict(column="normalized_embed", input_dim=8),
                tokenizer=dict(
                    algorithm="grid",
                    semantic_codebooks=2,
                    codebook_size=8,
                    max_updates=4,
                    max_epochs=100,
                    batch_size=16,
                    init_buffer_size=16,
                    learning_rate=0.5,
                    normalize_residuals=True,
                    precision="float32",
                ),
            )
            torch.manual_seed(29)
            codes, books = fit_audio_tokenizer(profile, data, output, "cpu", 29)
            self.assertEqual(tuple(codes.shape), (32, 3))
            self.assertTrue(((codes >= 0) & (codes < 8)).all())
            self.assertEqual(len(torch.unique(codes, dim=0)), 32)
            self.assertIsNone(books)
            saved = torch.load(output / "tokenizer.pt", weights_only=True)
            self.assertTrue(saved["model"])
            self.assertTrue((output / "tokenizer_metrics.json").exists())

    def test_both_opq_implementations_fit_and_reload_centroids(self):
        import faiss

        from benchmark.opq import OPQTokenizer

        faiss.omp_set_num_threads(1)
        vectors = np.random.default_rng(17).normal(size=(32, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for size in (3, 4):
                output = root / str(size)
                output.mkdir()
                settings = dict(
                    semantic_positions=2,
                    codebook_size=size,
                    subvector_dim=4,
                    opq_iterations=2,
                    kmeans_iterations=2,
                    max_train_items=32,
                    input_projection="pca",
                    pca_dim=8,
                    whiten=True,
                    normalize_after_projection=False,
                )
                codes = fit_opq(settings, vectors, output, 17)
                self.assertEqual(codes.shape, (32, 2))
                self.assertTrue(((codes >= 0) & (codes < size)).all())
                if size == 3:
                    np.testing.assert_array_equal(
                        OPQTokenizer.load(output / "tokenizer.npz").encode(vectors), codes
                    )
                else:
                    transform = faiss.read_VectorTransform(str(output / "rotation.faiss"))
                    pq = faiss.read_ProductQuantizer(str(output / "codebooks.faiss"))
                    self.assertEqual((transform.d_in, pq.M, pq.ksub), (8, 2, 4))

    def test_unprojected_opq_preserves_input_and_reloads_without_pca(self):
        import faiss

        faiss.omp_set_num_threads(1)
        # Deliberately non-centred/non-unit vectors catch hidden preprocessing.
        vectors = np.random.default_rng(19).normal(size=(64, 24)).astype(np.float32) + 3
        settings = dict(
            semantic_positions=4,
            codebook_size=4,
            subvector_dim=6,
            opq_iterations=2,
            kmeans_iterations=2,
            max_train_items=64,
            input_projection="none",
            pca_dim=0,
            whiten=False,
            normalize_after_projection=False,
        )
        before = vectors.copy()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch("sklearn.decomposition.PCA", side_effect=AssertionError("PCA invoked")):
                codes = fit_opq(settings, vectors, output, 19)
            rotation = faiss.read_VectorTransform(str(output / "rotation.faiss"))
            quantizer = faiss.read_ProductQuantizer(str(output / "codebooks.faiss"))
            self.assertEqual((rotation.d_in, quantizer.d, quantizer.M), (24, 24, 4))
            packed = quantizer.compute_codes(rotation.apply_py(vectors))
            decoded = []
            for row in packed:
                reader = faiss.BitstringReader(faiss.swig_ptr(row), len(row))
                decoded.append([reader.read(2) for _ in range(4)])
            np.testing.assert_array_equal(codes, decoded)
            np.testing.assert_array_equal(vectors, before)
            self.assertFalse((output / "projection.npz").exists())
            with self.assertRaisesRegex(ValueError, "whiten=false"):
                fit_opq({**settings, "whiten": True}, vectors, output, 19)

    def test_native_neural_tokenizers_train_and_export_valid_codes(self):
        vectors = np.random.default_rng(23).normal(size=(32, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            for algorithm in ("rqvae", "multihead_vqvae"):
                with self.subTest(algorithm=algorithm):
                    output = Path(temporary) / algorithm
                    output.mkdir()
                    torch.manual_seed(23)
                    settings = dict(
                        algorithm=algorithm,
                        codebook_size=8,
                        semantic_positions=3,
                        latent_dim=8,
                        hidden_dims=[16],
                        dropout=0.0,
                        commitment_weight=0.25,
                        batch_size=16,
                        learning_rate=0.001,
                        max_updates=2,
                        validation_fraction=0.1,
                        weight_decay=0.0001,
                        patience_validations=2,
                        standardize=algorithm == "rqvae",
                        quantization_weight=1.0,
                        kmeans_init=True,
                        kmeans_iterations=2,
                        sinkhorn_epsilon=0.003,
                        sinkhorn_iterations=3,
                    )
                    codes, books = fit_neural(settings, vectors, output, "cpu", 23)
                    self.assertEqual(codes.shape, (32, 4 if algorithm == "rqvae" else 3))
                    self.assertTrue(((codes >= 0) & (codes < 8)).all())
                    self.assertEqual(books is None, algorithm != "rqvae")
                    saved = torch.load(output / "tokenizer.pt", weights_only=True)
                    self.assertTrue(saved["model"])
                    self.assertEqual(
                        saved["checkpoint_selection"],
                        "loss" if algorithm == "rqvae" else "collision",
                    )
                    report = json.loads((output / "tokenizer_metrics.json").read_text())
                    self.assertGreater(report["singleton_items"], 0)
                    if algorithm == "rqvae":
                        np.testing.assert_allclose(
                            saved["mean"].numpy(), vectors.mean(0), atol=1e-7
                        )

    def test_collapsed_vq_fails_before_recommender_and_preserves_audit(self):
        import warnings

        settings = dict(
            algorithm="multihead_vqvae",
            codebook_size=4,
            semantic_positions=2,
            latent_dim=4,
            hidden_dims=[8],
            dropout=0.0,
            commitment_weight=0.25,
            batch_size=16,
            learning_rate=0.001,
            max_updates=2,
            validation_fraction=0.1,
            weight_decay=0.0001,
            patience_validations=2,
            quantization_weight=1.0,
            kmeans_init=True,
            kmeans_iterations=2,
            sinkhorn_epsilon=0.003,
            sinkhorn_iterations=3,
        )
        with tempfile.TemporaryDirectory() as temporary, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output = Path(temporary)
            torch.manual_seed(23)
            with self.assertRaisesRegex(ValueError, "Collapsed multihead VQ catalog"):
                fit_neural(settings, np.ones((32, 8), dtype=np.float32), output, "cpu", 23)
            audit = json.loads((output / "tokenizer_metrics.json").read_text())
            self.assertEqual(audit["singleton_items"], 0)
            self.assertEqual(audit["items"], 32)


if __name__ == "__main__":
    unittest.main()
