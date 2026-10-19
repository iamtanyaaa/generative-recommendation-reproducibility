"""Audio alignment must use raw IDs and inspect real train vectors."""

import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from benchmark.features import audit_audio


class AudioAuditTests(unittest.TestCase):
    def fixture(self, root, ids, vectors):
        pq.write_table(
            pa.table({"item_id": [1, 2, 3], "raw_item_id": [100, 200, 300]}),
            root / "item_mapping.parquet",
        )
        pq.write_table(pa.table({"item_id": [2, 1, 2]}), root / "train.parquet")
        pq.write_table(
            pa.table({"raw_item_id": ids, "normalized_embed": vectors}),
            root / "item_metadata.parquet",
        )

    def test_alignment_uses_ids_and_checks_train_catalog_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, [300, 200, 100], [[float("nan")], [0.0, 1.0], [1.0, 0.0]])
            report = audit_audio(root, dimension=2)
            self.assertEqual(report["valid_train_vectors"], 2)
            self.assertEqual(report["missing_train_items"], 0)
            self.assertEqual(report["norm"], {"min": 1.0, "max": 1.0, "mean": 1.0})
            self.assertTrue(report["finite"])

    def test_refit_audio_includes_validation_items_but_never_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, [100, 200, 300], [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
            pq.write_table(pa.table({"item_id": [3]}), root / "validation.parquet")
            report = audit_audio(root, dimension=2, fit_splits=("train", "validation"))
            self.assertEqual(report["valid_train_vectors"], 3)
            with self.assertRaisesRegex(ValueError, "never test"):
                audit_audio(root, dimension=2, fit_splits=("train", "test"))

    def test_missing_audio_is_reported_without_imputation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, [100], [[1.0, 0.0]])
            report = audit_audio(root, dimension=2)
            self.assertEqual(report["absent_train_items"], 1)
            self.assertEqual(report["missing_train_items"], 1)
            self.assertFalse(report["all_vector_lengths_checked"])
            self.assertFalse(report["cache_written"])

    def test_mean_uses_fitting_items_and_preserves_catalog(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "inputs"
            root.mkdir()
            self.fixture(root, [100, 300], [[1.0, 3.0], [9.0, 7.0]])
            pq.write_table(pa.table({"item_id": [3]}), root / "validation.parquet")
            pq.write_table(pa.table({"item_id": [3]}), root / "test.parquet")
            original = (root / "train.parquet").read_bytes()
            for splits, expected in [
                (("train",), [[1.0, 3.0], [1.0, 3.0]]),
                (("train", "validation"), [[1.0, 3.0], [5.0, 5.0], [9.0, 7.0]]),
            ]:
                output = Path(temporary) / f"audio-{len(splits)}.npy"
                report = audit_audio(
                    root,
                    dimension=2,
                    output=output,
                    fit_splits=splits,
                    missing_policy="fit_catalog_mean",
                )
                np.testing.assert_array_equal(np.load(output), expected)
                self.assertEqual(report["imputed_items"], 1)
                self.assertEqual(report["mean_fit_splits"], list(splits))
            self.assertEqual(original, (root / "train.parquet").read_bytes())

    def test_mean_rejects_invalid_vectors_and_empty_support(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "inputs"
            root.mkdir()
            for ids, vectors in [([300], [[1.0, 0.0]]), ([100], [[float("nan"), 0.0]])]:
                self.fixture(root, ids, vectors)
                output = Path(temporary) / "audio.npy"
                with self.assertRaises(ValueError):
                    audit_audio(root, dimension=2, output=output, missing_policy="fit_catalog_mean")
                self.assertFalse(output.exists())

    def test_wrong_length_nonfinite_and_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, [100, 200], [[float("nan"), 1.0], [1.0]])
            report = audit_audio(root, dimension=2)
            self.assertEqual(report["invalid_train_vectors"], 2)
            self.assertFalse(report["finite"])
            self.fixture(root, [100, 100], [[1.0, 0.0], [0.0, 1.0]])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                audit_audio(root, dimension=2)


if __name__ == "__main__":
    unittest.main()
