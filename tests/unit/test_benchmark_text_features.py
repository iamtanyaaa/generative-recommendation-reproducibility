"""Shared text cache identity and phase-specific catalog selection."""

import json
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from benchmark.features import prepare_features
from benchmark.text_features import (
    ENCODER,
    ENCODER_INVENTORY,
    RECIPE,
    REVISION,
    YELP_RECIPE,
    build,
    catalog_texts,
    product_text,
    read,
    yelp_text,
)
from sidrec.data.sources import checksum


class TextFeatureTests(unittest.TestCase):
    def setUp(self):
        # Encoder byte validation has independent stdlib tests; these fixtures test vectors.
        verifier = patch(
            "benchmark.text_features.verify_encoder",
            return_value={
                "method": "public_revision_file_hashes_v1",
                "repository": ENCODER,
                "revision": REVISION,
                "files_sha256": {"config.json": "fixture"},
                "inventory_sha256": checksum(ENCODER_INVENTORY),
            },
        )
        verifier.start()
        self.addCleanup(verifier.stop)

    def test_business_text_is_deterministic_and_excludes_outcomes(self):
        row = {
            "name": "A &amp; B",
            "categories": "Coffee, Tea",
            "city": "Phoenix",
            "state": "AZ",
            "attributes": {"WiFi": "free", "Parking": "{'lot': True}"},
            "stars": 5,
            "review_count": 100,
            "business_id": "SECRET",
            "reviewText": "LEAK",
        }
        text = yelp_text(row)
        self.assertEqual(
            text,
            "name: A & B. categories: Coffee, Tea. city: Phoenix. state: AZ. "
            "attributes: Parking: lot: True; WiFi: free",
        )
        self.assertEqual(
            text, yelp_text({**row, "attributes": dict(reversed(list(row["attributes"].items())))})
        )
        with self.assertRaisesRegex(ValueError, "business text"):
            yelp_text({"business_id": "x", "stars": 3})

    def test_yelp_cache_dispatch_and_wrong_recipe_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            settings = self.fixture(data)
            (data / "manifest.json").write_text('{"dataset": "yelp"}')
            pq.write_table(
                pa.table(
                    {
                        "raw_item_id": ["c", "a", "b"],
                        "metadata_json": [
                            json.dumps({"name": name, "city": "Phoenix"})
                            for name in ["C", "A", "B"]
                        ],
                    }
                ),
                data / "item_metadata.parquet",
            )
            self.assertEqual(
                catalog_texts(data),
                (
                    [1, 2, 3],
                    ["name: A. city: Phoenix", "name: B. city: Phoenix", "name: C. city: Phoenix"],
                ),
            )
            cache, encoder = root / "features", root / "encoder"
            encoder.mkdir()
            (encoder / "config.json").write_text("{}")
            model = MagicMock()
            model.float.return_value = model
            model.encode.return_value = np.eye(3, 768, dtype=np.float32)
            with patch.dict(
                "sys.modules",
                {
                    "sentence_transformers": SimpleNamespace(
                        SentenceTransformer=MagicMock(return_value=model)
                    )
                },
            ):
                report = build(data, cache, encoder, "cpu")
            self.assertEqual(report["recipe"], YELP_RECIPE)
            settings.update(source="shared_business_text", recipe=YELP_RECIPE)
            values, _ = read(data, cache, np.array([1, 3]), settings)
            np.testing.assert_array_equal(values, np.eye(3, 768, dtype=np.float32)[[0, 2]])
            with self.assertRaisesRegex(ValueError, "identity"):
                read(data, cache, np.array([1]), {**settings, "recipe": RECIPE})

    def fixture(self, root):
        root.mkdir()
        pq.write_table(
            pa.table({"item_id": [3, 1, 2], "raw_item_id": ["c", "a", "b"]}),
            root / "item_mapping.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "raw_item_id": ["b", "extra", "c", "a"],
                    "metadata_json": [json.dumps({"title": x}) for x in ("B", "extra", "C", "A")],
                }
            ),
            root / "item_metadata.parquet",
        )
        for split, ids in (("train", [1, 1]), ("validation", [2]), ("test", [3])):
            pq.write_table(
                pa.table(
                    {
                        "uid": [1] * len(ids),
                        "item_id": ids,
                        "timestamp": list(
                            range(
                                {"train": 0, "validation": 10, "test": 20}[split],
                                {"train": 0, "validation": 10, "test": 20}[split] + len(ids),
                            )
                        ),
                    }
                ),
                root / f"{split}.parquet",
            )
        return {
            "source": "shared_product_text",
            "input_dim": 768,
            "encoder": ENCODER,
            "revision": REVISION,
            "recipe": RECIPE,
        }

    def build_cache(self, data, cache, encoder):
        encoder.mkdir()
        (encoder / "config.json").write_text("{}")
        model = MagicMock()
        model.float.return_value = model
        model.encode.return_value = np.eye(3, 768, dtype=np.float32)
        with patch.dict(
            "sys.modules",
            {
                "sentence_transformers": SimpleNamespace(
                    SentenceTransformer=MagicMock(return_value=model)
                )
            },
        ):
            report = build(data, cache, encoder, "cpu")
        self.assertEqual(model.encode.call_args.args[0], ["title: A", "title: B", "title: C"])
        self.assertTrue(model.encode.call_args.kwargs["normalize_embeddings"])
        return report

    def test_text_excludes_ids_reviews_prices_and_handles_nested_categories(self):
        text = product_text(
            {
                "title": "<b>A &amp; B</b>",
                "brand": "X",
                "categories": [["Beauty", "Skin"], ["Beauty"]],
                "description": ["Soft", "Soft"],
                "price": 5,
                "reviewText": "held-out review",
                "asin": "SECRET",
            }
        )
        self.assertEqual(
            text, "title: A & B. brand: X. categories: Beauty; Skin. description: Soft"
        )
        with self.assertRaises(ValueError):
            product_text({"asin": "x"})

    def test_cache_uses_raw_ids_and_phase_catalog_without_changing_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            settings = self.fixture(data)
            cache = root / "features"
            self.build_cache(data, cache, root / "encoder")
            original = (data / "train.parquet").read_bytes()
            profile = {"features": settings}
            for splits, rows in ((("train",), [0]), (("train", "validation"), [0, 1])):
                output = root / f"fit-{len(splits)}"
                output.mkdir()
                values, report = prepare_features(
                    profile, data, output, cache=cache, fit_splits=splits
                )
                np.testing.assert_array_equal(values, np.eye(3, 768, dtype=np.float32)[rows])
                self.assertEqual(report["fit_splits"], list(splits))
                self.assertEqual(report["imputed_items"], 0)
            self.assertEqual(original, (data / "train.parquet").read_bytes())
            with self.assertRaisesRegex(ValueError, "never test"):
                prepare_features(profile, data, root, cache=cache, fit_splits=("train", "test"))
            with self.assertRaisesRegex(ValueError, "requires --features"):
                prepare_features(profile, data, root)

    def test_cache_rejects_corruption_wrong_metadata_and_encoder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            settings = self.fixture(data)
            cache = root / "features"
            self.build_cache(data, cache, root / "encoder")
            with self.assertRaisesRegex(ValueError, "identity"):
                read(data, cache, np.array([1]), {**settings, "revision": "wrong"})
            with self.assertRaisesRegex(ValueError, "cover"):
                read(data, cache, np.array([99]), settings)
            original = (data / "item_metadata.parquet").read_bytes()
            (data / "item_metadata.parquet").write_bytes(original + b"x")
            with self.assertRaisesRegex(ValueError, "identity"):
                read(data, cache, np.array([1]), settings)
            (data / "item_metadata.parquet").write_bytes(original)
            with (cache / "vectors.npy").open("ab") as stream:
                stream.write(b"x")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read(data, cache, np.array([1]), settings)

    def test_legacy_cache_warns_without_rewriting_and_new_cache_requires_proof(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, cache = root / "data", root / "features"
            settings = self.fixture(data)
            report = self.build_cache(data, cache, root / "encoder")
            manifest = cache / "manifest.json"
            report.pop("encoder_verification")
            manifest.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "verification"):
                read(data, cache, np.array([1]), settings)
            report["version"] = 1
            manifest.write_text(json.dumps(report))
            before = manifest.read_bytes()
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always", UserWarning)
                _, provenance = read(data, cache, np.array([1]), settings)
            self.assertTrue(
                any(
                    issubclass(warning.category, UserWarning)
                    and "origin was not verified" in str(warning.message)
                    for warning in captured
                )
            )
            self.assertFalse(provenance["encoder_origin_verified_at_build"])
            self.assertEqual(manifest.read_bytes(), before)

    def test_missing_metadata_is_not_silently_imputed(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary) / "data"
            self.fixture(data)
            pq.write_table(
                pa.table({"raw_item_id": ["a"], "metadata_json": ['{"title":"A"}']}),
                data / "item_metadata.parquet",
            )
            with self.assertRaisesRegex(ValueError, "Missing product metadata"):
                catalog_texts(data)


if __name__ == "__main__":
    unittest.main()
