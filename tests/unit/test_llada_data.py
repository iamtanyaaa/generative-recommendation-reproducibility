"""Optional LLaDA preprocessing modes accept native lists and reusable caches."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from reproduced.llada_rec.data import AmazonReviews2023


class LLaDADataTests(unittest.TestCase):
    def test_sentence_features_accept_metadata_list(self):
        dataset = AmazonReviews2023.__new__(AmazonReviews2023)
        row = dict(
            parent_asin="item",
            title="Title",
            features="Feature",
            categories="Category",
            description="Description",
        )
        dataset._clean_metadata = Mock(side_effect=lambda row, concat: row)
        result = dataset._extract_meta_sentence_features([row])
        self.assertEqual(result["item"], {key: row[key] for key in row if key != "parent_asin"})
        dataset._clean_metadata.assert_called_once_with(row, concat=False)

    def test_cached_timestamp_mode_reloads_original_splits(self):
        dataset = AmazonReviews2023.__new__(AmazonReviews2023)
        dataset.config = {"split": "timestamp"}
        dataset.category = "fixture"
        dataset.logger = Mock()
        dataset._filter_non_history = Mock(side_effect=lambda rows: rows)
        dataset._remap_ids = Mock(return_value={})
        dataset._process_meta = Mock(return_value={})
        dataset._merge_augmented_dataset = Mock(return_value={})
        dataset._timestamp_split = Mock(return_value={"train": "prepared"})
        with tempfile.TemporaryDirectory() as temporary:
            dataset.cache_dir = temporary
            (Path(temporary) / "processed").mkdir()
            (Path(temporary) / "raw").mkdir()
            splits = {"train": "train", "valid": "valid", "test": "test"}
            with patch("reproduced.llada_rec.data.load_dataset", return_value=splits) as load:
                dataset._download_and_process_raw()
            load.assert_called_once()
            dataset._timestamp_split.assert_called_once_with(splits)
            self.assertEqual(dataset.split_data, {"train": "prepared"})


if __name__ == "__main__":
    unittest.main()
