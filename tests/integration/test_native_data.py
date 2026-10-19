"""Preserve native splits when folding single-use dataset base classes."""

import unittest

from reproduced.diffgrm.data import AmazonReviews2014 as DiffGRMData
from reproduced.llada_rec.data import AmazonReviews2023 as LLaDAData
from reproduced.rpg.data import AmazonReviews2014 as RPGData


def prepared_dataset(dataset_class, **settings):
    dataset = object.__new__(dataset_class)
    dataset.config = {"split": "leave_one_out", **settings}
    dataset.split_data = None
    dataset.all_item_seqs = {"user": ["a", "b", "c", "d", "e", "f"]}
    dataset.max_users = 10
    dataset.log = lambda message: None
    return dataset


class NativeDataTests(unittest.TestCase):
    def test_leave_one_out_retains_distinct_training_validation_test_targets(self) -> None:
        for dataset_class in (RPGData, DiffGRMData, LLaDAData):
            with self.subTest(dataset=dataset_class.__module__):
                dataset = prepared_dataset(dataset_class)
                splits = dataset.split()
                self.assertEqual(list(splits["train"]["item_seq"]), [["a", "b", "c", "d"]])
                self.assertEqual(list(splits["val"]["item_seq"]), [["a", "b", "c", "d", "e"]])
                self.assertEqual(list(splits["test"]["item_seq"]), [["a", "b", "c", "d", "e", "f"]])
                self.assertIs(dataset.split(), splits)

    def test_diffgrm_expands_only_training_prefixes(self) -> None:
        dataset = prepared_dataset(DiffGRMData, train_sliding=True, min_hist_len=2, max_hist_len=50)
        splits = dataset.split()
        self.assertEqual(list(splits["train"]["item_seq"]), [["a", "b", "c"], ["a", "b", "c", "d"]])
        self.assertEqual(list(splits["val"]["item_seq"]), [["a", "b", "c", "d", "e"]])
        self.assertEqual(list(splits["test"]["item_seq"]), [["a", "b", "c", "d", "e", "f"]])


if __name__ == "__main__":
    unittest.main()
