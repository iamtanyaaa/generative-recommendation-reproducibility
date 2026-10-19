# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import gzip
import json
import os
from collections import defaultdict
from logging import getLogger
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import Dataset
from tqdm import tqdm

from reproduced.diffgrm.utils import clean_text, download_file


class AmazonReviews2014:
    """
    A class representing the Amazon Reviews 2014 dataset.

    Args:
        config (dict): A dictionary containing the configuration parameters for the dataset.

    Attributes:
        config (dict): A dictionary containing the configuration parameters for the dataset.
        logger (Logger): An instance of the logger for logging information.
        category (str): The category of the dataset.
        cache_dir (str): The directory path for caching the dataset.
        all_item_seqs (dict): A dictionary containing all the user-item sequences.
        id_mapping (dict): A dictionary containing data maps.
        item2meta (dict): A dictionary containing the item metadata.
    """

    def __init__(self, config: dict):
        self.config = config
        self.accelerator = self.config["accelerator"]
        self.logger = getLogger()
        self.all_item_seqs = {}
        self.id_mapping = {
            "user2id": {"[PAD]": 0},
            "item2id": {"[PAD]": 0},
            "id2user": ["[PAD]"],
            "id2item": ["[PAD]"],
        }
        self.item2meta = None
        self.split_data = None

        self.category = config["category"]
        self._check_available_category()
        self.log(f"[DATASET] Amazon Reviews 2014 for category: {self.category}")

        self.cache_dir = os.path.join(config["cache_dir"], "AmazonReviews2014", self.category)
        self._download_and_process_raw()

    def _check_available_category(self):
        """
        Checks if the `self.category` is available in the dataset.

        Raises:
            AssertionError: If the specified category is not available.
        """
        available_categories = [
            "Books",
            "Electronics",
            "Movies_and_TV",
            "CDs_and_Vinyl",
            "Clothing_Shoes_and_Jewelry",
            "Home_and_Kitchen",
            "Kindle_Store",
            "Sports_and_Outdoors",
            "Cell_Phones_and_Accessories",
            "Health_and_Personal_Care",
            "Toys_and_Games",
            "Video_Games",
            "Tools_and_Home_Improvement",
            "Beauty",
            "Apps_for_Android",
            "Office_Products",
            "Pet_Supplies",
            "Automotive",
            "Grocery_and_Gourmet_Food",
            "Patio_Lawn_and_Garden",
            "Baby",
            "Digital_Music",
            "Musical_Instruments",
            "Amazon_Instant_Video",
        ]
        assert self.category in available_categories, (
            f'Category "{self.category}" not available. '
            f"Available categories: {available_categories}"
        )

    def _download_raw(self, path: str, type: str = "reviews") -> str:
        """
        Downloads the raw data file from the specified URL and saves it locally.

        Args:
            path (str): The path to the directory where the file will be saved.
            type (str, optional): The type of data to download. Defaults to 'reviews'.

        Returns:
            str: The local file path where the downloaded file is saved.
        """
        url = f"https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/{type}_{self.category}{'_5' if type == 'reviews' else ''}.json.gz"
        base_name = os.path.basename(url)
        local_filepath = os.path.join(path, base_name)
        if not os.path.exists(local_filepath):
            download_file(url, local_filepath)
        return local_filepath

    def _parse_gz(self, path: str):
        """
        Parse a gzipped file and yield each line as a dict.

        Args:
            path (str): The path to the gzipped file.

        Yields:
            object: Each line of the gzipped file, parsed as a dict.
        """
        import ast
        import json

        with gzip.open(path, "rt", encoding="utf-8") as g:
            for number, line in enumerate(g, start=1):
                s = line.strip()
                if not s:
                    continue
                try:
                    yield json.loads(s)
                except json.JSONDecodeError:
                    try:
                        yield ast.literal_eval(s)
                    except (ValueError, SyntaxError) as exc:
                        raise ValueError(f"{path}:{number}: invalid Amazon record") from exc

    def _load_reviews(self, path: str) -> list:
        """
        Load reviews from a given path.

        Args:
            path (str): The path to the file containing the reviews.

        Returns:
            list: A list of tuples representing the reviews. Each tuple contains the user ID, item ID, and the interaction timestamp.
        """
        self.log("[DATASET] Loading reviews...")
        reviews = []
        for inter in self._parse_gz(path):
            user = inter["reviewerID"]
            item = inter["asin"]
            time = inter["unixReviewTime"]
            reviews.append((user, item, int(time)))
        return reviews

    def _get_item_seqs(self, reviews: list[tuple]) -> dict:
        """
        Group the reviews by user and sort the items by time.

        Args:
            reviews (list[tuple]): A list of tuples representing the reviews. Each tuple contains the user, item, and time.

        Returns:
            dict: A dictionary where the keys are the users and the values are lists of items sorted by time.
        """
        # Group reviews by user
        item_seqs = defaultdict(list)
        for data in reviews:
            user, item, time = data
            item_seqs[user].append((item, time))

        # Sort items by time
        for user, item_time in item_seqs.items():
            item_time.sort(key=lambda x: x[1])
            item_seqs[user] = [_[0] for _ in item_time]
        return item_seqs

    def _remap_ids(self, item_seqs: dict) -> tuple[dict, dict]:
        """
        Remaps the user and item IDs in the given item sequences dictionary.

        Args:
            item_seqs (dict): A dictionary containing user-item sequences, where the keys are the users and the values are lists of items sorted by time.

        Returns:
            all_item_seqs (dict): A dictionary containing the user-item sequences.
            id_mapping (dict): A dictionary containing the mapping between raw and remapped user and item IDs.
                - user2id (dict): A dictionary mapping raw user IDs to remapped user IDs.
                - item2id (dict): A dictionary mapping raw item IDs to remapped item IDs.
                - id2user (list): A list mapping remapped user IDs to raw user IDs.
                - id2item (list): A list mapping remapped item IDs to raw item IDs.

        Note:
            The remapped user and item IDs start from 1. The ID 0 is reserved for padding `[PAD]`.
        """
        self.log("[DATASET] Remapping user and item IDs...")
        for user, items in item_seqs.items():
            if user not in self.id_mapping["user2id"]:
                self.id_mapping["user2id"][user] = len(self.id_mapping["id2user"])
                self.id_mapping["id2user"].append(user)
            iids = []  # item id lists
            for item in items:
                if item not in self.id_mapping["item2id"]:
                    self.id_mapping["item2id"][item] = len(self.id_mapping["id2item"])
                    self.id_mapping["id2item"].append(item)
                iids.append(item)
            self.all_item_seqs[user] = iids
        return self.all_item_seqs, self.id_mapping

    def _process_reviews(self, input_path: str, output_path: str) -> tuple[dict, dict]:
        """
        Process the reviews from the input path and save the data to the output path.

        Args:
            input_path (str): The path to the input file containing the reviews.
            output_path (str): The path to save the data.

        Returns:
            all_item_seqs (dict): A dictionary containing the user-item sequences.
            id_mapping (dict): A dictionary containing data maps.
        """
        # Check if the processed data already exists
        seq_file = os.path.join(output_path, "all_item_seqs.json")
        id_mapping_file = os.path.join(output_path, "id_mapping.json")
        if os.path.exists(seq_file) and os.path.exists(id_mapping_file):
            self.log("[DATASET] Reviews have been processed...")
            with open(seq_file, "r") as f:
                all_item_seqs = json.load(f)
            with open(id_mapping_file, "r") as f:
                id_mapping = json.load(f)
            return all_item_seqs, id_mapping

        self.log("[DATASET] Processing reviews...")

        # Load reviews
        reviews = self._load_reviews(input_path)
        item_seqs = self._get_item_seqs(reviews)
        all_item_seqs, id_mapping = self._remap_ids(item_seqs)

        # Save data
        self.log("[DATASET] Saving mapping data...")
        with open(seq_file, "w") as f:
            json.dump(all_item_seqs, f)
        with open(id_mapping_file, "w") as f:
            json.dump(id_mapping, f)
        return all_item_seqs, id_mapping

    def _load_metadata(self, path: str, item2id: dict) -> dict:
        """
        Load metadata from a given path and filter it based on the provided data maps.

        Args:
            path (str): The path to the metadata file.
            item2id (dict): A dictionary mapping item raw tokens (ASIN) to their corresponding IDs.

        Returns:
            dict: A dictionary containing the filtered metadata.
        """
        self.log("[DATASET] Loading metadata...")
        data = {}
        item_asins = set(item2id.keys())
        for info in tqdm(self._parse_gz(path)):
            if info["asin"] not in item_asins:
                continue
            data[info["asin"]] = info
        return data

    def _sent_process(self, raw: str) -> str:
        """
        Process the raw input according to the raw data type and return a processed sentence.

        Args:
            raw (str): The raw input to be processed.

        Returns:
            str: The processed sentence.
        """
        sentence = ""
        if isinstance(raw, float):
            sentence += str(raw)
        elif len(raw) > 0 and isinstance(raw[0], list):
            for v1 in raw:
                for v in v1:
                    cleaned = clean_text(v).strip()
                    if cleaned:
                        if cleaned.endswith("."):
                            cleaned = cleaned[:-1]
                        sentence += cleaned
                        sentence += ", "
            sentence = sentence[:-2]
        elif isinstance(raw, list):
            items = []
            for v1 in raw:
                cleaned = clean_text(v1).strip()
                if cleaned:
                    if cleaned.endswith("."):
                        cleaned = cleaned[:-1]
                    items.append(cleaned)
            sentence = ", ".join(items)
        else:
            sentence = clean_text(raw).strip()
            if sentence.endswith("."):
                sentence = sentence[:-1]

        return sentence

    def _extract_meta_sentences(self, metadata: dict) -> dict:
        """
        Extracts meta sentences from the given metadata dictionary.

        Args:
            metadata (dict): A dictionary containing metadata information for each item.

        Returns:
            dict: A dictionary mapping items to their corresponding meta sentences.
        """
        self.log("[DATASET] Extracting meta sentences...")
        item2meta = {}
        for item, meta in tqdm(metadata.items()):
            meta_parts = []
            keys = set(meta.keys())

            features_mapping = {
                "title": "Title",
                "price": "Price",
                "brand": "Brand",
                "categories": "Category",
                "feature": "Features",
                "description": "Description",
            }

            for feature, label in features_mapping.items():
                if feature in keys and meta[feature]:
                    processed_value = self._sent_process(meta[feature])
                    if processed_value.strip():
                        if processed_value.endswith("."):
                            meta_parts.append(f"{label}: {processed_value}")
                        else:
                            meta_parts.append(f"{label}: {processed_value}.")

            meta_sentence = " ".join(meta_parts)
            item2meta[item] = meta_sentence
        return item2meta

    def _process_meta(self, input_path: str, output_path: str) -> Optional[dict]:
        """
        Process metadata based on the specified process type.

        Args:
            input_path (str): The path to the input metadata file.
            output_path (str): The path to save the processed metadata file.

        Returns:
            dict: A dictionary containing the item metadata.

        Raises:
            NotImplementedError: If the metadata processing type is not implemented.
        """
        process_mode = self.config["metadata"]
        meta_file = os.path.join(output_path, f"metadata.{process_mode}.json")
        if os.path.exists(meta_file):
            self.log("[DATASET] Metadata has been processed...")
            with open(meta_file, "r") as f:
                return json.load(f)

        self.log(f"[DATASET] Processing metadata, mode: {process_mode}")

        if process_mode == "none":
            # No metadata processing required
            return None

        item2meta = self._load_metadata(path=input_path, item2id=self.item2id)
        if process_mode == "raw":
            pass
        elif process_mode == "sentence":
            # Extract sentences from metadata
            item2meta = self._extract_meta_sentences(metadata=item2meta)
        else:
            raise NotImplementedError("Metadata processing type not implemented.")

        with open(meta_file, "w") as f:
            json.dump(item2meta, f)
        return item2meta

    def _download_and_process_raw(self):
        """
        Downloads and processes the raw data files.

        This method downloads the raw data files for reviews and metadata from the specified path,
        processes the raw data, and saves the processed data in the cache directory.

        Returns:
            None
        """
        # Download raw data files
        raw_data_path = os.path.join(self.cache_dir, "raw")
        os.makedirs(raw_data_path, exist_ok=True)
        with self.accelerator.main_process_first():  # only download once when ddp
            reviews_localpath = self._download_raw(path=raw_data_path, type="reviews")
            meta_localpath = self._download_raw(path=raw_data_path, type="meta")

        # Following https://github.com/RUCAIBox/CIKM2020-S3Rec/blob/master/data/data_process.py
        np.random.seed(12345)

        # Process raw data
        processed_data_path = os.path.join(self.cache_dir, "processed")
        os.makedirs(processed_data_path, exist_ok=True)

        self.all_item_seqs, self.id_mapping = self._process_reviews(
            input_path=reviews_localpath, output_path=processed_data_path
        )

        self.item2meta = self._process_meta(
            input_path=meta_localpath, output_path=processed_data_path
        )

    def __str__(self) -> str:
        return (
            f"[Dataset] {self.__class__.__name__}\n"
            f"\tNumber of users: {self.n_users}\n"
            f"\tNumber of items: {self.n_items}\n"
            f"\tNumber of interactions: {self.n_interactions}\n"
            f"\tAverage item sequence length: {self.avg_item_seq_len}"
        )

    @property
    def n_users(self):
        """
        Returns the number of users in the dataset.

        Returns:
            int: The number of users in the dataset.
        """
        return len(self.user2id)

    @property
    def n_items(self):
        """
        Returns the total number of items in the dataset.

        Returns:
            int: The number of items in the dataset.
        """
        return len(self.item2id)

    @property
    def n_interactions(self):
        """
        Returns the total number of interactions in the dataset.

        Returns:
            int: The total number of interactions.
        """
        n_inters = 0
        for user in self.all_item_seqs:
            n_inters += len(self.all_item_seqs[user])
        return n_inters

    @property
    def avg_item_seq_len(self):
        """
        Returns the average length of item sequences in the dataset.

        Returns:
            float: The average length of item sequences.
        """
        return self.n_interactions / self.n_users

    @property
    def user2id(self):
        """
        Returns the user-to-id mapping.

        Returns:
            dict: The user-to-id mapping.
        """
        return self.id_mapping["user2id"]

    @property
    def item2id(self):
        """
        Returns the item-to-id mapping.

        Returns:
            dict: The item-to-id mapping.
        """
        return self.id_mapping["item2id"]

    def _leave_one_out(self):
        """
        Splits the dataset into train, validation, and test sets using the leave-one-out strategy.

        Returns:
            dict: A dictionary containing the train, validation, and test datasets.
                  Each dataset is represented as a dictionary with 'user' and 'item_seq' keys.
                  The 'user' key contains a list of users, and the 'item_seq' key contains a list of item sequences.
        """
        datasets = {
            "train": {"user": [], "item_seq": []},
            "val": {"user": [], "item_seq": []},
            "test": {"user": [], "item_seq": []},
        }
        for user in self.all_item_seqs:
            datasets["test"]["user"].append(user)
            datasets["test"]["item_seq"].append(self.all_item_seqs[user])
            if len(self.all_item_seqs[user]) > 1:
                datasets["val"]["user"].append(user)
                datasets["val"]["item_seq"].append(self.all_item_seqs[user][:-1])
            if len(self.all_item_seqs[user]) > 2:
                datasets["train"]["user"].append(user)
                datasets["train"]["item_seq"].append(self.all_item_seqs[user][:-2])
        for split in datasets:
            datasets[split] = Dataset.from_dict(datasets[split])
        return datasets

    def _sliding_train(self, min_hist=2, max_hist=50):
        """Expand training prefixes only; validation/test retain their leave-one-out targets.

        History lengths exclude the target, and held-out targets never become training labels."""
        datasets = {
            "train": {"user": [], "item_seq": []},
            "val": {"user": [], "item_seq": []},
            "test": {"user": [], "item_seq": []},
        }

        for user, seq in self.all_item_seqs.items():
            L = len(seq)

            datasets["test"]["user"].append(user)
            datasets["test"]["item_seq"].append(seq)

            if L > 1:
                datasets["val"]["user"].append(user)
                datasets["val"]["item_seq"].append(seq[:-1])

            if L > 2:
                hi_max = min(L - 3, max_hist)

                if hi_max >= min_hist:
                    for t in range(min_hist, hi_max + 1):
                        datasets["train"]["user"].append(user)
                        datasets["train"]["item_seq"].append(seq[: t + 1])

        for split in datasets:
            datasets[split] = Dataset.from_dict(datasets[split])
        return datasets

    def log(self, message, level="info"):
        from reproduced.diffgrm.utils import log

        return log(message, self.config["accelerator"], self.logger, level=level)

    def split(self):
        """
        Split the dataset into train, validation, and test sets based on the specified split strategy.

        Returns:
            datasets (dict): A dictionary containing the train and test datasets.
        """
        if self.split_data is not None:
            return self.split_data

        strategy = self.config.get("split", "leave_one_out")

        val = self.config.get("train_sliding", False)
        slide = val if isinstance(val, bool) else str(val).lower() == "true"

        if strategy in ["leave_one_out", "last_out"]:
            if slide:
                datasets = self._sliding_train(
                    min_hist=self.config.get("min_hist_len", 2),
                    max_hist=self.config.get("max_hist_len", 50),
                )
            else:
                datasets = self._leave_one_out()
        else:
            raise NotImplementedError(f"Split strategy [{strategy}] not implemented.")

        self.split_data = datasets
        return self.split_data


def stack_to_tensor(seq, dtype=None):
    """Stack batch values and optionally convert their dtype."""
    if torch.is_tensor(seq[0]):
        out = torch.stack(seq, dim=0)
        return out.to(dtype) if dtype is not None else out
    return torch.tensor(seq, dtype=(dtype if dtype is not None else torch.long))


def collate_fn_train(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Stack histories, decoder inputs and target labels for training."""
    return {
        "history_sid": stack_to_tensor([b["history_sid"] for b in batch]),  # [B, S, n_digit]
        "history_mask": stack_to_tensor(
            [b["history_mask"] for b in batch], dtype=torch.bool
        ),  # [B, S]
        "decoder_input_ids": stack_to_tensor(
            [b["decoder_input_ids"] for b in batch]
        ),  # [B, n_digit]
        "decoder_labels": stack_to_tensor([b["decoder_labels"] for b in batch]),  # [B, n_digit]
    }


def collate_fn_val(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Stack histories, padding masks and target SIDs for evaluation."""
    return {
        "history_sid": stack_to_tensor([b["history_sid"] for b in batch]),
        "history_mask": stack_to_tensor([b["history_mask"] for b in batch], dtype=torch.bool),
        "labels": stack_to_tensor([b["labels"] for b in batch]),
    }


def collate_fn_test(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Use the validation batch layout for test evaluation."""
    return collate_fn_val(batch)
