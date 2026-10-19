from __future__ import annotations

import collections
import json
import os
from logging import getLogger
from pathlib import Path

from datasets import Dataset, load_dataset
from tqdm import tqdm

from reproduced.llada_rec.utils import clean_text


class AmazonReviews2023:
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
        self.max_users = config["max_users"]

        self.category = config["category"]
        self._check_available_category()
        self.log(f"[DATASET] Amazon Reviews 2023 for category: {self.category}")

        self.cache_dir = os.path.join(config["cache_dir"], "AmazonReviews2023", self.category)
        self._download_and_process_raw()

    def _check_available_category(self):
        """
        Checks if the `self.category` is available in the dataset.

        Raises:
            AssertionError: If the specified category is not available.
        """
        available_categories = [
            "All_Beauty",
            "Amazon_Fashion",
            "Appliances",
            "Art_Crafts_and_Sewing",
            "Automotive",
            "Baby_Products",
            "Beauty_and_Personal_Care",
            "Books",
            "CDs_and_Vinyl",
            "Cell_Phones_and_Accessories",
            "Clothing_Shoes_and_Jewelry",
            "Digital_Music",
            "Electronics",
            "Gift_Cards",
            "Grocery_and_Gourmet_Food",
            "Handmade_Products",
            "Health_and_Household",
            "Health_and_Personal_Care",
            "Home_and_Kitchen",
            "Industrial_and_Scientific",
            "Kindle_Store",
            "Magazine_Subscriptions",
            "Movies_and_TV",
            "Musical_Instruments",
            "Office_Products",
            "Patio_Lawn_and_Garden",
            "Pet_Supplies",
            "Software",
            "Sports_and_Outdoors",
            "Subscription_Boxes",
            "Tools_and_Home_Improvement",
            "Toys_and_Games",
            "Unknown",
            "Video_Games",
        ]
        assert self.category in available_categories, (
            f'Category "{self.category}" not available. '
            f"Available categories: {available_categories}"
        )

        if self.config["kcore"] == "5core":
            if self.category in [
                "Amazon_Fashion",
                "Appliances",
                "Digital_Music",
                "Handmade_Products",
                "Health_and_Personal_Care",
                "Subscription_Boxes",
            ]:
                raise ValueError(
                    f'[DATASET] Category "{self.category}" does not have 5-core '
                    f"reviews. Using 5-core reviews for other categories."
                )

    def _remap_ids(self, datasets, output_path: str):
        id_mapping_file = os.path.join(output_path, "id_mapping.json")
        if os.path.exists(id_mapping_file):
            self.log(f"[DATASET] Loading id mapping from {id_mapping_file}")
            id_mapping = json.load(open(id_mapping_file, "r"))
            return id_mapping

        self.log("[DATASET] Creating id mapping")
        for split in ["train", "valid", "test"]:
            dataset = datasets[split]
            for user_id, item_id, history in zip(
                dataset["user_id"],
                dataset["parent_asin"],
                dataset["history"],
            ):
                if user_id not in self.id_mapping["user2id"]:
                    self.id_mapping["user2id"][user_id] = len(self.id_mapping["user2id"])
                    self.id_mapping["id2user"].append(user_id)
                if item_id not in self.id_mapping["item2id"]:
                    self.id_mapping["item2id"][item_id] = len(self.id_mapping["item2id"])
                    self.id_mapping["id2item"].append(item_id)
                items_in_history = history.split(" ")
                for item in items_in_history:
                    if item not in self.id_mapping["item2id"]:
                        self.id_mapping["item2id"][item] = len(self.id_mapping["item2id"])
                        self.id_mapping["id2item"].append(item)

        with open(id_mapping_file, "w") as f:
            json.dump(self.id_mapping, f)
        return self.id_mapping

    def _feature_process(self, feature):
        sentence = ""
        if isinstance(feature, float):
            sentence += str(feature)
            sentence += "."
        elif isinstance(feature, list) and len(feature) > 0:
            for v in feature:
                sentence += clean_text(v)
                sentence += ", "
            sentence = sentence[:-2]
            sentence += "."
        else:
            sentence = clean_text(feature)
        return sentence + " "

    def _clean_metadata(self, example, concat=True):

        features_needed = ["title", "features", "categories", "description"]
        if concat:
            meta_text = ""
            for feature in features_needed:
                meta_text += self._feature_process(example[feature])
            example["cleaned_metadata"] = meta_text
        else:
            for feature in features_needed:
                meta_text = self._feature_process(example[feature])
                example[feature] = meta_text.strip()

        return example

    def _extract_meta_sentences(self, meta_dataset):
        processed_meta_dataset = []
        for example in tqdm(meta_dataset, desc="Processing metadata"):
            processed_meta_dataset.append(self._clean_metadata(example))

        item2meta = {}
        for example in tqdm(processed_meta_dataset, desc="Extracting metadata"):
            parent_asin = example["parent_asin"]
            item2meta[parent_asin] = example["cleaned_metadata"]

        return item2meta

    def _extract_meta_sentence_features(self, meta_dataset):

        features_needed = ["title", "features", "categories", "description"]

        meta_dataset = [self._clean_metadata(row, concat=False) for row in meta_dataset]

        item2meta = collections.defaultdict(dict)
        for example in meta_dataset:
            parent_asin = example["parent_asin"]
            for feature in features_needed:
                item2meta[parent_asin][feature] = example[feature]

        return item2meta

    def _process_meta(self, output_path: str):
        process_mode = self.config["metadata"]
        meta_file = os.path.join(output_path, f"metadata.{process_mode}.json")
        if os.path.exists(meta_file):
            self.log("[DATASET] Metadata has been processed...")
            item2meta = json.load(open(meta_file, "r"))
            return item2meta

        self.log(f"[DATASET] Processing metadata, mode: {process_mode}")

        if process_mode == "none":
            # No metadata processing required
            return None

        meta_data_list = []
        with open(os.path.join(self.cache_dir, "raw", f"meta_{self.category}.jsonl"), "r") as fp:
            for line in tqdm(fp, desc="Reading meta data"):
                meta_data_list.append(json.loads(line.strip()))

        meta_dataset = []
        for example in tqdm(meta_data_list, desc="Filtering meta data"):
            if example["parent_asin"] in self.id_mapping["item2id"]:
                meta_dataset.append(example)

        self.log(
            f"[DATASET] {len(meta_dataset)} of "
            f"{len(self.id_mapping['item2id']) - 1} items have meta data."
        )

        if process_mode == "sentence":
            item2meta = self._extract_meta_sentences(meta_dataset=meta_dataset)
        elif process_mode == "sentence_feature":
            item2meta = self._extract_meta_sentence_features(meta_dataset=meta_dataset)
        else:
            raise NotImplementedError(f'Metadata processing mode "{process_mode}" not implemented.')

        with open(meta_file, "w") as f:
            json.dump(item2meta, f)
        return item2meta

    def _merge_augmented_dataset(self, datasets, output_path: str):
        seq_file = os.path.join(output_path, "all_item_seqs.json")
        if os.path.exists(seq_file):
            self.log(f"[DATASET] Loading merged dataset from {seq_file}")
            all_item_seqs = json.load(open(seq_file, "r"))
            return all_item_seqs

        self.log("[DATASET] Merging augmented dataset")
        for split in ["train", "valid", "test"]:
            for user, parent_asin, history in zip(
                datasets[split]["user_id"],
                datasets[split]["parent_asin"],
                datasets[split]["history"],
            ):
                items_in_history = history.split(" ")
                items_in_history.append(parent_asin)
                if user not in self.all_item_seqs:
                    self.all_item_seqs[user] = []
                if len(items_in_history) > len(self.all_item_seqs[user]):
                    self.all_item_seqs[user] = items_in_history

        with open(seq_file, "w") as f:
            json.dump(self.all_item_seqs, f)
        return self.all_item_seqs

    def _filter_non_history(self, datasets):
        """
        Filters out examples from the datasets that have an empty 'history' field.

        Args:
            datasets (dict): A dictionary containing the datasets for 'train', 'valid', and 'test' splits.

        Returns:
            dict: A dictionary containing the filtered datasets for 'train', 'valid', and 'test' splits.
        """
        for split in ["train", "valid", "test"]:
            datasets[split] = datasets[split].filter(
                lambda t: (t["history"] is not None) and (len(t["history"]) > 0)
            )
        return datasets

    def _timestamp_split(self, datasets):
        split_data = {}
        for split in ["train", "valid", "test"]:
            split_data[split] = {"user": [], "item_seq": []}
            for user, parent_asin, history in zip(
                datasets[split]["user_id"],
                datasets[split]["parent_asin"],
                datasets[split]["history"],
            ):
                items_in_history = history.split(" ")
                items_in_history.append(parent_asin)
                split_data[split]["user"].append(user)
                split_data[split]["item_seq"].append(items_in_history)
        return {"val" if k == "valid" else k: Dataset.from_dict(v) for k, v in split_data.items()}

    def _download_and_process_raw(self):
        """
        Downloads and processes the raw data for the AmazonReviews2023 dataset.

        This method performs the following steps:
        1. Downloads the processed reviews dataset from the McAuley-Lab/Amazon-Reviews-2023 repository.
        2. Filters out non-history datasets.
        3. Creates a directory for storing the processed data.
        4. Remaps the IDs in the datasets.
        5. Downloads and processes the metadata.
        6. Merges the augmented dataset to fit the whole codebase.
        """

        processed_data_path = os.path.join(self.cache_dir, "processed")
        if os.path.exists(processed_data_path) and self.config["split"] != "timestamp":
            datasets = None
        else:
            raw_data_dir = os.path.join(self.cache_dir, "raw")

            if os.path.isdir(raw_data_dir):
                self.logger.info(f"[DATASET] Loading raw data from {raw_data_dir}")
                datasets = load_dataset(
                    "csv",
                    data_files={
                        split: os.path.join(raw_data_dir, f"{self.category}.{split}.csv")
                        for split in ["train", "valid", "test"]
                    },
                )
            else:
                # Download processed reviews
                with self.accelerator.main_process_first():  # only download once when ddp
                    HF_url = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/benchmark"

                    datasets = load_dataset(
                        "csv",
                        data_files={
                            split: f"{HF_url}/{self.config['kcore']}/{self.config['split']}_w_his/{self.category}.{split}.csv"
                            for split in ["train", "valid", "test"]
                        },
                        cache_dir=self.cache_dir,
                    )

            datasets = self._filter_non_history(datasets)

            processed_data_path = os.path.join(self.cache_dir, "processed")
            os.makedirs(processed_data_path, exist_ok=True)

        self.id_mapping = self._remap_ids(datasets=datasets, output_path=processed_data_path)

        # Download and process metadata
        self.item2meta = self._process_meta(output_path=processed_data_path)

        # The original benchmark has been augmented
        # Merge to fit the whole codebase
        self.all_item_seqs = self._merge_augmented_dataset(
            datasets=datasets, output_path=processed_data_path
        )

        if self.config["split"] == "timestamp":
            self.split_data = self._timestamp_split(datasets)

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

        max_users = min(self.max_users, len(self.all_item_seqs))
        self.log(f"Using {max_users} users for training")

        count = 0
        for user in self.all_item_seqs:
            datasets["test"]["user"].append(user)
            datasets["test"]["item_seq"].append(self.all_item_seqs[user])
            if len(self.all_item_seqs[user]) > 1:
                datasets["val"]["user"].append(user)
                datasets["val"]["item_seq"].append(self.all_item_seqs[user][:-1])
            if len(self.all_item_seqs[user]) > 2:
                datasets["train"]["user"].append(user)
                datasets["train"]["item_seq"].append(self.all_item_seqs[user][:-2])

            count += 1
            if count >= max_users:
                break

        for split in datasets:
            datasets[split] = Dataset.from_dict(datasets[split])
        return datasets

    def log(self, message, level="info"):
        from reproduced.llada_rec.utils import log

        return log(message, self.config["accelerator"], self.logger, level=level)

    def split(self):
        """
        Split the dataset into train, validation, and test sets based on the specified split strategy.

        Returns:
            datasets (dict): A dictionary containing the train and test datasets.
        """
        if self.split_data is not None:
            return self.split_data

        split_strategy = self.config["split"]
        if split_strategy in ["leave_one_out", "last_out"]:
            datasets = self._leave_one_out()
        else:
            raise NotImplementedError(f"Split strategy [{split_strategy}] not implemented.")

        self.split_data = datasets
        return self.split_data


def validate_cache(cache: Path, category: str) -> None:
    """Require local native inputs and reject partially built native caches."""
    folder = cache / "AmazonReviews2023" / category
    processed = folder / "processed"
    if processed.exists():
        required = [
            processed / name
            for name in (
                "id_mapping.json",
                "all_item_seqs.json",
                "metadata.sentence.json",
            )
        ]
    else:
        required = [
            folder / "raw" / f"{category}.{split}.csv" for split in ("train", "valid", "test")
        ]
        required.append(folder / "raw" / f"meta_{category}.jsonl")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing native data files: " + ", ".join(missing))
