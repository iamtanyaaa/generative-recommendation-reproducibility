# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import math
import os
from logging import getLogger
from typing import TYPE_CHECKING

import numpy as np
from sentence_transformers import SentenceTransformer

if TYPE_CHECKING:
    from reproduced.rpg.data import AmazonReviews2014


class RPGTokenizer:
    """Native item embeddings, OPQ semantic IDs and recommendation examples.

    Token 0 is padding; each codebook occupies its own offset range, followed by EOS."""

    def __init__(self, config: dict, dataset: AmazonReviews2014):
        self.n_codebook_bits = self._get_codebook_bits(config["codebook_size"])
        self.index_factory = (
            f"OPQ{config['n_codebook']},IVF1,PQ{config['n_codebook']}x{self.n_codebook_bits}"
        )

        self.config = config
        self.logger = getLogger()
        self.eos_token = None
        self.collate_fn = {"train": None, "val": None, "test": None}
        self.item2id = dataset.item2id
        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping["id2item"]
        self.item2tokens = self._init_tokenizer(dataset)
        self.eos_token = self.n_digit * self.codebook_size + 1
        self.ignored_label = -100

    @property
    def n_digit(self):
        """Number of semantic codebooks."""
        return self.config["n_codebook"]

    @property
    def codebook_size(self):
        """Number of entries in each codebook."""
        return self.config["codebook_size"]

    @property
    def max_token_seq_len(self) -> int:
        """Maximum number of history items."""
        return self.config["max_item_seq_len"]

    @property
    def vocab_size(self) -> int:
        """Vocabulary including padding, codebook offsets and EOS."""
        return self.eos_token + 1

    def _get_codebook_bits(self, n_codebook):
        x = math.log2(n_codebook)
        assert x.is_integer() and x >= 0, "Invalid value for n_codebook"
        return int(x)

    def _encode_sent_emb(self, dataset: AmazonReviews2014, output_path: str):
        """Encode native item texts in catalog order and save their float vectors."""
        assert self.config["metadata"] == "sentence", "RPGTokenizer requires sentence metadata."

        meta_sentences = []  # 1-base, meta_sentences[0] -> item_id = 1
        for i in range(1, dataset.n_items):
            meta_sentences.append(dataset.item2meta[dataset.id_mapping["id2item"][i]])

        encoder = self.config["sent_emb_model"]
        if encoder.startswith("text-embedding-"):
            raise ValueError("Closed API encoders are unsupported; use a local Sentence-T5 model")
        sent_emb_model = SentenceTransformer(encoder).to(self.config["device"])
        sent_embs = sent_emb_model.encode(
            meta_sentences,
            convert_to_numpy=True,
            batch_size=self.config["sent_emb_batch_size"],
            show_progress_bar=True,
            device=self.config["device"],
        )
        sent_embs.tofile(output_path)
        return sent_embs

    def _get_items_for_training(self, dataset: AmazonReviews2014) -> np.ndarray:
        """Select catalog rows appearing in the native training sequences."""
        items_for_training = set()
        for item_seq in dataset.split_data["train"]["item_seq"]:
            for item in item_seq:
                items_for_training.add(item)
        self.log(
            f"[TOKENIZER] Items for training: {len(items_for_training)} of {dataset.n_items - 1}"
        )
        mask = np.zeros(dataset.n_items - 1, dtype=bool)
        for item in items_for_training:
            mask[dataset.item2id[item] - 1] = True
        return mask

    def _generate_semantic_id_opq(self, sent_embs, sem_ids_path, train_mask):
        """Fit OPQ/PQ on training items and encode the full catalog."""
        import faiss

        if self.config["opq_use_gpu"]:
            res = faiss.StandardGpuResources()
            res.setTempMemory(1024 * 1024 * 512)
            co = faiss.GpuClonerOptions()
            co.useFloat16 = self.n_digit >= 56
        faiss.omp_set_num_threads(self.config["faiss_omp_num_threads"])
        index = faiss.index_factory(
            sent_embs.shape[1], self.index_factory, faiss.METRIC_INNER_PRODUCT
        )
        self.log("[TOKENIZER] Training index...")
        if self.config["opq_use_gpu"]:
            index = faiss.index_cpu_to_gpu(res, self.config["opq_gpu_id"], index, co)
        index.train(sent_embs[train_mask])
        index.add(sent_embs)
        if self.config["opq_use_gpu"]:
            index = faiss.index_gpu_to_cpu(index)

        ivf_index = faiss.downcast_index(index.index)
        invlists = faiss.extract_index_ivf(ivf_index).invlists
        ls = invlists.list_size(0)
        pq_codes = faiss.rev_swig_ptr(invlists.get_codes(0), ls * invlists.code_size)
        pq_codes = pq_codes.reshape(-1, invlists.code_size)

        faiss_sem_ids = []
        n_bytes = pq_codes.shape[1]
        for u8code in pq_codes:
            bs = faiss.BitstringReader(faiss.swig_ptr(u8code), n_bytes)
            code = []
            for i in range(self.n_digit):
                code.append(bs.read(self.n_codebook_bits))
            faiss_sem_ids.append(code)
        pq_codes = np.array(faiss_sem_ids)

        item2sem_ids = {}
        for i in range(pq_codes.shape[0]):
            item = self.id2item[i + 1]
            item2sem_ids[item] = tuple(pq_codes[i].tolist())
        self.log(f"[TOKENIZER] Saving semantic IDs to {sem_ids_path}...")
        with open(sem_ids_path, "w") as f:
            json.dump(item2sem_ids, f)

    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict:
        """Apply per-codebook offsets, reserving zero for padding."""
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            for digit in range(self.n_digit):
                # "+ 1" as 0 is reserved for padding
                tokens[digit] += self.codebook_size * digit + 1
            item2sem_ids[item] = tuple(tokens)
        return item2sem_ids

    def _init_tokenizer(self, dataset: AmazonReviews2014):
        """Load prepared SIDs, or fit them only when preparation is allowed."""
        # Load semantic IDs
        sem_ids_path = os.path.join(
            dataset.cache_dir,
            "processed",
            f"{os.path.basename(self.config['sent_emb_model'])}_{self.index_factory}.sem_ids",
        )

        if not os.path.exists(sem_ids_path):
            if not self.config.get("allow_sid_fit", True):
                raise FileNotFoundError(f"Prepared SID file is missing: {sem_ids_path}")
            # Load or encode sentence embeddings
            sent_emb_path = os.path.join(
                dataset.cache_dir,
                "processed",
                f"{os.path.basename(self.config['sent_emb_model'])}.sent_emb",
            )
            if os.path.exists(sent_emb_path):
                self.log(f"[TOKENIZER] Loading sentence embeddings from {sent_emb_path}...")
                sent_embs = np.fromfile(sent_emb_path, dtype=np.float32).reshape(
                    -1, self.config["sent_emb_dim"]
                )
            else:
                self.log("[TOKENIZER] Encoding sentence embeddings...")
                sent_embs = self._encode_sent_emb(dataset, sent_emb_path)
            # PCA
            if self.config["sent_emb_pca"] > 0:
                self.log("[TOKENIZER] Applying PCA to sentence embeddings...")
                from sklearn.decomposition import PCA

                pca = PCA(n_components=self.config["sent_emb_pca"], whiten=True)
                sent_embs = pca.fit_transform(sent_embs)
            self.log(f"[TOKENIZER] Sentence embeddings shape: {sent_embs.shape}")

            # Generate semantic IDs
            training_item_mask = self._get_items_for_training(dataset)
            self._generate_semantic_id_opq(sent_embs, sem_ids_path, training_item_mask)

        self.log(f"[TOKENIZER] Loading semantic IDs from {sem_ids_path}...")
        with open(sem_ids_path, encoding="utf-8") as handle:
            item2sem_ids = json.load(handle)
        item2tokens = self._sem_ids_to_tokens(item2sem_ids)

        return item2tokens

    def _tokenize_first_n_items(self, item_seq: list) -> tuple:
        """Create next-item labels for every position in the initial history window."""
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens

        pad_lens = self.max_token_seq_len - seq_lens
        input_ids.extend([0] * pad_lens)
        attention_mask.extend([0] * pad_lens)

        labels = [self.item2id[item] for item in item_seq[1:]]
        labels.extend([self.ignored_label] * pad_lens)

        return input_ids, attention_mask, labels, seq_lens

    def _tokenize_later_items(self, item_seq: list, pad_labels: bool = True) -> tuple:
        """Create a history window with only its last target supervised."""
        input_ids = [self.item2id[item] for item in item_seq[:-1]]
        seq_lens = len(input_ids)
        attention_mask = [1] * seq_lens
        labels = [self.ignored_label] * seq_lens
        labels[-1] = self.item2id[item_seq[-1]]

        pad_lens = self.max_token_seq_len - seq_lens
        input_ids.extend([0] * pad_lens)
        attention_mask.extend([0] * pad_lens)
        if pad_labels:
            labels.extend([self.ignored_label] * pad_lens)

        return input_ids, attention_mask, labels, seq_lens

    def tokenize_function(self, example: dict, split: str) -> dict:
        """
        Tokenizes the input example based on the specified split.

        Args:
            example (dict): The input example containing the item sequence.
            split (str): The split type ('train' or 'val' or 'test').

        Returns:
            dict: A dictionary containing the tokenized input, attention mask, and labels.
        """
        max_item_seq_len = self.config["max_item_seq_len"]
        item_seq = example["item_seq"][0]
        if split == "train":
            n_return_examples = max(len(item_seq) - max_item_seq_len, 1)

            # Tokenize the first n items if len(item_seq) <= max_item_seq_len + 1
            input_ids, attention_mask, labels, seq_lens = self._tokenize_first_n_items(
                # Add 1 as the target item is not included in the input sequence
                item_seq=item_seq[: min(len(item_seq), max_item_seq_len + 1)]
            )
            all_input_ids, all_attention_mask, all_labels, all_seq_lens = (
                [input_ids],
                [attention_mask],
                [labels],
                [seq_lens],
            )

            # Tokenize the later items if len(item_seq) > max_item_seq_len + 1
            for i in range(1, n_return_examples):
                cur_item_seq = item_seq[i : i + max_item_seq_len + 1]
                input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
                    cur_item_seq
                )
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_seq_lens.append(seq_lens)

            return {
                "input_ids": all_input_ids,
                "attention_mask": all_attention_mask,
                "labels": all_labels,
                "seq_lens": all_seq_lens,
            }
        else:
            input_ids, attention_mask, labels, seq_lens = self._tokenize_later_items(
                item_seq=item_seq[-(max_item_seq_len + 1) :], pad_labels=False
            )
            return {
                "input_ids": [input_ids],
                "attention_mask": [attention_mask],
                "labels": [labels[-1:]],
                "seq_lens": [seq_lens],
            }

    def tokenize(self, datasets: dict) -> dict:
        """
        Tokenizes the given datasets.

        Args:
            datasets (dict): A dictionary of datasets to tokenize.

        Returns:
            dict: A dictionary of tokenized datasets.
        """
        tokenized_datasets = {}
        for split in datasets:
            tokenized_datasets[split] = datasets[split].map(
                lambda t: self.tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=self.config["num_proc"],
                desc=f"Tokenizing {split} set: ",
            )

        for split in datasets:
            tokenized_datasets[split].set_format(type="torch")

        return tokenized_datasets

    @property
    def padding_token(self):
        return 0

    def log(self, message, level="info"):
        from reproduced.rpg.utils import log

        return log(message, self.config["accelerator"], self.logger, level=level)
