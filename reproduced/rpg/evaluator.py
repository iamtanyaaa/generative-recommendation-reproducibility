# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import torch

from sidrec.evaluation.metrics import ndcg_at_k, recall_at_k


class Evaluator:
    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.metric2func = {"recall": self.recall_at_k, "ndcg": self.ndcg_at_k}

        self.eos_token = self.tokenizer.eos_token
        self.maxk = max(config["topk"])

    def calculate_pos_index(self, preds, labels):
        preds = preds.detach().cpu()
        labels = labels.detach().cpu()
        assert preds.shape[1] == self.maxk, f"preds.shape[1] = {preds.shape[1]} != {self.maxk}"

        pos_index = torch.zeros((preds.shape[0], self.maxk), dtype=torch.bool)
        for i in range(preds.shape[0]):
            cur_label = labels[i].tolist()
            if self.eos_token in cur_label:
                eos_pos = cur_label.index(self.eos_token)
                cur_label = cur_label[:eos_pos]
            for j in range(self.maxk):
                cur_pred = preds[i, j].tolist()
                if cur_pred == cur_label:
                    pos_index[i, j] = True
                    break
        return pos_index

    def recall_at_k(self, pos_index, k):
        return recall_at_k(pos_index, k)

    def ndcg_at_k(self, pos_index, k):
        return ndcg_at_k(pos_index, k)

    def calculate_metrics(self, preds, labels):
        if isinstance(preds, tuple):
            preds, n_visited_items = preds
        else:
            n_visited_items = torch.FloatTensor([len(self.tokenizer.item2tokens)] * preds.shape[0])
        results = {}
        pos_index = self.calculate_pos_index(preds, labels)
        for metric in self.config["metrics"]:
            for k in self.config["topk"]:
                results[f"{metric}@{k}"] = self.metric2func[metric](pos_index, k)
        results["n_visited_items"] = n_visited_items
        return results
