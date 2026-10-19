# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
from collections import OrderedDict, defaultdict
from logging import getLogger
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm
from transformers.optimization import get_scheduler

from reproduced.rpg.evaluator import Evaluator
from reproduced.rpg.utils import config_for_log, get_file_name, get_total_steps, log
from sidrec.experiments.local import log_native_metrics

if TYPE_CHECKING:
    from reproduced.rpg.tokenizer import RPGTokenizer


class Trainer:
    """Train RPG with native cosine scheduling and validation checkpoint selection."""

    def __init__(self, config: dict, model: torch.nn.Module, tokenizer: RPGTokenizer):
        self.config = config
        self.model = model
        self.accelerator = config["accelerator"]
        self.evaluator = Evaluator(config, tokenizer)
        self.logger = getLogger()

        self.saved_model_ckpt = self.config.get("checkpoint_path") or os.path.join(
            self.config["ckpt_dir"], get_file_name(self.config, suffix=".pth")
        )
        os.makedirs(os.path.dirname(self.saved_model_ckpt), exist_ok=True)

    def fit(self, train_dataloader, val_dataloader):
        """
        Trains the model using the provided training and validation dataloaders.

        Args:
            train_dataloader: The dataloader for training data.
            val_dataloader: The dataloader for validation data.
        """
        optimizer = AdamW(
            self.model.parameters(), lr=self.config["lr"], weight_decay=self.config["weight_decay"]
        )

        total_n_steps = get_total_steps(self.config, train_dataloader)
        if total_n_steps == 0:
            self.log("No training steps needed.")
            return None, None

        scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=self.config["warmup_steps"],
            num_training_steps=total_n_steps,
        )

        self.model, optimizer, train_dataloader, val_dataloader, scheduler = (
            self.accelerator.prepare(
                self.model, optimizer, train_dataloader, val_dataloader, scheduler
            )
        )
        self.accelerator.init_trackers(
            project_name=get_file_name(self.config, suffix=""),
            config=config_for_log(self.config),
            init_kwargs={"tensorboard": {"flush_secs": 60}},
        )

        n_epochs = np.ceil(total_n_steps / len(train_dataloader)).astype(int)
        best_epoch = 0
        best_val_score = -1

        for epoch in range(n_epochs):
            # Training
            self.model.train()
            total_loss = 0.0
            train_progress_bar = tqdm(
                train_dataloader,
                total=len(train_dataloader),
                desc=f"Training - [Epoch {epoch + 1}]",
            )
            for batch in train_progress_bar:
                optimizer.zero_grad()
                outputs = self.model(batch)
                loss = outputs.loss
                self.accelerator.backward(loss)
                if self.config["max_grad_norm"] is not None:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.config["max_grad_norm"]
                    )
                optimizer.step()
                scheduler.step()
                total_loss = total_loss + loss.item()

            log_native_metrics(
                self.config, {"Loss/train_loss": total_loss / len(train_dataloader)}, step=epoch + 1
            )
            self.log(f"[Epoch {epoch + 1}] Train Loss: {total_loss / len(train_dataloader)}")

            # Evaluation
            if (epoch + 1) % self.config["eval_interval"] == 0:
                all_results = self.evaluate(val_dataloader, split="val")
                if self.accelerator.is_main_process:
                    for key in all_results:
                        log_native_metrics(
                            self.config, {f"Val_Metric/{key}": all_results[key]}, step=epoch + 1
                        )
                    self.log(f"[Epoch {epoch + 1}] Val Results: {all_results}")
                val_score = all_results[self.config["val_metric"]]
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_epoch = epoch + 1
                    if self.accelerator.is_main_process:
                        if self.config["use_ddp"]:  # unwrap model for saving
                            unwrapped_model = self.accelerator.unwrap_model(self.model)
                            torch.save(unwrapped_model.state_dict(), self.saved_model_ckpt)
                        else:
                            torch.save(self.model.state_dict(), self.saved_model_ckpt)
                        self.log(
                            f"[Epoch {epoch + 1}] Saved model checkpoint to {self.saved_model_ckpt}"
                        )

                if (
                    self.config["patience"] is not None
                    and epoch + 1 - best_epoch >= self.config["patience"]
                ):
                    self.log(f"Early stopping at epoch {epoch + 1}")
                    break
        self.log(f"Best epoch: {best_epoch}, Best val score: {best_val_score}")
        return best_epoch, best_val_score

    def evaluate(self, dataloader, split="test"):
        """
        Evaluate the model on the given dataloader.

        Args:
            dataloader (torch.utils.data.DataLoader): The dataloader to evaluate on.
            split (str, optional): The split name. Defaults to 'test'.

        Returns:
            OrderedDict: A dictionary containing the evaluation results.
        """
        self.model.eval()

        all_results = defaultdict(list)
        val_progress_bar = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"Eval - {split}",
        )
        for batch in val_progress_bar:
            with torch.no_grad():
                batch = {k: v.to(self.accelerator.device) for k, v in batch.items()}
                if self.config["use_ddp"]:  # ddp, gather data from all devices for evaluation
                    preds = self.accelerator.unwrap_model(self.model).generate(
                        batch, n_return_sequences=self.evaluator.maxk
                    )
                    if isinstance(preds, tuple):
                        preds, n_visited_items = preds
                        all_preds, all_labels, all_n_visited_items = (
                            self.accelerator.gather_for_metrics(
                                (preds, batch["labels"], n_visited_items)
                            )
                        )
                        all_preds = (all_preds, all_n_visited_items)
                    else:
                        all_preds, all_labels = self.accelerator.gather_for_metrics(
                            (preds, batch["labels"])
                        )
                    results = self.evaluator.calculate_metrics(all_preds, all_labels)
                else:
                    preds = self.model.generate(batch, n_return_sequences=self.evaluator.maxk)
                    results = self.evaluator.calculate_metrics(preds, batch["labels"])

                for key, value in results.items():
                    all_results[key].append(value)

        output_results = OrderedDict()
        for metric in self.config["metrics"]:
            for k in self.config["topk"]:
                key = f"{metric}@{k}"
                output_results[key] = torch.cat(all_results[key]).mean().item()
        output_results["n_visited_items"] = torch.cat(all_results["n_visited_items"]).mean().item()
        return output_results

    def end(self):
        """
        Ends the training process and releases any used resources
        """
        self.accelerator.end_training()

    def log(self, message, level="info"):
        return log(message, self.config["accelerator"], self.logger, level=level)
