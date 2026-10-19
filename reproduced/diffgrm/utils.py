# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import datetime
import html
import os
import re
import sys
from logging import getLogger
from typing import TYPE_CHECKING, Optional, Union

import requests
import torch
import yaml
from accelerate.utils import set_seed

if TYPE_CHECKING:
    from reproduced.diffgrm.data import AmazonReviews2014


def init_seed(seed, reproducibility):
    r"""init random seed for random functions in numpy, torch, cuda and cudnn

    Args:
        seed (int): random seed
        reproducibility (bool): Whether to require reproducibility
    """

    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    if reproducibility:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def get_local_time():
    r"""Get current time

    Returns:
        str: current time
    """
    cur = datetime.datetime.now()
    cur = cur.strftime("%b-%d-%Y_%H-%M-%S")
    return cur


def get_command_line_args_str():
    return "_".join(sys.argv).replace("/", "|")


def get_file_name(config: dict, suffix: str = ""):
    dataset_name = config.get("dataset", "unknown")
    time_str = config.get("run_local_time", "unknown")

    if time_str != "unknown":
        logfilename = "{}_{}{}".format(dataset_name, time_str, suffix)
    else:
        current_time = get_local_time()
        logfilename = "{}_{}{}".format(dataset_name, current_time, suffix)

    return logfilename


def log(message, accelerator, logger, level="info"):
    if accelerator.is_main_process:
        if level == "info":
            logger.info(message)
        elif level == "error":
            logger.error(message)
        elif level == "warning":
            logger.warning(message)
        elif level == "debug":
            logger.debug(message)
        else:
            raise ValueError(f"Invalid log level: {level}")


def get_total_steps(config, train_dataloader):
    """
    Calculate the total number of steps for training based on the given configuration and dataloader.

    Args:
        config (dict): The configuration dictionary containing the training parameters.
        train_dataloader (DataLoader): The dataloader for the training dataset.

    Returns:
        int: The total number of steps for training.

    """
    if config["steps"] is not None:
        return config["steps"]
    else:
        return len(train_dataloader) * config["epochs"]


def convert_config_dict(config: dict) -> dict:
    """
    Convert the values in a dictionary to their appropriate types.

    Args:
        config (dict): The dictionary containing the configuration values.

    Returns:
        dict: The dictionary with the converted values.

    """
    for key in config:
        v = config[key]
        if not isinstance(v, str):
            continue

        try:
            if v.lower() in ["true", "false"]:
                config[key] = v.lower() == "true"
                continue

            import json

            new_v = json.loads(v)
            if new_v is not None and not isinstance(
                new_v, (str, int, float, bool, list, dict, tuple)
            ):
                new_v = v
        except Exception:
            try:
                import ast

                new_v = ast.literal_eval(v)
                if new_v is not None and not isinstance(
                    new_v, (str, int, float, bool, list, dict, tuple)
                ):
                    new_v = v
            except Exception:
                new_v = v

        config[key] = new_v
    return config


def get_config(
    model_name: Union[str, torch.nn.Module],
    dataset_name: Union[str, AmazonReviews2014],
    config_file: Union[str, list[str], None],
    config_dict: Optional[dict],
) -> dict:
    """Merge defaults, dataset/model settings, extra files, then explicit overrides."""
    final_config = {}
    logger = getLogger()

    # Load default configs
    current_path = os.path.dirname(os.path.realpath(__file__))
    with open(os.path.join(current_path, "defaults.yaml"), encoding="utf-8") as handle:
        defaults = yaml.safe_load(handle)
    config_file_list = []

    if isinstance(dataset_name, str):
        final_config["dataset"] = dataset_name
    else:
        logger.info(
            "Custom dataset, "
            "whose config should be manually loaded and passed "
            'via "config_file" or "config_dict".'
        )
        final_config["dataset"] = dataset_name.__class__.__name__

    if isinstance(model_name, str):
        final_config["model"] = model_name
    else:
        logger.info(
            "Custom model, "
            "whose config should be manually loaded and passed "
            'via "config_file" or "config_dict".'
        )
        final_config["model"] = model_name.__class__.__name__

    final_config.update(defaults["default"])
    if isinstance(dataset_name, str):
        final_config.update(defaults["dataset"])
    if isinstance(model_name, str):
        final_config.update(defaults["model"])

    if config_file:
        if isinstance(config_file, str):
            config_file = [config_file]
        config_file_list.extend(config_file)

    for file in config_file_list:
        with open(file, encoding="utf-8") as handle:
            cur_config = yaml.safe_load(handle)
        if cur_config is not None:
            final_config.update(cur_config)

    if config_dict:
        final_config.update(config_dict)

    final_config["run_local_time"] = get_local_time()

    final_config = convert_config_dict(final_config)
    return final_config


def download_file(url: str, path: str) -> None:
    """
    Downloads a file from the given URL and saves it to the specified path.

    Args:
        url (str): The URL of the file to download.
        path (str): The path where the downloaded file will be saved.
    """
    logger = getLogger()
    response = requests.get(url)
    if response.status_code == 200:
        with open(path, "wb") as f:
            f.write(response.content)
        logger.info(f"Downloaded {os.path.basename(path)}")
    else:
        logger.error(f"Failed to download {os.path.basename(path)}")


def list_to_str(values: Union[list, str], remove_blank: bool = False) -> str:
    """Join metadata values and optionally remove spaces."""
    text = ", ".join(map(str, values)) if isinstance(values, list) else values
    return text.replace(" ", "") if remove_blank else text


def clean_text(raw_text: str) -> str:
    """
    Cleans the raw text by removing HTML tags, special characters, and extra spaces.

    Args:
        raw_text (str): The raw text to be cleaned.

    Returns:
        str: The cleaned text.
    """
    text = list_to_str(raw_text)
    text = html.unescape(text)
    text = text.strip()
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[\n\t]", " ", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"[^\x00-\x7F]", " ", text)
    return text


def config_for_log(config: dict) -> dict:
    config = config.copy()
    config.pop("device", None)
    config.pop("accelerator", None)

    sanitized = {}
    for k, v in config.items():
        if isinstance(v, (int, float, str, bool)):
            sanitized[k] = v
        else:
            try:
                sanitized[k] = str(v)
            except Exception:
                sanitized[k] = "<unserializable>"
    return sanitized
