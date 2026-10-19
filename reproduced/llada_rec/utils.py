import hashlib
import html
import re
import sys
from typing import Union

from accelerate.utils import set_seed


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


def get_command_line_args_str():
    return "_".join(sys.argv).replace("/", "|")


def get_file_name(config: dict, suffix: str = ""):
    config_str = "".join([str(value) for key, value in config.items() if key != "accelerator"])
    md5 = hashlib.md5(config_str.encode(encoding="utf-8")).hexdigest()[:6]
    command_line_args = get_command_line_args_str()
    logfilename = "{}-{}-{}-{}{}".format(
        config["run_id"], command_line_args, config["run_local_time"], md5, suffix
    )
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
    for k, v in config.items():
        if isinstance(v, list):
            config[k] = str(v)
    return config
