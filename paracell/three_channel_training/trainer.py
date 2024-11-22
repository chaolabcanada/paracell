from typing import Tuple, List, Union
import os

import glob
from joblib import delayed, Parallel
import logging
import re
import sys
from datetime import datetime
import typer

# ds
import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter

# cellpose
from cellpose import io, models, train
from cellpose.resnet_torch import CPnet

# import our custom modules
import pseudolabel
import fprocess
from tqdm import tqdm
from paracell.paradata import Cell, Well, Plate, FOV
import paracell.paracell_io as pclio
from paracell.segmentation import DefaultCellposeSegmentor


class TrainsegLogHandler(logging.Handler):
    def __init__(self, train_messages: List[str], writer: SummaryWriter):
        super().__init__()
        self.train_messages = train_messages
        self.writer = writer

    def parse_train_message(self, line: str) -> dict:
        """Parse Cellpose training output message

        Args:
            line (str): Input line from Cellpose training output.

        Returns:
            dict: Dictionary containing parsed metrics.
        """
        line = line.strip()
        metrics = line.split(",")
        epoch = re.findall("\d+", metrics[0])
        train_loss = re.findall("\d+\.\d+", metrics[1])
        test_loss = re.findall("\d+\.\d+", metrics[2])
        lr = re.findall("\d+\.\d+", metrics[3])

        output = {
            "epoch": int(epoch[0]),
            "train_loss": float(train_loss[0]),
            "test_loss": float(test_loss[0]),
            "lr": float(lr[0]),
        }

        return output

    def emit(self, record):
        # TODO: just discard changes on this file.
        if "test_loss" not in record.getMessage():
            return

        print(f"TrainsegLogHandler GOT: {record.getMessage()}")
        self.train_messages.append(record.getMessage())

        # Tensorboard integration
        # https://pytorch.org/docs/stable/tensorboard.html
        parsed = self.parse_train_message(record.getMessage())
        self.writer.add_scalar("Loss/train", parsed["train_loss"], parsed["epoch"])
        self.writer.add_scalar("Loss/test", parsed["test_loss"], parsed["epoch"])
        self.writer.add_scalar("LR", parsed["lr"], parsed["epoch"])


class TrainsegLogFilter(logging.Filter):
    def filter(self, record):
        message = record.getMessage()
        print(f"TrainsegLogFilter GOT: {message} ({type(message)})")
        # TODO: UNDO THIS
        # if "train_loss" in message:
        #     return True
        # return False
        return True
