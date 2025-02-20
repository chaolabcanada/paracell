from typing import List
import logging
import re
from torch.utils.tensorboard import SummaryWriter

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
        self.writer.add_scalars("Loss", {"train": parsed["train_loss"], "test": parsed["test_loss"]}, parsed["epoch"])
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
