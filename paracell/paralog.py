import logging
from typing import Optional


def get_paralogger(default_handlers: Optional[bool] = False) -> logging.Logger:
    """Gets the logger for paracell related logs.

    Args:
        default_handlers (bool, optional): If default paralog handlers should be added if missing.
    """

    logger = logging.getLogger("paracell")

    # Add the handlers if there aren't any.
    if default_handlers and not logger.handlers:
        add_default_paralog_handlers(logger)

    return logger


def add_default_paralog_handlers(logger: logging.Logger, save_path: Optional[str] = None):
    """Adds the default paracell log handlers.

    Args:
        logger (logging.Logger): Logger to attach the paracell handlers to.
        save_path (str, optional): File to save the logs to. If None,
            it does not add the file handler. Defaults to None.
    """

    formatter = logging.Formatter(
        fmt="{asctime} [Paracell - {levelname}]: {message}",
        style="{",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(0)
    logger.addHandler(stream_handler)

    if save_path:
       file_handler = logging.FileHandler(save_path)
       file_handler.setFormatter(formatter)
       file_handler.setLevel(0)
       logger.addHandler(file_handler)

    logger.setLevel(logging.INFO)
