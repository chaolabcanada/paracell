cmd_name = "train"


def export_cmd(config_path: str):
    """Train a model using a config file.

    Args:
        config_path (str): Path for training config file.
    """
    import logging

    from paracell.segmentation.config import get_training_config
    from paracell.segmentation.train import TRAIN_LOGGER_NAME, train_pipeline

    # Set up logging.
    train_logger = logging.getLogger(TRAIN_LOGGER_NAME)
    train_logger.setLevel(logging.INFO)
    train_logger.addHandler(logging.StreamHandler())

    # Load config and train.
    config = get_training_config(config_path)
    train_pipeline(config)
