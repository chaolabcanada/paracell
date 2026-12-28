import glob
import os

from paracell.paralog import get_paralogger
from paracell.pseudolabel.config import load_config


def clean_folder(config_path: str):
    """Clean up all processed files based on config

    Args:
        config_path (str): Path to config file
    """
    # Load OmegaConf from file
    config = load_config(config_path)
    logger = get_paralogger()

    for run in config.runs:
        curr_base_path = run.base_path

        # Remove all filtered files in main directory
        filtered_files = sorted(glob.glob(os.path.join(curr_base_path, "*_filtered_seg.npy")))
        logger.info(
            "Cleaning %s... removing all files with _filtered_seg.npy (%d).",
            curr_base_path,
            len(filtered_files),
        )
        subdirs = ["train", "test", "holdout"]

        for subdir in subdirs:
            # check if subdir exists
            curr_dir = os.path.join(curr_base_path, subdir)

            if not os.path.exists(curr_dir):
                logger.debug("Skipping %s - does not exist.", curr_dir)
                continue

            dir_files = sorted(glob.glob(os.path.join(curr_base_path, subdir, "*")))

            logger.info("Cleaning %s... removing all files (%d).", curr_dir, len(dir_files))

            # Remove all files in dir
            for f in dir_files:
                os.remove(f)

            # Remove dir
            os.rmdir(curr_dir)
