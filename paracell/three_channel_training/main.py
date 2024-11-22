import os
import json
import typer
from omegaconf import OmegaConf
import glob
import logging
from cellpose import train, io
from paracell.three_channel_training.config import Config, load_config
from paracell.three_channel_training import evaluator
from paracell.three_channel_training.run import paracell, preproces, train_model
from paralog import add_default_paralog_handlers

app = typer.Typer(pretty_exceptions_enable=False)


### BEGIN CLI SCRIPTS ###
# TODO: Change to fit Cellpose nomenclature (train -> holdout)
@app.command("evaluate")
def evaluate(model_path: str, test_dir: str, channels: int = 0, diam_mean: int = 100, iou: float = 0.5):
    # Call _evaluate with all config params here
    image_stats, image_stats_summary = evaluator._evaluate(
        model_path=model_path,
        test_directory=test_dir,
        cellpose_channels=channels,
        model_diameter=diam_mean,
        iou_threshold=iou
    )

    image_stats: dict
    image_stats_summary: dict

    # Convert image_stats np arrays to python types so it can be saved to JSON
    for k in image_stats.keys():
        for i in range(len(image_stats[k])):
            image_stats[k][i] = image_stats[k][i].tolist()
    for k in image_stats_summary.keys():
        image_stats_summary[k] = float(image_stats_summary[k])

    print(image_stats)
    print(image_stats_summary)
    
    # Save image_stats and image_stats_summary to JSON
    with open(os.path.join(os.path.dirname(model_path), "image_stats.json"), "w") as f:
        json.dump(image_stats, f)
    
    with open(os.path.join(os.path.dirname(model_path), "image_stats_summary.json"), "w") as f:
        json.dump(image_stats_summary, f)


@app.command("clean")
def clean(config_path: str):
    """Clean up all processed files based on config

    Args:
        config_path (str): Path to config file
    """
    # Load OmegaConf from file
    config: Config = OmegaConf.load(config_path)
    logger = logging.getLogger(__name__)

    for curr_base_path in config.base_paths:
        # Remove all filtered files in main directory
        filtered_files = sorted(
            glob.glob(os.path.join(curr_base_path, "*_filtered_seg.npy"))
        )
        logger.info("Cleaning %s... removing all files with _filtered_seg.npy (%d).", curr_base_path, len(filtered_files))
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


@app.command("run")
def run_pipeline(config_path: str):
    config = load_config(config_path)

    run_options = [
        ("run_paracell", paracell.run_paracell_default_segmentor),
        ("run_pseudolabel", preproces.run_preprocess),
        ("run_train", train_model.run_train_model)
    ]
    
    for option_name, fn in run_options:
        if config[option_name]:
            fn(config)


if __name__ == "__main__":
    paralogger = logging.getLogger("paracell")
    add_default_paralog_handlers(paralogger)
    paralogger.setLevel(logging.DEBUG)

    app()
