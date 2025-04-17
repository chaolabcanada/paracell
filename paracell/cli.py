"""
Entry point for paracell CLI.
"""

import os
import sys
import time
import glob
from typing import Optional
import logging
import typer
from paracell.paralog import get_paralogger, add_default_paralog_handlers
from paracell.pipeline import run_analysis
from paracell.config import load_analysis_config
from paracell.segmentation.config import get_training_config
from paracell.segmentation.train import train_pipeline, TRAIN_LOGGER_NAME
from paracell.pseudolabel.config import load_config
from paracell.pseudolabel.pipeline import run_pseudolabel_pipeline

app = typer.Typer(
    pretty_exceptions_enable=False,
    help="Welcome to Paracell, a tool for segmenting, feature extraction, "
    "and analysis of microscopy images."
)


@app.command("train")
def run_train(config_path: str):
    """Train a model using a config file.

    Args:
        config_path (str): Path for training config file.
    """
    # Set up logging.
    train_logger = logging.getLogger(TRAIN_LOGGER_NAME)
    train_logger.setLevel(logging.INFO)
    train_logger.addHandler(logging.StreamHandler())

    # Load config and train.
    config = get_training_config(config_path)
    train_pipeline(config)


@app.command("analyze")
def analyze_from_config(config_path: Optional[str] = typer.Argument(default=None)):
    """Run analysis using a config file.

    Args:
        config_path (str, optional): Path for paracell2 configuration file. Defaults to "./config.yaml".
    """
    logger = get_paralogger()

    if config_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "config.yaml")

    # Check if config file exists
    if not os.path.isfile(config_path):
        logger.critical("Attempted to run analysis with config file that does not exist. %s", config_path)
        sys.exit(1)

    # Print config contents
    logger.info("Using config file: %s", config_path)
    if logger.isEnabledFor(logging.DEBUG):
        with open(config_path, "r") as f:
            logger.debug(f.read())

    # Load config file
    config = load_analysis_config(config_path)
    run_analysis(config)


@app.command("pseudolabel")
def pseudolabel(config_path: str):
    """Runs the pseudolabel pipeline. This does segmentation with
    cyto3, for extracting pseudolabel related features. Then cells
    are filtered based on pseudolabelling criteria for if they are
    GFP and the result is put, along with stacked coloured images,
    into the train, test, and holdout folders.
    """

    config = load_config(config_path)
    run_pseudolabel_pipeline(config)


@app.command("clear-analysis-intermediates")
def clear(config_path: str, illumcor: bool = False, seg: bool = False, outputs: bool = False):
    """Clear intermediate files generated during analysis.

    Args:
        config_path (str): Path for paracell2 configuration file.
        illumcor (bool): Whether to delete illumination correction files.
        seg (bool): Whether to delete segmentation files.
        outputs (bool): Whether to delete output files.
    """
    # Load config file
    config = load_analysis_config(config_path)

    illumcor_path = config.illumination_correction_config.illumcor_path
    illumcor_model_path = config.illumination_correction_config.illumcor_model_path
    output_dir = config.output_dir

    if illumcor_path is None or illumcor_path == "default":
        illumcor_path = os.path.join(output_dir, "illumcor")

    if illumcor_model_path is None or illumcor_model_path == "default":
        illumcor_model_path = os.path.join(illumcor_path, "illumcor_funcs.npy")

    illumcor_files = glob.glob(os.path.join(illumcor_path, "*"))
    seg_files = glob.glob(os.path.join(output_dir, "*.npy")) + glob.glob(os.path.join(output_dir, "*.npz"))
    output_files = glob.glob(os.path.join(output_dir, "*.csv")) + glob.glob(os.path.join(output_dir, "*.json"))

    logger = get_paralogger()
    # Print statistics
    logger.info(f"Number of illumination correction files to be deleted: {len(illumcor_files)}")
    logger.info(f"All files: {len(output_files)}")
    logger.info(f"Files to be deleted: {seg_files + output_files}")
    logger.info("Sleeping for 10 seconds before deletion...")

    time.sleep(10)

    if illumcor:
        for fpath in illumcor_files:
            os.remove(fpath)

    if seg:
        for fpath in seg_files:
            os.remove(fpath)

    if outputs:
        for fpath in output_files:
            os.remove(fpath)


@app.callback(invoke_without_command=True)
def on_no_command(ctx: typer.Context):
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


def set_up_cli():
    """Run the CLI program."""
    logger = get_paralogger()
    logger.setLevel(logging.DEBUG)
    add_default_paralog_handlers(logger)
    app()


if __name__ == "__main__":
    set_up_cli()
