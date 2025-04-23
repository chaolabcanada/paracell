from typing import Optional
import typer

cmd_name = "analyze"


def export_cmd(config_path: Optional[str] = typer.Argument(default=None)):
    """Run analysis using a config file.

    Args:
        config_path (str, optional): Path for paracell2 configuration file. Defaults to "./config.yaml".
    """
    import sys
    import os
    import logging
    from paracell.paralog import get_paralogger
    from paracell.config import load_analysis_config
    from paracell.pipeline import run_analysis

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
