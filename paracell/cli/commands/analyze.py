from typing import Optional

import typer

cmd_name = "analyze"


def export_cmd(
    config_path: Optional[str] = typer.Argument(default=None),
    shard_idx: Optional[int] = typer.Option(
        None,
        "--shard-idx",
        help="Process only FOVs with (fov_index % num_shards) == shard_idx. Overrides the config file.",
    ),
    num_shards: Optional[int] = typer.Option(
        None,
        "--num-shards",
        help="Total number of shards the FOVs are split into. Overrides the config file.",
    ),
):
    """Run analysis using a config file.

    Args:
        config_path (str, optional): Path for paracell2 configuration file. Defaults to "./config.yaml".
        shard_idx (int, optional): Shard to process (0-based). Defaults to the config value (0).
        num_shards (int, optional): Number of shards. Defaults to the config value (1 = unsharded).
    """
    import logging
    import os
    import sys

    from paracell.config import load_analysis_config
    from paracell.paralog import get_paralogger
    from paracell.pipeline import run_analysis

    logger = get_paralogger()

    if config_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "config.yaml")

    # Check if config file exists
    if not os.path.isfile(config_path):
        logger.critical(
            "Attempted to run analysis with config file that does not exist. %s", config_path
        )
        sys.exit(1)

    # Print config contents
    logger.info("Using config file: %s", config_path)
    if logger.isEnabledFor(logging.DEBUG):
        with open(config_path, "r") as f:
            logger.debug(f.read())

    # Load config file
    config = load_analysis_config(config_path)

    # Optional CLI sharding overrides (backward compatible: unset keeps the config values).
    if shard_idx is not None:
        config.shard_idx = shard_idx
    if num_shards is not None:
        config.num_shards = num_shards
    if shard_idx is not None or num_shards is not None:
        from paracell.utils.sharding import validate_shard

        try:
            validate_shard(int(config.shard_idx), int(config.num_shards))
        except ValueError as e:
            logger.critical("Invalid sharding options: %s", e)
            sys.exit(1)

    run_analysis(config)
