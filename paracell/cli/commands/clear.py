cmd_name = "clear"


def export_cmd(config_path: str, illumcor: bool = False, seg: bool = False, outputs: bool = False):
    """Clear intermediate files generated during analysis.

    Args:
        config_path (str): Path for paracell2 configuration file.
        illumcor (bool): Whether to delete illumination correction files.
        seg (bool): Whether to delete segmentation files.
        outputs (bool): Whether to delete output files.
    """
    import glob
    import os
    import time

    from paracell.config import load_analysis_config
    from paracell.paralog import get_paralogger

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
    seg_files = glob.glob(os.path.join(output_dir, "*.npy")) + glob.glob(
        os.path.join(output_dir, "*.npz")
    )
    output_files = glob.glob(os.path.join(output_dir, "*.csv")) + glob.glob(
        os.path.join(output_dir, "*.json")
    )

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
