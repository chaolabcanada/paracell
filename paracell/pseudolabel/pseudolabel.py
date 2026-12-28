# Author: David Nguyen
# Date: July 4, 2024

import glob
import logging
import os
from typing import List

import pandas as pd
import torch
from joblib import Parallel, delayed
from tqdm import tqdm

import paracell.paracell_io as pclio
from paracell.improcess.maskremover import export_filtered_dat
from paracell.manager import FOVManager
from paracell.paradata import FOV, Cell, Plate, Well
from paracell.paralog import get_paralogger
from paracell.segmentation.segmentors import CellposeLoadSegmentor, DefaultCellposeSegmentor


def filter_fov_gfp_pos(
    fov: FOV,
    segmentor: DefaultCellposeSegmentor,
    fitc_average_threshold: float,
    save_gui_data: bool,
    save_cl_flows: bool,
) -> None:
    """Filter out cells with FITC mean intensity below a certain threshold.

    Export masks, segmentation files and flows to a new directory.

    Args:
        fov (FOV): FOV object to filter
        segmentor (DefaultCellposeSegmentor): Segmentor to use for segmentation
        fitc_average_threshold (float): Threshold for FITC mean intensity
        save_gui_data (bool): Whether to save properties that help with manual\
            pseudolabelling in the GUI.
        save_cl_flows (bool): Whether to save `cl_computed_flows`.
    """
    logger = get_paralogger()
    fov = pclio.FOVDeserializer.read_cells(fov, segmentor)

    # Warn the user of dim Cyan channels
    if logger.level <= logging.WARNING:
        fov.load_channels()
        cyan = fov.get_channel("Cyan")

        avg_intensity = cyan.sum() / cyan.size

        if avg_intensity < 3e4:
            logger.warning(
                "Unusually dim Cyan channel in FOV %s. Ensure it's not empty!", fov.prefix
            )

    neg_indices = []

    # For each FOV... load cells and stats into memory
    for cell in fov.cells:
        cell: Cell

        # Obtain indices of all cells with "INTENSITY__Average_FITC_Intensity" < FITC_AVERAGE_THRESHOLD
        if cell.get_statistic("PSEUDOLABEL__Cyan_Sub_Mean_Intensity") < fitc_average_threshold:
            neg_indices.append(cell.outline_idx)

        cell.deallocate()

    # Save the new dat to a _filtered_seg.npy file in the same directory as the original _seg.npy file
    export_filtered_dat(
        fov=fov,
        outline_mask_num=neg_indices,
        save_gui_data=save_gui_data,
        save_cl_flows=save_cl_flows,
    )
    torch.cuda.empty_cache()
    fov.deallocate()

    return


def pseudolabel_gfp_plus(
    target_plate_dir: str,
    output_path: str,
    fitc_average_threshold: float,
    n_jobs: int,
    save_gui_data: bool,
    save_cl_flows: bool,
):
    segmentor = CellposeLoadSegmentor()
    segmentor.set_seg_dir(output_path)

    logger = get_paralogger()

    # Load plate object from directory after segmentation has been complete
    plate: Plate = pclio.PlateDeserializer.from_salvage_dir(target_plate_dir, segmentor)
    logger.debug("Wells in plate %s", plate.wells)

    for well in tqdm(plate.wells, desc="Wells", total=len(plate.wells)):
        well: Well
        logger.debug("FOVs in well %s, with len %d", well.name, len(well.fovs))

        # use joblib to parallelize function execution
        Parallel(n_jobs=n_jobs)(
            delayed(filter_fov_gfp_pos)(
                fov, segmentor, fitc_average_threshold, save_gui_data, save_cl_flows
            )
            for fov in well.fovs
        )


def calculate_threshold(
    target_plate_dir: str,
    raw_img_dir: str,
    target_wells: List[str],
    target_var: str = "FITC_Mean_Intensity",
    cutoff: float = 0.99,
) -> float:
    """
    Calculate the threshold for GFP+ cells based on the 99th percentile of the mean FITC intensity in the given well.

    Args:
        target_plate_dir (str): Path to the directory containing the plate data
        raw_img_dir (str): Path to the raw images/FOVs.
        target_wells (List[str]): Well identifier for the target well
        target_var (str): Target variable to calculate the threshold for (default: "FITC_Mean_Intensity")
        cutoff (float): Cutoff percentile for threshold calculation (default: 0.99)

    Returns:
        float: Threshold value for GFP+ cells

    Additional Notes:
        - FOVs where Cyan is dimmer than FITC in total are ignored.\
        This likely indicates an abnormality.
    """
    logger = get_paralogger()
    dfs = []

    for well in target_wells:
        csv_files = glob.glob(os.path.join(target_plate_dir, f"*{well}*.csv"))

        logger.debug(
            "Found %d CSV files in %s matching the target well %s.",
            len(csv_files),
            target_plate_dir,
            well,
        )

        for file in csv_files:
            fov_prefix = FOVManager.get_prefix(file, "_cells")
            fov = FOV(fov_prefix)
            fov.set_parent_path(raw_img_dir)
            fov.load_channels()

            cyan_sum = fov.get_channel("Cyan").sum()
            fitc_sum = fov.get_channel("FITC").sum()

            if fitc_sum > cyan_sum:
                logger.info("Ignoring dim Cyan channel in FOV %s", fov_prefix)
                continue

            try:
                dfs.append(pd.read_csv(file))
            except pd.errors.EmptyDataError:
                logger.warning("Empty cell csv file: %s.", file)

    df = pd.concat(dfs)

    # check if target_var is in the dataframe
    if target_var not in df.columns:
        raise ValueError(
            f"Target variable {target_var} not found in dataframe of well {well}. Columns: {df.columns}"
        )

    thresh = df[target_var].quantile(cutoff)

    return thresh
