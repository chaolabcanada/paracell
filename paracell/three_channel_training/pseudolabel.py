# Author: David Nguyen
# Date: July 4, 2024

import os
import copy
from typing import Union, Optional, List
from joblib import delayed, Parallel
import torch

import glob
from tqdm import tqdm
import numpy as np
import pandas as pd

from cellpose import io, dynamics
from paracell.paradata import Cell, Well, Plate, FOV
import paracell.paracell_io as pclio
from paracell.segmentation import DefaultCellposeSegmentor
from paracell.improcess.maskremover import MaskRemover

import fprocess

def filter_fov_gfp_pos(
    fov: FOV, segmentor: DefaultCellposeSegmentor, fitc_average_threshold: float
) -> None:
    """Filter out cells with FITC mean intensity below a certain threshold.

    Export masks, segmentation files and flows to a new directory.

    Args:
        fov (FOV): FOV object to filter
        segmentor (DefaultCellposeSegmentor): Segmentor to use for segmentation
        fitc_average_threshold (float): Threshold for FITC mean intensity
    """
    fov = pclio.FOVDeserializer.read_cells(fov, segmentor)

    neg_indices = []

    # For each FOV... load cells and stats into memory
    for cell in fov.cells:
        cell: Cell

        # Obtain indices of all cells with "FITC_Mean_Intensity" < FITC_AVERAGE_THRESHOLD
        if cell.get_statistic("FITC_Mean_Intensity") < fitc_average_threshold:
            neg_indices.append(cell.outline_idx)

        cell.deallocate()
        # print(f"Cell skipped because mean intensity = {cell.get_statistic('FITC_Mean_Intensity')}")

    # print(f"Negative indices: {neg_indices}")

    # Use mask removal function to remove masks/outlines with these indices
    mask_remover = MaskRemover(segmentor)

    # Save the new dat to a _filtered_seg.npy file in the same directory as the original _seg.npy file
    mask_remover.export_filtered_dat(fov=fov, outline_mask_num=neg_indices)

    fov.deallocate()

    return


def pseudolabel_gfp_plus(
    seg_chan1: str,
    seg_chan2: str,
    target_plate_dir: str,
    output_path: str,
    fitc_average_threshold: float,
    n_jobs: int,
):
    segmentor = DefaultCellposeSegmentor(
        seg_chan1=seg_chan1, seg_chan2=seg_chan2, output_path=output_path
    )

    # Load plate object from directory after segmentation has been complete
    plate: Plate = pclio.PlateDeserializer.from_salvage_dir(target_plate_dir, segmentor)
    print(f"Wells in plate: {plate.wells}")

    for well in tqdm(plate.wells, desc="Wells", total=len(plate.wells)):
        well: Well
        print(f"FOVs in Well {well.name} - {len(well.fovs)}")

        # use joblib to parallelize function execution
        Parallel(n_jobs=n_jobs)(
            delayed(filter_fov_gfp_pos)(fov, segmentor, fitc_average_threshold)
            for fov in well.fovs
        )


def calculate_threshold(
    target_plate_dir: str,
    target_well: str,
    target_var: str = "FITC_Mean_Intensity",
    cutoff: float = 0.99,
) -> float:
    """
    Calculate the threshold for GFP+ cells based on the 99th percentile of the FITC_Mean_Intensity in the given well.

    Args:
        target_plate_dir (str): Path to the directory containing the plate data
        target_well (str): Well identifier for the target well
        target_var (str): Target variable to calculate the threshold for (default: "FITC_Mean_Intensity")
        cutoff (float): Cutoff percentile for threshold calculation (default: 0.99)

    Returns:
        float: Threshold value for GFP+ cells
    """
    csv_files = glob.glob(os.path.join(target_plate_dir, f"*{target_well}*.csv"))

    print(f"Found {len(csv_files)} CSV files in {target_plate_dir} matching the target well {target_well}.")

    df = pd.concat([pd.read_csv(file) for file in csv_files])

    # check if target_var is in the dataframe
    if target_var not in df.columns:
        raise ValueError(
            f"Target variable {target_var} not found in dataframe columns: {df.columns}"
        )

    thresh = df[target_var].quantile(cutoff)

    return thresh
