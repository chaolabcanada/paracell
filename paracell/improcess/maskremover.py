# Author: David Nguyen
# Date: July 4, 2024

from typing import Optional, Tuple
import numpy as np
import torch
from cellpose import dynamics
from paracell.paradata import FOV
from paracell.paralog import get_paralogger
from paracell.utils.io import load_seg

def calculate_num_cells(mask_or_outline: np.ndarray) -> int:
    """Calculate the number of cells in a mask.

    Args:
        mask (np.ndarray): Mask array

    Returns:
        int: Number of cells
    """
    return len(np.unique(mask_or_outline)) - 1


def reorder_image_idx(image: np.ndarray) -> np.ndarray:
    """Reorders pixel values(usually represent masks/outline idx)
    in place to be consecutive. This ensures there are no gaps in
    the cell numbering system.

    Args:
        image (np.ndarray): Image to reorder.

    Returns:
        np.ndarray: Reordered image.

    Raises:
        ValueError: If there is no background/intensity=0 pixels.
    """
    unique_vals = np.unique(image)

    if unique_vals[0] != 0:
        raise ValueError("No background/intensity=0? Recheck inputs.")

    # Replace mask/outline idx with consecutive numbering.
    for i, val in enumerate(unique_vals[1:], start=1):
        image[image == val] = i

    return image


def is_consecutive(arr):
    unique_vals = np.unique(arr)

    print(f"Current unique values: {unique_vals}")

    return sorted(unique_vals.tolist()) == list(range(0, len(unique_vals)))


def compare_vs_original(dat, filtered_outlines, filtered_masks, neg_indices):
    print(
        f"Number of cells in original outlines: {calculate_num_cells(dat['outlines'])}"
    )
    print(
        f"Number of cells in original masks: {calculate_num_cells(dat['masks'])}"
    )

    print(
        f"Number of cells in filtered outlines: {calculate_num_cells(filtered_outlines)}"
    )
    print(
        f"Number of cells in filtered masks: {calculate_num_cells(filtered_masks)}"
    )

    # Check if filtered outlines and masks are consecutive
    print(f"Outline IDs are consecutive: {is_consecutive(filtered_outlines)}")

    print(
        f"Expected difference in number of cells: {len(neg_indices)}, actual difference: {calculate_num_cells(dat['outlines']) - calculate_num_cells(filtered_outlines)}"
    )


def get_filtered_masks_and_outlines(
    masks: np.ndarray, outlines: np.ndarray,
    outline_mask_num: list
) -> Tuple[np.ndarray, np.ndarray]:
    """Removes(zeros out) selected outlines and masks.
    Masks are reordered to be consecutive.

    Note: Outlines are assumed to be valid for the given masks.\
        Ie, all outlines are contained within the same idx mask.

    Args:
        masks (np.ndarray): Cellpose masks
        outlines (np.ndarray): Cellpose outlines
        outline_mask_num (list): Intensities to be zeroed out (corresponding to outline/mask number).

    Returns:
        tuple: Modified outline_arr, mask_arr; with selected outlines and masks zeroed out.
    """
    # Zero out and reorder the masks.
    filtered_masks = np.copy(masks)
    filtered_masks[np.isin(filtered_masks, outline_mask_num)] = 0
    filtered_masks = reorder_image_idx(filtered_masks)

    # Since we assume masks are valid and background is 0,
    # we can use masks to mask the outlines.
    filtered_outlines = (outlines > 0) * filtered_masks
    return filtered_outlines, filtered_masks


def compute_flows_inplace(
    dat: np.ndarray, device: Optional[str] = None
) -> dict:
    """Compute flows for a single set of masks and save them in place.

    Args:
        dat (dict): Dictionary containing masks.
        device (Optional[str], optional): Device to use for flow computation. Defaults to None.

    Returns:
        dict: Updated dictionary with computed flows.
    """
    if not device:
        device = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
    else:
        device = torch.device(device)

    # get labels
    masks = dat["masks"]

    # compute flows from labels
    curr_im_flows = dynamics.labels_to_flows([masks], device=device)[0]

    # save computed flows under new key
    dat["cl_computed_flows"] = curr_im_flows

    return dat


def export_filtered_dat(
    fov: FOV, outline_mask_num: list, filtered_seg_dest: str = "",
    save_gui_data: bool = False, save_cl_flows: bool = False
):
    """Get and export filtered data to file

    Args:
        dat (dict): Data dictionary from original segmentation
        outline_arr (np.ndarray): Outline array with selected outlines zeroed out
        mask_arr (np.ndarray): Mask array with selected masks zeroed out

    Returns:
        numpy object that can be saved using np.save -> FOV_seg_filtered.npy.
    """
    # Load data from segmentation path
    dat = load_seg(fov.seg_path)

    # This is to help with pseudolabelling.
    if save_gui_data:
        # Saving the masks so that our modified gui doesn't
        # need to rerun cyto3 each time.
        dat["cached_masks"] = np.copy(dat["masks"])

        # Save the threshold values to help with pseudolabelling.
        cell_threshold_values = {
            "cyan_sub": [],
            "fitc_average": [],
            # this is multiplied so 1% is 100 and 100% is 10000
            "red_percentage": []
        }
        for cell in fov.cells:
            # we're going to assume there are no gaps in the cell numbering system, and it's cells of the cached_masks.
            cell_threshold_values["cyan_sub"].append(cell.get_statistic("PSEUDOLABEL__Cyan_Sub_Mean_Intensity"))
            cell_threshold_values["fitc_average"].append(cell.get_statistic("PSEUDOLABEL__FITC_Mean_Intensity"))
            cell_threshold_values["red_percentage"].append(cell.get_statistic("PSEUDOLABEL__Red_Percentage"))
        
        # convert all the arrays to numpy arrays.
        cell_threshold_values = {k: np.array(v) for k, v in cell_threshold_values.items()}
        dat["cell_threshold_values"] = cell_threshold_values

    # Filter out selected masks and outlines
    outline_arr, mask_arr = get_filtered_masks_and_outlines(
        dat["masks"], dat["outlines"], outline_mask_num=outline_mask_num
    )

    dat["outlines"] = outline_arr
    dat["masks"] = mask_arr

    # compute flows inplace using new labels
    if save_cl_flows:
        dat = compute_flows_inplace(dat)

    # Export to file
    if filtered_seg_dest == "":
        filtered_seg_dest = fov.seg_path.replace("_seg.np", "_filtered_seg.np")

    if fov.seg_path.endswith("npy"):
        np.save(filtered_seg_dest, dat, allow_pickle=True)
    else:
        np.savez_compressed(filtered_seg_dest, dat, allow_pickle=True)

    get_paralogger().debug(
        f"Exported {fov.prefix}'s filtered masks and outlines to {filtered_seg_dest}!"
    )

    return dat
