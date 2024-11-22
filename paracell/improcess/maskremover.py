# Author: David Nguyen
# Date: July 4, 2024

import copy
import numpy as np
from paracell.paradata import Cell, FOV
import paracell.paracell_io as pclio
from paracell.segmentation import DefaultCellposeSegmentor

FITC_AVERAGE_THRESHOLD = 3518.125777339155  # calculate using /home/chao_lab/SynologyDrive/chaolab_HCS/paracell-sandbox/segmentation/threshold_calculation.ipynb

class MaskRemover:
    def __init__(self, segmentor: DefaultCellposeSegmentor):
        self.segmentor = segmentor

    @classmethod
    def calculate_num_cells(cls, mask_or_outline: np.ndarray) -> int:
        """Calculate the number of cells in a mask.

        Args:
            mask (np.ndarray): Mask array

        Returns:
            int: Number of cells
        """
        # print(np.unique(mask_or_outline))
        return len(np.unique(mask_or_outline)) - 1

    @classmethod
    def reorder_masks(cls, outline_arr: np.ndarray, mask_arr: np.ndarray) -> tuple:
        """Modifies mask_arr and outlines_arr to ensure that there
        are no gaps in the cell numbering system.

        Args:
            mask_arr (np.ndarray): Original mask array
            outline_arr (np.ndarray): Original outlines array

        Returns:
            tuple: Outlines array and mask array with reordered cell IDs as intensities.
        """
        # Get sorted unique values in mask_arr and outlines_arr
        unique_vals_mask = np.unique(mask_arr)
        unique_vals_outlines = np.unique(outline_arr)

        # Throw error if unique values are not the same
        if not np.all(unique_vals_mask == unique_vals_outlines):
            raise ValueError("Unique values in mask and outlines do not match.")

        # Throw error if there is no background
        if unique_vals_mask[0] != 0:
            raise ValueError("No background/intensity=0? Recheck inputs.")

        # Reorder cell IDs to be consecutive
        for i, val in enumerate(unique_vals_mask):
            # Skip 0 as it is background
            # Should be i=0 and val=0
            if val == 0:
                continue

            # Replace cell ID with consecutive numbering (starting with 1)
            mask_arr[mask_arr == val] = i
            outline_arr[outline_arr == val] = i

        return outline_arr, mask_arr

    def is_consecutive(arr):
        unique_vals = np.unique(arr)

        print(f"Current unique values: {unique_vals}")

        return sorted(unique_vals.tolist()) == list(range(0, len(unique_vals)))

    @classmethod
    def compare_vs_original(cls, dat, filtered_outlines, filtered_masks, neg_indices):
        print(
            f"Number of cells in original outlines: {cls.calculate_num_cells(dat['outlines'])}"
        )
        print(
            f"Number of cells in original masks: {cls.calculate_num_cells(dat['masks'])}"
        )

        print(
            f"Number of cells in filtered outlines: {cls.calculate_num_cells(filtered_outlines)}"
        )
        print(
            f"Number of cells in filtered masks: {cls.calculate_num_cells(filtered_masks)}"
        )

        # Check if filtered outlines and masks are consecutive
        print(f"Outline IDs are consecutive: {cls.is_consecutive(filtered_outlines)}")

        print(
            f"Expected difference in number of cells: {len(neg_indices)}, actual difference: {cls.calculate_num_cells(dat['outlines']) - cls.calculate_num_cells(filtered_outlines)}"
        )

    @classmethod
    def get_filtered_masks_and_outlines(
        cls, dat: dict, outline_mask_num: list, highlight=False
    ):
        """Get identical objects to Cellpose data dictionary, but with selected outlines
            and masks removed. Selected outlines will be zeroed out.

        Args:
            dat (dict): Data dictionary containing outlines, masks, and other Cellpose data
            outline_mask_num (list): Intensities to be zeroed out (corresponding to outline/mask number).

        Returns:
            tuple: Modified outline_arr, mask_arr; with selected outlines and masks zeroed out.
        """
        outline_mask_num = [i for i in outline_mask_num]

        if highlight:
            zero_val = 1337
        else:
            zero_val = 0

        outline_arr = np.copy(dat["outlines"])
        mask_arr = np.copy(dat["masks"])

        # Get coordinates of outlines and masks to filter
        # outline_mask_num are the intensities that will be zeroed out
        outline_filter_coords = np.where(np.isin(dat["outlines"], outline_mask_num))
        mask_filter_coords = np.where(np.isin(dat["masks"], outline_mask_num))

        # Zero out selected coords in outline and mask
        outline_arr[outline_filter_coords] = zero_val
        mask_arr[mask_filter_coords] = zero_val

        """
        # Print expected outputs for debugging
        print(f"Expected {len(outline_mask_num)} outlines and masks to be zeroed out.")

        cls.compare_vs_original(
            dat, outline_arr, mask_arr, neg_indices=outline_mask_num
        )
        """
        outline_arr, mask_arr = cls.reorder_masks(outline_arr, mask_arr)

        return outline_arr, mask_arr
    
    @classmethod
    def mo_from_fov(
        cls, fov: FOV, outlines_to_keep: list, highlight=False
    ):
        """Get identical objects to Cellpose data dictionary, but with selected outlines
            and masks removed. Selected outlines will be zeroed out.

        Args:
            dat (dict): Data dictionary containing outlines, masks, and other Cellpose data
            outlines_to_keep (list): Intensities to be zeroed out (corresponding to outline/mask number).

        Returns:
            tuple: Modified outline_arr, mask_arr; with selected outlines and masks zeroed out.
        """
        outline_mask_num = [i for i in outlines_to_keep]

        if highlight:
            zero_val = 1337
        else:
            zero_val = 0

        outline_arr = np.copy(fov.outlines)
        mask_arr = np.copy(fov.masks)

        # Get coordinates of outlines and masks to filter
        # outline_mask_num are the intensities that will be zeroed out
        outline_filter_coords = np.where(~np.isin(fov.outlines, outline_mask_num))
        mask_filter_coords = np.where(~np.isin(fov.masks, outline_mask_num))

        # Zero out selected coords in outline and mask
        outline_arr[outline_filter_coords] = zero_val
        mask_arr[mask_filter_coords] = zero_val

        outline_arr, mask_arr = cls.reorder_masks(outline_arr, mask_arr)

        return outline_arr, mask_arr

    def export_filtered_dat(
        self, fov: FOV, outline_mask_num: list, filtered_seg_dest: str = ""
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
        dat = np.load(fov.seg_path, allow_pickle=True).item()

        dat_modified = copy.deepcopy(dat)

        # Filter out selected masks and outlines
        outline_arr, mask_arr = self.get_filtered_masks_and_outlines(
            dat, outline_mask_num=outline_mask_num
        )

        dat_modified["outlines"] = outline_arr
        dat_modified["masks"] = mask_arr

        # Export to file
        if filtered_seg_dest == "":
            filtered_seg_dest = fov.seg_path.replace("_seg.npy", "_filtered_seg.npy")

        np.save(filtered_seg_dest, dat_modified)

        print(
            f"Exported {fov.prefix}'s filtered masks and outlines to {filtered_seg_dest}!"
        )

        return dat_modified

