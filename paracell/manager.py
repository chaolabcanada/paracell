"""
Manage plate configurations prior to data extraction.

Author: @floppase
"""

import os
import glob
import uuid
import sqlite3
import warnings
from abc import ABC, abstractmethod

from paradata import Cell, FOV, Well, Plate
import segmentation

class FOVManager:
    @classmethod
    def get_prefix(cls, fpath: str, divider: str = "--3D Decon_") -> str:
        """Get prefix from file path.

        Args:
            fpath (str): File path._
            divider (str, optional): String that divides channel name and FOV prefix. Defaults to "--3D Decon_".

            Example (--3D Decon_): A1--W00001--P00004--Z00002--T00000--3D Decon_Cyan.tif

        Returns:
            str: Prefix common to all images in the FOV (e.g., A1--W00001--P00004--Z00002--T00000)
        """
        fov_path = os.path.basename(fpath)
        prefix = fov_path.split(divider)[0]

        return prefix

    pass

    @classmethod
    def from_path(cls, fpath: str, divider: str) -> FOV:
        """Create FOV object from path of a channel image.

        Args:
            fpath (str): Path to channel image that it belongs to.
            divider (str): Divider between prefix and channel name.

        Returns:
            FOV: FOV object created from image.
        """
        prefix = cls.get_prefix(fpath, divider)

        fov = FOV(prefix)

        fov.set_parent_path(os.path.dirname(fpath))

        return fov

    @classmethod
    def construct_cells(cls, fov: FOV, segmentor: segmentation.Segmentor, parallel: bool = False):
        """Construct cells for a given FOV (perform segmentation and create cell objects.)

        Args:
            fov (FOV): FOV object to segment.
            segmentor (segmentation.Segmentor): Segmentation model to pass in.
            parallel (bool, optional): Use multithreading to segment cells in parallel? Defaults to False.

        Returns:
            None
        """
        if parallel:
            raise(NotImplementedError("Parallel segmentation not implemented yet."))

        # Get segmented cell masks
        outlines = segmentor.get_seg_masks(fov)
        
        # Create cell objects from outlines
        for i, outline in enumerate(outlines):
            # check if outline is valid
            if len(outline) == 0 or outline is None:
                warnings.warn(f"Warning - outline {i} from FOV {fov.prefix} is empty. Skipping... {outline}")
                continue

            # create cell based on outline
            cell = Cell(outline)
            cell.update_mask(i, outline, fov.get_channel().shape)
            cell.set_parent_fov(fov)
            fov.add_cell(cell)
            fov.add_outline_pair(cell, outline)

        return None
    


class WellManager:
    @classmethod
    def create_fovs(cls, well: Well, parent_path: str, pattern: str) -> bool:
        """Create FOVs for a well from disk.

        Args:
            well (Well): Well whose FOVs will be created.
            parent_path (str): Parent directory containing the FOVs.
            pattern (str): Pattern to match files in the directory (prefix is part of string before pattern.)

        Returns:
            bool: True if FOVs were created, False otherwise.
        """
        search_term = os.path.join(parent_path, f"{well.loc}{pattern}")
        fpaths = sorted(glob.glob(search_term))

        print(f"SEARCH TERM: {search_term}")

        prefixes = []

        for f in fpaths:
            # preprocessing to get prefix names
            prefix = FOVManager.get_prefix(f, "--3D Decon_")

            if prefix not in prefixes:
                print(f"Found prefix: {prefix}")
                prefixes.append(prefix)

                fov = FOV(prefix)
                fov.set_parent(well)
                well.add_fov(fov)

        if len(well.fovs) > 0:
            return True
        else:
            raise (ValueError("No FOVs found in well"))
            return False


class PlateFactory:
    @classmethod
    def get_well_names(cls, path: str, divider: str, pattern: str) -> list:
        """Get well names from parent directory with all images in plate.

        Args:
            path (str): Target path which will be parsed
            divider (str): Divider for well name
            pattern (str): Regex expression to match image files in folder

        Returns:
            list: List of unique well names.
        """
        files = glob.glob(os.path.join(path, pattern))

        well_names = []

        for f in files:
            base_name = os.path.basename(f)
            well_name = base_name.split(divider)[0]

            if well_name not in well_names:
                well_names.append(well_name)

        return well_names

    @classmethod
    def from_dir(
        cls, plate_name: str, path: str, divider: str = "--", pattern: str = "*3D Decon*"
    ) -> Plate:
        """Automatically create plate from directory.

        Uses our conventions, can be overriden.

        Args:
            plate_name (str): Name of the plate.
            path (str): Directory containing all plate images.
            divider (str): Divider between well name and rest of string
            pattern (str, optional): String pattern that all image files contain. 
                Defaults to "*3D Decon*".

        Returns:
            Plate: Plate object created from directory.
        """
        plate = Plate(plate_name, path)

        well_names = sorted(cls.get_well_names(path, divider, pattern))

        for well_name in well_names:
            well = Well(
                f"{plate_name}__Well__{well_name}",
                loc=well_name,  # A1, A2, etc.
            )

            well.set_parent(plate)

            valid = WellManager.create_fovs(well, path, pattern)

            print(f"{well_name} has {len(well.fovs)} FOVs")

            plate.add_well(well)

        return plate
