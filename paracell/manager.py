"""
Manage plate configurations prior to data extraction.

Author: @floppase
"""
import os
import glob
import datetime
from typing import List
import uuid
import sqlite3
import warnings
from abc import ABC, abstractmethod

from paradata import Cell, FOV, Well, Plate
import paracell.improcess.manipulation as manip
import analysis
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
    def construct_cells(cls, fov: FOV, segmentor: segmentation.Segmentor) -> None:
        """Construct cells for a given FOV (perform segmentation and create cell objects.)

        Args:
            fov (FOV): FOV object to segment
            segmentor (segmentation.Segmentor): Segmentation model to pass in

        Returns:
            None
        """
        # Get masks file (different intensity pixel for each mask)

        print(f"Getting seg outputs for {fov.prefix} - seg_path: {fov.seg_path}")
        masks, outlines = segmentor.get_seg_outputs(fov)

        fov.set_masks(masks)
        fov.set_outlines(outlines)
        
        # Create cell objects from masks
        cell_idxs: list = manip.get_cell_indices(masks)

        # Iterate through indices and create cell objects
        for idx in cell_idxs:
            cell = Cell(idx)
            cell.set_outline_idx(idx)
            cell.set_parent_fov(fov)
            
            fov.add_cell(cell)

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
                fov.set_parent_path(parent_path)
                well.add_fov(fov)

        if len(well.fovs) > 0:
            return True
        else:
            raise (ValueError("No FOVs found in well"))
            return False

    def analyze_fov(well: Well, fov: FOV, segmentor: segmentation.Segmentor, analyses: List[analysis.CellAnalysisMixin], test_dir: str, channels: List[str], output_dir: str, output_files: bool = True) -> dict:
        """Analyze a single FOV.

        Args:
            well (paradata.Well): Well that the FOV belongs to.
            fov (paradata.FOV): FOV to analyze.
            segmentor (segmentation.Segmentor): Segmentor object to use.
            analyses (List[analysis.CellAnalysisMixin]): Analyses to perform on the FOV.
            test_dir (str): Parent path of the FOV (path where raw images are located and will be loaded from).
            channels (List[str]): Channels to load and analyze.
            output_dir (str): Directory where analysis outputs will be saved.
            output_files (bool): If True, output files will be saved to disk. Defaults to True.

        Returns:
            dict: Metadata dictionary for the FOV - can be appended to the well's metadata.
        """
        tstart = datetime.datetime.now()
        
        fov.load_channels(
            parent_path=test_dir,
            divider="--3D Decon_",
            suffixes=channels
        )

        FOVManager.construct_cells(
            fov=fov,
            segmentor=segmentor
        )

        for cell in fov.cells:
            cell: Cell
            # Load cell image
            cell.update_seg(cell._outline_idx)
            
            for curr_analysis in analyses:
                curr_analysis.analyze_cell(cell, fov)
            # cell.deallocate()
        
        tdelta = datetime.datetime.now() - tstart
        print(f"Completed analysis on {len(fov.cells)} cells in FOV {fov.prefix} (time elapsed: {tdelta}).")

        if output_files:
            fov.to_csv(os.path.join(output_dir, f"{fov.prefix}_cells.csv"))
            fov.to_json(os.path.join(output_dir, f"{fov.prefix}_imdata.json"))
        
        fov_metadata_dict = fov.get_metadata_dict()
        fov.deallocate()

        return fov_metadata_dict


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
