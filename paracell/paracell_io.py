"""Controls serialization and deserialization of objects in the Paracell package."""

from abc import ABC, abstractmethod
import os
import json
import uuid
import warnings
import glob
import pandas as pd
import numpy as np
from paradata import Plate, Well, FOV, Cell
import segmentation
from paracell.manager import PlateFactory, WellManager, FOVManager


class Deserializer(ABC):
    @classmethod
    @abstractmethod
    def from_path(cls, fpath):
        """Get object from path/from prefix/other identifier.

        This function refers to generating new objects from disk, rather
        than deserializing from a file."""
        pass

    @classmethod
    @abstractmethod
    def from_file(cls, fpath):
        """Method to deserialize objects from file.

        Should return list of objects specified in file.
        """
        pass

    @classmethod
    @abstractmethod
    def from_dict(cls, obj_dict: dict):
        """Method to deserialize objects from dictionary.

        Args:
            obj_dict (dict): Dict containing information about object.
        """
        pass


class CellDeserializer(Deserializer):
    """Deserialize cells from CSV files."""

    @classmethod
    def from_dict(cls, cell_dict, parent: FOV) -> Cell:
        """Returns Cell object; does NOT load outlines.

        Args:
            cell_dict (_type_): Dictionary containing cell objects
            parent (FOV): _description_
        """
        cell_uuid = uuid.UUID(cell_dict["METADATA__UUID"])

        cell = Cell(cell_uuid=cell_uuid)
        cell.set_parent_fov(parent)

        # Add statistics to cell
        for k, v in cell_dict.items():
            if k.startswith("METADATA__"):
                continue

            # add cell statistics
            cell.add_statistic(k, v)

        return cell


class FOVDeserializer(Deserializer):
    @classmethod
    def from_dict(cls, fov_dict, segmentor: segmentation.Segmentor = None) -> FOV:
        fov = FOV(
            prefix=fov_dict["METADATA__Prefix"],
            fov_uuid=uuid.UUID(hex=fov_dict["METADATA__UUID"]),
        )

        # Set metadata
        fov.set_seg_path(fov_dict["METADATA__SegOutputPath"])
        fov.set_csv_path(fov_dict["METADATA__CSVOutputPath"])

        if segmentor:
            return cls.read_cells(fov, fov_dict, segmentor)

        return fov

    @classmethod
    def read_cells(cls, fov: FOV, segmentor: segmentation.Segmentor):
        # Load segmentation data into FOV object
        fov_outlines = segmentor.seg_masks_from_file(fov.seg_path)

        # Read cell CSV and load them into the FOV
        cell_csv_path = fov.csv_path
        
        # Turns into a list of dictionaries
        try:
            cell_records = (
                pd.read_csv(cell_csv_path, engine="pyarrow")
                .reset_index()
                .to_dict(orient="records")
            )
        except:
            warnings.warn("Could not read cell CSV file. Skipping cell loading.")
            return fov

        # Iterate through the rows of the cell dataframe
        for cell_dict in cell_records:
            # Check if the cell belongs to the current FOV
            if cell_dict["METADATA__FOV_UUID"] != fov._uuid.hex:
                warnings.warn(
                    f"Skipped cell {cell_dict['METADATA__UUID']} as it does not belong to current FOV."
                )
                continue

            # Construct Cell object and outlines
            curr_cell: Cell = CellDeserializer.from_dict(cell_dict, parent=fov)
            curr_outline_idx = cell_dict["METADATA__OutlineIdx"]
            curr_outline = fov_outlines[curr_outline_idx]

            # Set cell outline idx and outline
            curr_cell.update_mask(curr_outline_idx, curr_outline, fov.shape)
            curr_cell.set_parent_fov(fov)
            fov.add_cell(curr_cell)

            # Add cell and outline to FOV outline dictionary
            fov.add_outline_pair(cell=curr_cell, outline=curr_outline)
        
        return fov

    @classmethod
    def from_json(cls, fpath, segmentor):
        with open(fpath, "r") as json_file:
            obj_dict = json.load(json_file)

            return cls.from_dict(obj_dict, segmentor)


class WellDeserializer(Deserializer):
    @classmethod
    def from_json(cls, fpath):
        raise NotImplementedError(
            "WellDeserializer does not support JSON deserialization."
        )

    @classmethod
    def from_dict(cls, well_dict, parent=None) -> Well:
        well = Well(
            name=well_dict["METADATA__Name"],
            loc=well_dict["METADATA__Location"],
            well_uuid=uuid.UUID(well_dict["METADATA__UUID"]),
            parent_plate=parent,
        )

        for fov_dict in well_dict["FOVs"]:
            curr_fov: FOV = FOVDeserializer.from_dict(fov_dict)
            curr_fov.set_parent(well)
            well.add_fov(curr_fov)

        return well


class PlateDeserializer(Deserializer):
    @classmethod
    def from_json(cls, fpath):
        with open(fpath, "r") as json_file:
            plate_dict = json.load(json_file)

            return cls.from_dict(plate_dict)

    @classmethod
    def from_dict(cls, plate_dict) -> Plate:
        plate = Plate(
            name=plate_dict["METADATA__Name"],
            path=plate_dict["METADATA__ParentDir"],
            plate_uuid=uuid.UUID(plate_dict["METADATA__UUID"]),
        )

        for well_dict in plate_dict["Wells"]:
            curr_well = WellDeserializer.from_dict(well_dict, parent=plate)

            plate.add_well(curr_well)

        return plate

    @classmethod
    def from_salvage_dir(cls, path, segmentor):
        """DEPRECATED: Salvage method for loading plates from directory before plate JSON was created (if interrupted, for instance)."""
        plate = Plate("unknown", path)

        well_names = sorted(
            PlateFactory.get_well_names(path, divider="--", pattern="*_imdata.json")
        )

        for i, well_name in enumerate(well_names):
            well = Well(
                name=well_name, loc=i + 1, well_uuid="unknown", parent_plate=plate
            )

            fov_paths = sorted(glob.glob(os.path.join(path, f"{well_name}*_imdata.json")))

            for fov_path in fov_paths:
                with open(fov_path, "r") as f:
                    fov_dict = json.load(f)
                    
                    print(f"Loading FOV {fov_dict['METADATA__Prefix']}... CSV output path - {fov_dict['METADATA__CSVOutputPath']}")
                    fov = FOVDeserializer.from_dict(fov_dict, segmentor=None)
                    fov.set_parent(well)
                    well.add_fov(fov)
            
            plate.add_well(well)

        return plate
