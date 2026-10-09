"""Controls serialization and deserialization of objects in the Paracell package."""

from abc import ABC, abstractmethod
import os
import json
import uuid
import glob
import pandas as pd
from paracell.paradata import Plate, Well, FOV, Cell
import paracell.segmentation.segmentors as segmentors
from paracell.manager import PlateFactory
from paracell.paralog import get_paralogger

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

        cell_outline_idx = cell_dict["METADATA__OutlineIdx"]
        cell = Cell(outline_idx=cell_outline_idx, cell_uuid=cell_uuid)
        cell.set_parent_fov(parent)

        # Add back cell level metadata
        CELL_METADATA = [
            "METADATA__Segmentation_Probability"
        ]

        for stat in CELL_METADATA:
            if stat in cell_dict:
                cell.add_statistic(stat, cell_dict[stat])

        # Add statistics to cell
        for k, v in cell_dict.items():
            if k.startswith("METADATA__") or k == "index":
                continue

            # add cell statistics
            cell.add_statistic(k, v)

        return cell


class FOVDeserializer(Deserializer):
    @classmethod
    def from_dict(cls, fov_dict: dict, segmentor: segmentors.Segmentor = None) -> FOV:
        """Deserialize FOV object from dictionary.

        Args:
            fov_dict (dict): Dict containing FOV metadata
            segmentor (segmentors.Segmentor, optional): Segmentor used to segment FOV. Defaults to None.
                If None, only metadata is loaded. Cells are not loaded.

        Returns:
            FOV: FOV object.
        """
        fov = FOV(
            prefix=fov_dict["METADATA__Prefix"],
            fov_uuid=uuid.UUID(hex=fov_dict["METADATA__UUID"]),
        )

        # Set metadata
        fov.set_parent_path(fov_dict["METADATA__ParentPath"])
        fov.set_seg_path(fov_dict["METADATA__SegOutputPath"])
        fov.set_csv_path(fov_dict["METADATA__CSVOutputPath"])
        fov._imdata_path = fov_dict["METADATA__ImageLevelOutputPath"]

        if segmentor:
            return cls.read_cells(fov, segmentor)

        return fov

    @classmethod
    def read_cells(cls, fov: FOV, segmentor: segmentors.Segmentor) -> FOV:
        """Read FOV CSV containing cell info and load them into the FOV.

        Args:
            fov (FOV): FOV object to load cells into
            segmentor (segmentors.Segmentor): Segmentor used to segment FOV

        Returns:
            FOV: FOV object with cells loaded into it.
        """
        # Load segmentation data into FOV object
        fov.set_seg_path(segmentor.get_seg_path(fov))
        segmentor.segment_fov(fov, update_fov=True)

        # Read cell CSV and load them into the FOV
        FOVDeserializer.cells_from_csv(fov)
        return fov

    @staticmethod
    def cells_from_csv(fov: FOV) -> bool:
        """Replaces the FOV cells with cells that are
        from the FOV's corresponding cells csv file.

        Precondition:
            - FOV must have channels loaded and be segmented.
            - FOV's csv_path is set, ie not None.

        Args:
            fov (FOV): FOV to construct cells on.
        
        Returns:
            bool: If the cells were loaded successfully.
        """
        logger = get_paralogger()

        csv_path = fov.csv_path

        try:
            if csv_path.endswith(".parquet"):
                df_loaded = pd.read_parquet(csv_path)
            else:
                df_loaded = pd.read_csv(csv_path, engine="pyarrow")
            cell_records = df_loaded.reset_index().to_dict(orient="records")
        except Exception as _:
            logger.warning(
                "Failed to read cell records at %s",
                csv_path
            )
            return False

        fov._cells = []

        for cell_dict in cell_records:
            # Check if the cell belongs to the current FOV
            if cell_dict["METADATA__FOV_UUID"] != fov._uuid.hex:
                logger.warning(
                    f"Skipped cell {cell_dict['METADATA__UUID']} as it does not belong to current FOV."
                )
                continue

            # Construct Cell object with stats.
            curr_cell: Cell = CellDeserializer.from_dict(cell_dict, parent=fov)

            # Add cell to FOV and create mask, bbox, outline props
            fov.add_cell(curr_cell)
            curr_cell.update_seg(curr_cell.outline_idx)

        return True

    @classmethod
    def from_json(cls, fpath: str, segmentor: segmentors.Segmentor) -> FOV:
        """Deserialize FOV object from JSON output.

        Args:
            fpath (str): File path to JSON file
            segmentor (segmentors.Segmentor): Segmentor used to segment FOV

        Returns:
            FOV object.
        """
        with open(fpath, "r") as json_file:
            obj_dict = json.load(json_file)

            return cls.from_dict(obj_dict, segmentor)


class WellDeserializer(Deserializer):
    @classmethod
    def from_json(cls, fpath):
        raise NotImplementedError(
            "WellDeserializer does not support JSON deserialization because well JSONs are not outputted."
        )

    @classmethod
    def from_dict(cls, well_dict: dict, parent: Plate = None) -> Well:
        """Creates Well object from metadata dictionary.

        Args:
            well_dict (dict): Dictionary containing metadata for well
            parent (Plate, optional): Parent plate. Defaults to None.

        Returns:
            Well: Well object.
        """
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
                name=well_name, loc=i+1, well_uuid="unknown", parent_plate=plate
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
