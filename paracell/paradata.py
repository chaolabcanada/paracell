import logging
import uuid
from uuid import UUID
import datetime
import os
import gc
import glob
from collections import OrderedDict
from typing import List, Union, Optional
import cv2
import numpy as np
import pandas as pd
import asyncio
import warnings
import json
import copy
from paracell.improcess import ops
from paracell.improcess import manipulation as manip
from paracell.utils.io import atomic_write_csv, atomic_write_json, atomic_write_parquet
from torch import Value

logger = logging.getLogger(__name__)

class Cell:
    def __init__(self, outline_idx: Optional[int] = None, cell_uuid: Optional[uuid.UUID] = None):
        if cell_uuid is None:
            self._uuid = uuid.uuid4()
        else:
            self._uuid = cell_uuid

        if outline_idx is None:
            warnings.warn(f"Outline index not set for cell {self._uuid}.")
        self._outline_idx = outline_idx

        self._data = {}
        self.fov = None
        self._bbox = None
        self._mask = None
        self._outline = None

    def __getitem__(self, item):
        return self._data[item]

    @property
    def bbox(self) -> tuple:
        """Get bounding box of the cell.

        Returns:
            tuple: Bounding box coordinates (x1, y1, x2, y2)
        """
        return self._bbox

    @property
    def mask(self) -> np.ndarray:
        """Get the mask of the cell.

        Returns:
            np.ndarray: Binary mask of the cell, where 1 is the cell and 0 is the background.
        """
        return self._mask

    @property
    def uuid(self) -> uuid.UUID:
        """Get UUID of the cell.

        Returns:
            uuid.UUID: Returns UUID.
        """
        return self._uuid

    @property
    def outline_idx(self) -> int:
        """Get the index of the outline in the FOV.

        Returns:
            int: Index of the outline in the FOV.
        """
        return self._outline_idx

    def deallocate(self):
        """Delete memory-intensive image attributes of the cell."""
        del self._outline
        del self._mask

    def update_seg(self, outline_idx: Optional[int]) -> None:
        """Load outline, mask and bbox of cell for analysis.

        Args:
            outline_idx (int): Index of the outline in the FOV.

        Returns:
            None
        """
        self.fov: FOV

        if self._outline_idx is None:
            self._outline_idx = outline_idx
        else:
            outline_idx = self._outline_idx # use existing outline_idx if it exists
        
        # get mask & outline from fov - outline_idx
        # pixel values - 1 = cell 1, 2 = cell 2, ... 0 = background
        # Need to get mask, bbox, then crop. Crop to save memory.
        self._mask = manip.get_single_idx(self.fov.masks, outline_idx, dtype=np.uint8)
        self._bbox = manip.get_bbox(self._mask)
        self._mask = ops.cropped_img(self._mask, self._bbox)

        self._outline = manip.get_single_idx(
            ops.cropped_img(self.fov.outlines, self._bbox),
            outline_idx,
            dtype=np.uint8
        )

        # The copy is so the large temp array is deallocated from memory.
        self._mask = self._mask.copy()
        self._outline = self._outline.copy()

    def set_outline_idx(self, idx: int) -> None:
        """Set the outline index of the cell within the FOV.

        Args:
            idx (int): Index of the outline in the FOV.
        """
        self._outline_idx = idx

    def add_statistic(self, stat: str, val: float) -> None:
        """Add a statistic to the cell.

        Args:
            stat (str): Name of statistic.
            val (float): Value of statistic.
        """
        self._data[stat] = val

    def get_statistic(self, stat: str) -> float:
        """Get the value of a certain cell statistic.

        Args:
            stat (str): Name of the statistic.

        Returns:
            float: Value of the statistic.
        """
        return self._data[stat]

    def set_parent_fov(self, fov):
        """Set the parent FOV of the cell.

        Args:
            fov (FOV): Parent FOV that the cell belongs to.
        """
        self.fov = fov

    def get_parent(self):
        """Get parent FOV that the cell belongs to.

        Returns:
            FOV / None: Parent FOV or None (default).
        """
        return self.fov

    def to_dict(self, select_prefix="") -> dict:
        """Export cell data to dictionary format. Precursor to pandas DataFrame.

        Can selectively export cell data based on a prefix.

        Args:
            select_prefix (str, optional): Will only export variables starting with this prefix.
            Defaults to "" (will select all variables irrespective of prefix).

        Returns:
            dict: Contains cell metadata and statistics - {statistics: values, ...}.
        """
        cell_dict = {}

        # add metadata
        cell_dict["METADATA__UUID"] = self._uuid.hex
        cell_dict["METADATA__FOV_Prefix"] = self.fov.prefix
        cell_dict["METADATA__FOV_UUID"] = self.fov._uuid.hex
        cell_dict["METADATA__OutlineIdx"] = self._outline_idx

        # add data
        for k, v in self._data.items():
            # if select_prefix is specified, only add keys that start with that prefix
            if len(select_prefix) > 0:
                if k.startswith(select_prefix):
                    cell_dict[k] = v
            else:
                cell_dict[k] = v

        return cell_dict


class FOV:
    """Class representing a field of view (FOV) in a well.

    Consists of 5 channels.
    """
    def __init__(self, prefix: str, fov_uuid: uuid.UUID = None):
        if fov_uuid == None:
            self._uuid = uuid.uuid4()
        else:
            self._uuid = fov_uuid

        self.prefix = prefix  # relative file name of FOV (excluding channels)
        self.channels = OrderedDict()  # { channel_name (str): channel_img (np.ndarray) }

        self.processed_channels = OrderedDict()

        self._cells: List[Cell] = []
        self._outlines = None # np.ndarray
        
        self._data = {}  # image-level statistics can be stored here
        self._parent = None  # parent well
        self._parent_path = None # parent path (where images are stored)
        self._shape = None  # shape of the FOV image
        self._csv_path = None
        self._imdata_path = None
        self._seg_path = None
        self._dtype = None
        self._masks = None

        # bulk computation
        self._cell_outlines = OrderedDict() # { outline_idx (int): outline_img (np.ndarray) }
        self._cell_masks = OrderedDict() # { outline_idx (int): mask_img (np.ndarray)}

    def __repr__(self):
        """Return string representation of cell."""
        return f"{self.prefix} (UUID: {self._uuid})"

    def __len__(self):
        """Return number of cells in the FOV."""
        return len(self._cells)

    @property
    def data(self) -> dict:
        """Get image-level data of the FOV.

        Returns:
            dict: Dictionary containing all image-level statistics.
        """
        return self._data

    @property
    def cells(self) -> List[Cell]:
        """Get list of cell objects in the FOV.

        Returns:
            list: List of cell objects.
        """
        return self._cells

    @property
    def shape(self):
        return self._shape

    @property
    def seg_path(self):
        return self._seg_path

    @property
    def csv_path(self):
        return self._csv_path

    @property
    def masks(self):
        return self._masks

    @property
    def outlines(self):
        return self._outlines

    @property
    def dtype(self):
        if self._dtype:
            return self._dtype
        else:
            self._dtype = self.get_channel().dtype
            return self._dtype

    def update_dtype(self, dtype: np.dtype):
        if dtype:
            self._dtype = dtype
        else:
            self._dtype = self.get_channel().dtype

    def set_masks(self, arr: np.ndarray):
        """Set masks image for the FOV. Masks are binary images where each cell is a different intensity.
        Cell 1 = 1, Cell 2 = 2, ... 0 = background."""
        self._masks = arr

    def set_outlines(self, arr: np.ndarray):
        """Set outlines image for the FOV. Outlines are binary images where each cell outline is a different intensity.
        Cell 1 = 1, Cell 2 = 2, ... 0 = background."""
        self._outlines = arr

    def deallocate(self, run_gc: bool = True):
        """Deallocate all channels and cells from memory.

        Args:
            run_gc: If ``True`` (default, preserving legacy behaviour), invoke
                ``gc.collect()`` immediately. Pass ``run_gc=False`` in tight
                high-throughput loops (e.g., FOV-only embedding sweeps) to avoid
                repeated full-heap garbage collection pauses.
        """
        self.channels = OrderedDict()
        self.processed_channels = OrderedDict()
        self._masks = None
        self._outlines = None

        del self._cells

        if run_gc:
            gc.collect()

    def set_seg_path(self, seg_path: str) -> None:
        """Set segmentation output path of the FOV.

        This is generally the path to the segmentation file.

        Args:
            seg_path (str): Path to segmentation file.
        """
        self._seg_path = seg_path

    def set_csv_path(self, csv_path: str) -> None:
        """Set CSV output path of the FOV.

        Args:
            csv_path (str): Path to CSV file.
        """
        self._csv_path = csv_path

    def add_cell_outline_pair(self, cell: Cell, outline: np.ndarray) -> None:
        if cell.uuid not in self._outlines.keys():
            self._cell_outlines[cell.uuid] = outline
        else:
            warnings.warn("Outline already exists in FOV. Skipping addition.")

    def get_outline_from_cell(self, cell: Cell):
        return self._cell_outlines[cell.uuid]

    def get_outline_from_uuid(self, cell_uuid: uuid.UUID) -> np.ndarray:
        """Get outline from cell UUID.

        Args:
            cell_uuid (uuid.UUID): UUID of the cell.

        Returns:
            np.ndarray: Array of coordinates of the cell outline.
        """
        return self._cell_outlines[cell_uuid]

    def add_cell(self, cell: Cell) -> None:
        """Add cell to the FOV.

        Args:
            cell (Cell): Cell object.
        """
        self._cells.append(cell)

    def get_cell(self, cell_uuid: Union[uuid.UUID, str]) -> Cell:
        """Get cell by UUID.

        Args:
            cell_uuid (uuid.UUID): UUID of the cell.

        Returns:
            Cell: Cell object with the specified UUID.
        """
        if type(cell_uuid) is str:
            warnings.warn("cell_uuid is a string. Converting to UUID.")
            cell_uuid = uuid.UUID(cell_uuid)

        for cell in self._cells:
            if cell._uuid == cell_uuid:
                return cell

        return None

    def get_cell_by_idx(self, idx: int) -> Cell:
        """Deprecated. Use get_cell instead.

        Retrieves cell by index.

        Args:
            idx (int): Number of the cell in the FOV (in terms of order of cell segmented).

        Returns:
            Cell: Cell with the specified index.
        """
        for cell in self._cells:
            if cell.outline_idx == idx:
                return cell
        
        warnings.warn(f"Cell with index {idx} not found in FOV.")
        return None

    def add_statistic(self, stat: str, val: float) -> None:
        """Add image-level statistic of the FOV.

        Args:
            stat (str): Name of the image-level statistic.
            val (float): Value of the statistic.
        """
        self._data[stat] = val

    @property
    def parent_path(self):
        # infer from imdata_path if not set
        if self._parent_path is None:
            if self._imdata_path:
                logger.info(f"Parent path not set for FOV {self.prefix} ({self._uuid}). Inferring from imdata path.")
                return os.path.dirname(self._imdata_path)
            else:
                warnings.warn(f"Parent path not set for FOV {self.prefix} ({self._uuid}).")
                return None

        return self._parent_path

    def set_parent_path(self, path: str) -> None:
        """Sets the parent path of the FOV.

        Args:
            path (str): Parent path (folder) containing the FOV.\
                Ie, directory with raw microscopy images.
        """
        self._parent_path = path

    def get_parent(self):
        """Get parent Well of the FOV.

        Returns:
            paradata.Well: Parent Well of the FOV.
        """
        return self._parent

    def set_parent(self, parent) -> None:
        """Set parent Well of the FOV

        Args:
            parent (paradata.Well): Parent well of the FOV.
        """
        self._parent = parent  # Well

    def is_channels_loaded(self) -> bool:
        """Checks if channel have been loaded.

        Returns:
            bool: True if channels have been loaded, False otherwise.
        """
        return len(self.channels) > 0

    def add_processed_channel(self, plabel: str, channel: str, arr: np.ndarray, overwrite: bool = False):
        """Add processed channel to FOV processed_channels dict (for analysis).

        Args:
            plabel (str): Processed channel type.
            channel (str): Name of original channel
            arr (np.ndarray): Array to be set as the processed channel.
            overwrite (bool): Whether or not to overwrite existing processed channel if it exists.
        """
        if channel not in self.channels.keys():
            raise ValueError("Must be an existing channel.")
        
        pchannel_name = f"{plabel}__{channel}"

        if pchannel_name in self.processed_channels.keys():
            if overwrite:
                warnings.warn(f"{pchannel_name} already in list of processed channels for {self.prefix} (UUID = {self._uuid})! Overwriting.")
            else:
                warnings.warn(f"{pchannel_name} already in list of processed channels for {self.prefix} (UUID = {self._uuid})! Skipping.")
                return
        self.processed_channels[pchannel_name] = arr            

    def get_processed_channel(self, plabel: str, channel: str) -> np.ndarray:
        """Get existing processed channel from processed_channels dict.

        Args:
            plabel (str): _description_
            channel (str): _description_

        Returns:
            np.ndarray: _description_
        """      
        pchannel_name = f"{plabel}__{channel}"

        if channel not in self.channels.keys():
            raise ValueError(f"{channel} not found in FOV!")
        elif pchannel_name not in self.processed_channels.keys():
            raise ValueError(f"{channel} loaded but {pchannel_name} not found in FOV!")
        else:
            return self.processed_channels[pchannel_name]

    def is_processed_channel(self, plabel: str, channel: str) -> bool:
        """Check if processed channel exists in processed_channels dict.

        Args:
            plabel (str): _description_
            channel (str): _description_

        Returns:
            bool: _description_
        """
        pchannel_name = f"{plabel}__{channel}"

        return pchannel_name in self.processed_channels.keys()

    def load_channels(
        self,
        parent_path: str = "",
        divider: str = "--3D Decon_",
        suffixes: List[str] = ["DAPI", "Cyan", "FITC", "Cy3", "Cy5"],
        ext: str = ".tif",
        reload: bool = False
    ) -> None:
        """Loads channels into memory as numpy arrays.

        For instance, if you've instantiated an FOV object with a prefix
        D6--W00024--P00003--Z00002--T00000 and you have the following channels: DAPI, FITC, Cyan, Cy3, Cy5
        It can load all of these channels into memory.

        Args:
            parent_path (str): Parent directory where images are located.
            divider (str): Divider between prefix and suffix.
            suffixes (List[str]): List of channel suffixes that will be loaded.
            reload (bool): If channels that are already loaded need to be reloaded. Defaults to False.
        """
        dtypes = []

        if parent_path == "" and self.parent_path: # can infer from parent path
            parent_path = self.parent_path
        elif parent_path == "":
            raise ValueError("Parent path not set.")

        # Each channel is a separate TIF file
        for suffix in suffixes:
            if suffix in self.channels.keys() and not reload:
                continue

            channel_path = os.path.join(
                parent_path, f"{self.prefix}{divider}{suffix}{ext}"
            )

            if os.path.exists(channel_path):
                # Read as is (unchanged - unsigned 16-bit integer)
                im = cv2.imread(channel_path, cv2.IMREAD_UNCHANGED)

                # Add dtypes
                curr_dtype = im.dtype

                # Ensure all channels have same dtype
                if len(dtypes) > 0 and curr_dtype not in dtypes:
                    raise ValueError("Channel images must have the same dtype.")
                else:
                    dtypes.append(curr_dtype)
                
                # Ensure channels have same shape
                if self._shape is None:
                    self._shape = im.shape
                else:
                    if self._shape != im.shape:
                        raise ValueError("Channel images must have the same shape.")

                self.channels[suffix] = im
            else:
                warnings.warn(f"Channel {suffix} not found at {channel_path}")

    def get_channel(self, channel_name: str = "") -> np.ndarray:
        """Get channel image of the FOV from the channel name.

        Args:
            channel_name (str, optional): Name of the channel to be retrieved.
            Defaults to "" (will select the first channel in the OrderedDict).

        Returns:
            np.ndarray: Channel image (single channel).
        """
        if channel_name == "":
            return next(iter(self.channels.values()))
        else:
            return self.channels[channel_name]

    def cells_to_df(self, select_prefix="") -> pd.DataFrame:
        """Export cells to pandas DataFrame.

        Args:
            select_prefix (str, optional): Column prefixes to include in the dataframe. Defaults to "" (all columns will be included).

        Returns:
            pd.DataFrame: DataFrame containing cell data
        """
        cell_list = []

        # Reason why we filter features at dict level instead of dataframe level is because
        # it is more efficient
        for cell in self._cells:
            cell_dict = cell.to_dict(select_prefix=select_prefix)
            cell_list.append(cell_dict)

        return pd.DataFrame(cell_list)

    def to_parquet(self, path: str = "", feature_sets: list = []) -> None:
        """Export all cell data in FOV directly to Parquet format (float32 compact)."""
        if path == "":
            path = f"{self.prefix}_cells.parquet"

        if len(feature_sets) == 0:
            df = self.cells_to_df()
        else:
            dfs = [self.cells_to_df(select_prefix=prefix) for prefix in feature_sets]
            df = pd.concat(dfs, axis=1)
            df = df.loc[:, ~df.columns.duplicated()]

        # Downcast float64 feature columns to float32 for 2x smaller/faster I/O
        f64_cols = df.select_dtypes(include=[np.float64]).columns
        if len(f64_cols) > 0:
            df[f64_cols] = df[f64_cols].astype(np.float32)

        atomic_write_parquet(df, path, compression="snappy")
        self._csv_path = path

    def to_csv(self, path: str = "", feature_sets: list = []) -> None:
        """Export all cell data in FOV to CSV format.

        Args:
            path (str): Target path to export CSV to.
            feature_sets (list, optional): List of feature sets (prefixes) to include in CSV file.

            Defaults to [] (will export all feature sets, irrespective of prefix).
        """
        if path == "":
            path = f"{path}_{self.prefix}.csv"

        if len(feature_sets) == 0:
            df = self.cells_to_df()
            atomic_write_csv(df, path)
        else:
            for prefix in feature_sets:
                df = self.cells_to_df(select_prefix=prefix)
                atomic_write_csv(df, path)

        # after done saving, set the path
        self._csv_path = path

    def get_metadata_dict(self) -> dict:
        """Get dict containing metadata of the FOV.

        Returns:
            dict: Dictionary containing metadata of the FOV.
        """
        fov_dict = {}

        # Export metadata
        fov_dict["METADATA__UUID"] = self._uuid.hex
        fov_dict["METADATA__Prefix"] = self.prefix
        fov_dict["METADATA__ParentPath"] = self._parent_path
        fov_dict["METADATA__ImageLevelOutputPath"] = self._imdata_path
        fov_dict["METADATA__CSVOutputPath"] = self._csv_path
        fov_dict["METADATA__SegOutputPath"] = self._seg_path

        try:
            fov_dict["METADATA__Well"] = self.get_parent().uuid.hex
            fov_dict["METADATA__Plate"] = self.get_parent().get_parent().uuid.hex
        except Exception as e:
            fov_dict["METADATA__Well"] = None
            fov_dict["METADATA__Plate"] = None

        return fov_dict

    def to_json(
        self,
        fpath: str = "",
        export_imdata: bool = False,
        extra_metadata: Optional[dict] = None,
    ) -> None:
        """Export image-level FOV data to JSON format atomically.

        Args:
            fpath (str, optional): Target file path to export JSON to. Defaults to "".
            export_imdata (bool, optional): Include image-level stats. Defaults to False.
            extra_metadata (dict, optional): Additional metadata keys (e.g. checkpoint markers).
        """
        if fpath == "":
            fpath = f"{self.prefix}.json"

        self._imdata_path = fpath

        fov_dict = self.get_metadata_dict()
        if extra_metadata:
            fov_dict.update(extra_metadata)

        # Export image-level data
        if export_imdata:
            for k, v in self._data.items():
                fov_dict[f"IMDATA__{k}"] = float(v)

        # Export dict to JSON format atomically
        atomic_write_json(fpath, fov_dict, indent=4)


class Well:
    def __init__(
        self, name: str, loc: int, well_uuid: uuid.UUID = None, parent_plate=None
    ):
        if well_uuid is None:
            self._uuid = uuid.uuid4()
        else:
            self._uuid = well_uuid
        self.name = name
        self.loc = loc
        self._fovs = []
        self._fov_dicts = []
        self._parent = parent_plate  # Plate

    def __repr__(self):
        return f"{self.name} (UUID: {self._uuid})"

    @property
    def uuid(self) -> uuid.UUID:
        """Get UUID of the well.

        Returns:
            uuid.UUID: UUID of the well.
        """
        return self._uuid

    def get_parent(self):
        """Get parent plate of the well.

        Returns:
            Plate: Plate object that the well belongs to.
        """
        return self._parent

    def set_parent(self, parent):
        """Set parent plate of the well.

        Args:
            parent (Plate): Plate object that the well belongs to.
        """
        self._parent = parent  # Plate

    @property
    def fovs(self) -> List[FOV]:
        """Get FOVs in the well.

        Returns:
            list: List of FOVs in the well.
        """
        return self._fovs

    def get_fov(self, fov_uuid) -> FOV:
        """Get FOV by UUID.

        Args:
            fov_uuid (uuid.UUID): UUID of the FOV.

        Returns:
            FOV: Returns specified FOV.
        """
        for fov in self._fovs:
            if fov._uuid == fov_uuid:
                return fov

        return None

    def add_fov(self, fov: FOV) -> None:
        """Add FOV object to well.

        Args:
            fov (FOV): New FOV object belonging to the well.
        """
        if fov not in self._fovs:
            self._fovs.append(fov)
        else:
            warnings.warn("FOV already exists in well. Skipping addition.")

    def add_fov_metadata_dict(self, fov_dict: dict) -> None:
        """Add FOV metadata to well.

        Args:
            fov_dict (dict): Dictionary containing FOV metadata.
        """
        self._fov_dicts.append(fov_dict)

    def add_fov_metadata(self, fov: FOV) -> None:
        """Add FOV metadata to well.

        Args:
            fov (FOV): FOV object.
        """
        self._fov_dicts.append(fov.get_metadata_dict())

    def to_dict(self) -> dict:
        """Export well data to dictionary format. Precursor to pandas DataFrame.

        Returns:
            dict: Contains well metadata and statistics - {statistics: values, ...}.
        """
        well_dict = {}

        # add metadata
        well_dict["METADATA__UUID"] = self._uuid.hex
        well_dict["METADATA__Name"] = self.name
        well_dict["METADATA__Location"] = self.loc

        # add FOVs
        well_dict["FOVs"] = sorted(self._fov_dicts, key=lambda x: x["METADATA__Prefix"])

        return well_dict


class Plate:
    def __init__(
        self, name: str, path: str, plate_uuid: Optional[uuid.UUID] = None, output_dir: str = ""
    ):
        if plate_uuid is None:
            self._uuid = uuid.uuid4()
        else:
            self._uuid = plate_uuid

        self.name = name
        self.parent_dir = path
        self._wells: List[Well] = []
        self.creation_time = str(datetime.datetime.now())
        self._output_dir = output_dir

    def __repr__(self) -> str:
        return f"{self.name} (UUID: {self._uuid}) - Wells: {len(self._wells)}"

    @property
    def uuid(self) -> uuid.UUID:
        """Get UUID of the plate.

        Returns:
            uuid.UUID: UUID of the plate.
        """
        return self._uuid

    def get_parent(self) -> None:
        """Get parent of the plate. Should return none as plate is top-level.

        Returns:
            None
        """
        return None

    def set_parent(self, parent):
        """Set parent of the plate. Should raise an error as plate is top-level."""
        raise (NotImplementedError("Plate cannot have a parent"))

    @property
    def output_dir(self) -> str:
        return self._output_dir

    def set_output_dir(self, output_dir: str) -> None:
        """Set the output directory of the plate.

        Args:
            output_dir (str): Output directory for the plate.
        """
        self._output_dir = output_dir

    @property
    def wells(self) -> List[Well]:
        """Get list of wells in the plate.

        Returns:
            list: List of Well objects in the plate.
        """
        return self._wells

    def get_well(self, well_name: str) -> Well:
        """Get well by name. If well does not exist, return None.

        Args:
            well_name (str): Name of the well (e.g., A1).

        Returns:
            Well: Well object.
        """
        for well in self._wells:
            if well.name == well_name:
                return well
        return None

    def add_well(self, well: Well) -> None:
        """Add well to the plate.

        Args:
            well (Well): Well object belonging to the plate.
        """
        self._wells.append(well)

    def remove_well(self, well_uuid) -> None:
        """Remove well from plate (by UUID).

        Args:
            well_uuid (uuid.UUID): UUID of the well to be removed.

        Returns:
            None
        """
        for well in self._wells:
            if well._uuid == well_uuid:
                self._wells.remove(well)

    def to_json(self, fpath: str):
        """Export plate data to JSON format.

        Args:
            fpath (str): Target file path to export JSON to.
        """
        plate_dict = {}

        # Export metadata
        plate_dict["METADATA__UUID"] = self._uuid.hex
        plate_dict["METADATA__Name"] = self.name
        plate_dict["METADATA__CreationTime"] = self.creation_time
        plate_dict["METADATA__ParentDir"] = self.parent_dir
        plate_dict["METADATA__NumWells"] = len(self._wells)

        # Export wells
        plate_dict["Wells"] = []

        for well in self._wells:
            well_dict = well.to_dict()
            plate_dict["Wells"].append(well_dict)

        # Export dict to JSON format atomically
        atomic_write_json(fpath, plate_dict, indent=4)


"""
Database design

Tables
- Plates | plate_id, metadata.json file, analysis_config file
    - metadata.json should contain lookup to translate between UUID and human-readable names
        - should contain MD5 hash of analysis_config file
    - analysis_config should contain the analysis configuration for the plate
- Wells | plate_id - CSV file
    - Per-well output: Separate CSV file for each analysis type
- Views | plate_id, well_id, data
    - Per-view output: Separate CSV file for each analysis type
- Cells | plate_id, view_id, data

"""
