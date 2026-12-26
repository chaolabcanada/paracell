"""Classes and functions to support analysis of Cell Painting plates.

Supports standard 5-channel Cell Painting plates (Bray et al., 2016) as well as extended
multi-channel acquisitions such as 8-channel JUMP-CP plates combining 5 fluorescence
stains with 3 brightfield Z-planes (Chandrasekaran et al., 2025).

References
----------

* Bray, M.-A., Singh, S., Han, H., et al. (2016). Cell Painting, a high-content
  image-based assay for morphological profiling using multiplexed fluorescent dyes.
  *Nature Protocols*, 11(9), 1757-1774. https://doi.org/10.1038/nprot.2016.105
* Chandrasekaran, S. N., Ackerman, J., Alix, E., et al. (2025). JUMP Cell Painting
  dataset: morphological impact of 136,000 chemical and genetic perturbations.
  *Nature Methods*. https://doi.org/10.1038/s41592-025-02753-9
"""

import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, List, Optional, cast
from uuid import UUID

import cv2
import numpy as np
import pandas as pd
from sqlalchemy import Connection, create_engine, text

from paracell.feature_extraction.dfe import (
    DINOV2FeatureExtractor,
    RGBDINOv2FeatureExtractor,
)
from paracell.paracell_io import FOVDeserializer
from paracell.paradata import FOV, Plate, Well
from paracell.paralog import get_paralogger
from paracell.segmentation.segmentors import CellposeLoadSegmentor

# The metadata columns from
METADATA_COLUMNS = [
    "ImageNumber",
    "ObjectNumber",
    "Number_Object_Number"
]

SQL_METADATA_COLUMNS = [
    *METADATA_COLUMNS,
    "TableNumber"
]


class CellPaintingFOV(FOV):
    """Cell painting compatible adapter for FOVs."""

    def __init__(self, prefix: str, project_dir: str, channel_to_image_name: dict):
        """
        Args:
            prefix (str): FOV prefix.
            project_dir (str): Folder containing the images of the FOV.
            channel_to_image_name (dict): Mapping from channel name to image file name.
        """

        super().__init__(prefix)

        self._project_dir = project_dir
        self._channel_to_image_name = channel_to_image_name

    def load_channels(
        self,
        parent_path: str = "",
        divider: str = "_",
        suffixes: Optional[List[str]] = None,
        ext: str = ".tif",
        reload: bool = False
    ) -> None:
        if self.is_channels_loaded() and not reload:
            return

        wanted = set(suffixes) if suffixes is not None else None
        for key, name in self._channel_to_image_name.items():
            if wanted is not None and key not in wanted:
                continue
            # This should be warned about when the plate was made.
            if name is None:
                continue

            image_path = os.path.join(self._project_dir, name)
            self.channels[key] = cv2.imread(
                image_path,
                cv2.IMREAD_UNCHANGED
            )

            if self.channels[key] is None:
                get_paralogger().warning(
                    "Failed to load channel %s for FOV at image '%s'.",
                    key, image_path
                )

                del self.channels[key]

    @staticmethod
    def get_image_folder_path(project_dir: str, batch: str, plate_name: str) -> str:
        return os.path.join(project_dir, "images", batch, "images", plate_name)

    @staticmethod
    def get_analysis_folder_path(project_dir: str, batch: str, plate_name: str) -> str:
        return os.path.join(project_dir, "workspace", "analysis", batch, plate_name, "analysis")


def create_cell_painting_plate(
    project_dir: str,
    plate_name: str,
    channel_order: list[str]
) -> Plate:
    """Create a CellPainting plate of CellPaintingFOVs.

    This has limited support for broad institute cell painting datasets.

    Args:
        project_dir(str): Directory containing the raw cell painting images.
        plate_name(str): Name of the plate.
        channel_order(list[str]): Order of the channel names corresponding to the\
            w1, w2, ... ordering used by the cell painting pipeline.

    Returns:
        A CellPainting plate of CellPaintingFOVs.
    """
    logger = get_paralogger()

    plate = Plate(
        name=plate_name,
        path=project_dir
    )
    image_files = os.listdir(os.path.join(project_dir))
    wells = OrderedDict()

    # Image format is typically: <plate>_<well>_<site>_<channel><uuid>.tif
    # Example: HCT116 bortezomib_B03_s1_w177CD0F55-20FF-48D6-9015-99E679E6CCBF.tif
    # site is FOV
    for image in image_files:
        # Skip thumbnail images.
        if ("thumb" in image or
            image.startswith("._") or
            not image.endswith(".tif")):
            continue

        tokens = image.split("_")

        if len(tokens) < 4:
            logger.debug("Failed to parse image file name %s.", image)
            continue

        well_name = tokens[1]
        fov_name = tokens[2]
        # The UUID is glued to the channel name (e.g. w1..., w8..., w10...).
        chan_token = tokens[3]
        if not chan_token.startswith("w"):
            logger.warning("Possibly unexpected channel name %s.", chan_token[:2])
            continue
        digits = []
        for ch in chan_token[1:]:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if not digits:
            logger.warning("Possibly unexpected channel name %s.", chan_token[:2])
            continue

        channel_name = "w" + "".join(digits)
        channel_idx = int("".join(digits)) - 1

        # Preserve legacy behavior for 5-channel plates that contain an extra w6 file,
        # while supporting arbitrary channel counts (e.g. 8-channel CP+BF or 3-channel BF).
        if channel_idx < 0:
            logger.warning("Possibly unexpected channel name %s.", channel_name)
            continue
        if channel_idx >= len(channel_order):
            if len(channel_order) == 5 and channel_idx == 5:
                continue
            logger.warning("Possibly unexpected channel name %s.", channel_name)
            continue

        if well_name not in wells:
            wells[well_name] = OrderedDict()
        if fov_name not in wells[well_name]:
            wells[well_name][fov_name] = [None] * len(channel_order)

        channels_list = wells[well_name][fov_name]
        channels_list[channel_idx] = image

    # Sort wells lexographically.
    wells = OrderedDict(sorted(wells.items()))

    loc = 0
    # Construct all the wells and FOVs
    for well_name, fovs in wells.items():
        well = Well(name=well_name, loc=loc, parent_plate=plate)
        plate.add_well(well)
        loc += 1

        fovs = OrderedDict(sorted(fovs.items()))

        for fov_name, fov_images in fovs.items():
            channel_to_image_map = {}

            for chan_name, file_name in zip(channel_order, fov_images):
                if file_name is None:
                    logger.warning(
                        "FOV %s in well %s has missing channel %s.",
                        fov_name, well_name, chan_name
                    )

                channel_to_image_map[chan_name] = file_name

            # FOV prefix is the same as the analysis folder name
            # that goes: <plate>-<well>-<site>
            prefix = f"{plate_name}_{well_name}_{fov_name}"
            fov = CellPaintingFOV(
                prefix=prefix,
                project_dir=project_dir,
                channel_to_image_name=channel_to_image_map
            )
            fov.set_parent_path(project_dir)
            fov.set_parent(well)
            well.add_fov(fov)

    return plate


def map_to_existing_plate(plate: Plate, plate_json_path: str):
    """Sets plate, well, FOV uuid and other metadata
    to match that of the plate.json.

    Used for cell painting plates which can't be deserialized
    directly by paracell_io.

    Args:
        plate (Plate): Cell painting plate.
        plate_json_path (str): Path to plate.json.
    """

    logger = get_paralogger()

    with open(plate_json_path, "r") as json_file:
        plate_dict = json.load(json_file)

    plate.creation_time = plate_dict["METADATA__CreationTime"]
    plate._uuid = UUID(plate_dict["METADATA__UUID"])

    # Name and parent dir we'll just use the values in the config.

    if plate_dict["METADATA__NumWells"] != len(plate.wells):
        logger.warning(
            "plate.json well count %d doesn't match plate wells %d.",
            plate_dict["METADATA__NumWells"], len(plate.wells)
        )

    for well_dict in plate_dict["Wells"]:
        # Find the well in the plate.
        well = next(
            pw for pw in plate.wells if
            pw.name == well_dict["METADATA__Name"]
        )

        if well.loc != well_dict["METADATA__Location"]:
            logger.warning(
                "Well %s's loc %d is different in config %d.",
                well.name, well.loc, well_dict["METADATA__Location"]
            )

        # Load the UUID.
        well._uuid = UUID(well_dict["METADATA__UUID"])

        for fov_dict in well_dict["FOVs"]:
            fov = next(
                f for f in well.fovs if
                f.prefix == fov_dict["METADATA__Prefix"]
            )

            fov._uuid = UUID(fov_dict["METADATA__UUID"])
            fov.set_csv_path(fov_dict["METADATA__CSVOutputPath"])
            fov.set_seg_path(fov_dict["METADATA__SegOutputPath"])
            fov.set_parent_path(fov_dict["METADATA__ParentPath"])
            fov._imdata_path = fov_dict["METADATA__ImageLevelOutputPath"]


def _get_channel_from_col(col: str) -> str:
    try:
        return col.split('__')[1].split('_')[0]
    except IndexError:
        return ""

def split_cells_df_by_features(cells_df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Splits the Cells table into smaller tables so they fit into SQL databases.

    They are split into the following tables:
    - Each DINO channel is a table.
    - RGBDINO features.
    - Cells table containing conventional features.

    Args:
        cells_df: DataFrame containing all cell features including deep features.

    Returns:
        List of tuples (table name, dataframe) containing.
    """
    RGBDINO_PREFIX = f"{RGBDINOv2FeatureExtractor.prefix}__"
    DINO_PREFIX = f"{DINOV2FeatureExtractor.prefix}__"

    # Identify different types of columns
    rgb_dino_cols = [col for col in cells_df.columns if col.startswith(RGBDINO_PREFIX)]
    dino_cols = [col for col in cells_df.columns if col.startswith(DINO_PREFIX)]

    dino_channels = {
        _get_channel_from_col(col) for col in dino_cols
        if _get_channel_from_col(col) != ""
    }

    rgb_dino_df = cells_df[rgb_dino_cols + METADATA_COLUMNS].copy()
    dino_dfs = [
        cells_df[[col for col in dino_cols if f'__{channel}_' in col] + METADATA_COLUMNS].copy()
        for channel in dino_channels
    ]

    cells_df = cells_df.drop(columns=rgb_dino_cols + dino_cols)

    tables = [
        ("Cells", cells_df),
        ("RGBDINO", rgb_dino_df),
    ]
    tables.extend((f"DINO_{channel}", df) for channel, df in zip(dino_channels, dino_dfs))

    return tables


def _append_or_create_df(path: str, new_row: dict[str, list[Any]], sep: str = ",") -> pd.DataFrame:
    if os.path.exists(path):
        df = pd.read_csv(path, sep=sep)
        df = pd.concat([df, pd.DataFrame(new_row)], ignore_index=True)
    else:
        df = pd.DataFrame(new_row)
    df.drop_duplicates(inplace=True)
    df.to_csv(path, sep=sep, index=False)
    return df


def _write_basic_platemap_metadata(
    plate: Plate,
    metadata_dir: str | None,
    platemap_well_column: str,
):
    """Emit minimal metadata files expected by generate-profiles if a path is provided."""
    if metadata_dir is None:
        return

    os.makedirs(metadata_dir, exist_ok=True)
    platemap_dir = os.path.join(metadata_dir, "platemap")
    os.makedirs(platemap_dir, exist_ok=True)

    resolved_barcode = plate.name
    resolved_platemap_name = resolved_barcode

    barcode_df_path = os.path.join(metadata_dir, "barcode_platemap.csv")

    _barcode_df = _append_or_create_df(barcode_df_path, {
        "Assay_Plate_Barcode": [resolved_barcode],
        "Plate_Map_Name": [resolved_platemap_name]
    })

    plate_map_df_path = os.path.join(platemap_dir, f"{resolved_platemap_name}.txt")
    well_column = platemap_well_column if platemap_well_column.startswith("Metadata_") else f"Metadata_{platemap_well_column}"
    _plate_map_df = _append_or_create_df(
        plate_map_df_path,
        {
            well_column: [well.name for well in plate.wells]
        },
        sep="\t"
    )


def analyzed_fov_to_profiler_output(
    fov: FOV,
    image_number: int,
    save_dir: str,
    con: Optional[Connection]
):
    """Converts Paracell extracted features into cell profiler extracted features.

    Note: This has limited support and only outputs:
        - Analysis folder data, excluding most Image.csv metadata, Experiment.csv, and the outlines.
        - Data into the SQL database.

    Args:
        fov (FOV): FOV with cells analyzed to convert.
        image_number (int): Unique number of the FOV/Image.
        save_dir (str): Path to analysis folder of the specific FOV.
        con (Connection, optional): SQL connection.
    """
    os.makedirs(save_dir, exist_ok=True)

    fov_df = fov.cells_to_df()
    column_shape = (len(fov_df),)

    # Ensure METADATA__OutlineIdx is added for empty FOV loads.
    if fov_df.empty and "METADATA__OutlineIdx" not in fov_df.columns:
        fov_df["METADATA__OutlineIdx"] = pd.Series(dtype=np.int32)
    outline_idx_column = fov_df["METADATA__OutlineIdx"]

    fov_df["ImageNumber"] = np.full(column_shape, fill_value=image_number)
    fov_df["ObjectNumber"] = outline_idx_column
    fov_df["Number_Object_Number"] = outline_idx_column  # TODO: double check the correctness of this

    fov_df.drop(columns=[
        col for col in fov_df.columns if col.startswith("METADATA__")
    ], inplace=True)

    # Only the cell painting metadata


    cyto_df_columns: list[str] = [
        col for col in fov_df.columns if "Cytoplasm-localized" in col
    ]
    nuclear_df_columns: list[str] = [
        col for col in fov_df.columns if "Nuclear-localized" in col
    ]

    cyto_df = cast(pd.DataFrame, fov_df[cyto_df_columns + METADATA_COLUMNS].copy())
    nuclear_df = cast(pd.DataFrame, fov_df[nuclear_df_columns + METADATA_COLUMNS].copy())
    cells_df = fov_df.drop(columns=cyto_df_columns + nuclear_df_columns).copy()

    # Add the cell/cyto/nuclei relational metadata. They are lots of duplicate
    # one columns and outline_idx due to the way our data is structured.
    one_column = np.ones(column_shape, dtype=np.int32)

    # Cells
    cells_df["Children_Cytoplasm_Count"] = one_column
    cells_df["Parent_Nuclei"] = outline_idx_column

    # Nuclei
    nuclear_df["Children_Cells_Count"] = one_column
    nuclear_df["Children_Cytoplasm_Count"] = one_column

    # Cytoplasm
    cyto_df["Parent_Cells"] = outline_idx_column
    cyto_df["Parent_Nuclei"] = outline_idx_column

    image_df = pd.DataFrame({
        # NOTE: this might need to be modified to the actual plate name.
        "Metadata_Plate": [fov.get_parent().get_parent().name],  # type: ignore
        "Metadata_Well": [fov.get_parent().name],  # type: ignore
        "ImageNumber": [image_number],
        "TableNumber": [image_number]
    })

    # Save CSV files (keep original structure for CSV output)
    cyto_df.to_csv(os.path.join(save_dir, "Cytoplasm.csv"))
    nuclear_df.to_csv(os.path.join(save_dir, "Nuclei.csv"))
    cells_df.to_csv(os.path.join(save_dir, "Cells.csv"))
    image_df.to_csv(os.path.join(save_dir, "Image.csv"))

    # Add entries to the db too.
    if con:
        params = {
            "con": con,
            "if_exists": "append",
            "index": False,
            "chunksize": 16,
            "method": "multi"
        }

        tables = [*split_cells_df_by_features(cells_df), ("Cytoplasm", cyto_df), ("Nuclei", nuclear_df)]
        for table_name, df in tables:
            # Default the name to cells for the cells + deep features tables.
            prefix = table_name if table_name in ["Cytoplasm", "Nuclei"] else "Cells"

            # Unique one per image number.
            df["TableNumber"] = np.full(column_shape, fill_value=image_number)

            col_renaming = {
                col: f"{prefix}_{col}" for col in df.columns if col not in SQL_METADATA_COLUMNS
            }
            df = df.rename(columns=col_renaming)
            df.to_sql(table_name, **params)

        image_df.to_sql("Image", **params)

    return cells_df, cyto_df, nuclear_df, image_df


def plate_to_profiler_output(
    plate: Plate,
    analysis_dir: str,
    backend_dir: str,
    compressed: bool,
    database_url: str | None = None,
    metadata_dir: str | None = None,
    platemap_well_column: str = "Metadata_Well",
):
    """Creates a Cell Profiler styled output for a Paracell plate.

    Note: This has limited support and only outputs:
        - Analysis folder data, excluding most Image.csv metadata, Experiment.csv, and the outlines.
        - Backend folder containing only the SQL database.

    Args:
        plate (Plate): Plate in a folder with features extracted.
        analysis_dir (str): Analysis folder for the plate. Generally workspace/analysis/batch/plate/analysis/
        backend_dir (str): Backend directory for the plate. Generally workspace/backend/batch/plate/
        compressed (bool): If Paracell's analysis outputs have compressed seg files.
        database_url (str, optional): URL of the database to connect to, for the sqlalchemy engine.
        metadata_dir (str, optional): If provided, emit minimal barcode/platemap files under this directory.
        platemap_well_column (str, optional): Well column name for the platemap TSV.
    """
    os.makedirs(analysis_dir, exist_ok=True)
    os.makedirs(backend_dir, exist_ok=True)

    fov_counter = 1
    load_segmentor = CellposeLoadSegmentor(compressed)

    plate_name = os.path.basename(os.path.normpath(backend_dir))

    # Default to the sqlite file if no database url is provided.
    if database_url is not None:
        engine = create_engine(database_url)
        con = engine.connect()
    else:
        db_path = os.path.join(backend_dir, f"{plate_name}.sqlite")

        if os.path.exists(db_path):
            os.remove(db_path)
        engine = create_engine(f"sqlite:///{db_path}")

    con = engine.connect()

    _write_basic_platemap_metadata(
        plate=plate,
        metadata_dir=metadata_dir,
        platemap_well_column=platemap_well_column,
    )

    for well in plate.wells:
        for fov in well.fovs:
            # Load masks, and cells.
            load_segmentor.segment_fov(fov)
            FOVDeserializer.cells_from_csv(fov)

            # Saves into a folder ./analysis/<plate>-<well><site>
            # Site is only a single number

            site = int(fov.prefix.rsplit("s")[-1])
            subfolder = f"{plate.name}-{well.name}-{site}"
            output_folder = os.path.join(analysis_dir, "analysis", subfolder)

            analyzed_fov_to_profiler_output(fov, fov_counter, output_folder, con)
            fov.deallocate()
            fov_counter += 1

    CREATE_INDEX_INSTRUCTIONS = [
        "CREATE INDEX plate_well_image_idx ON Image(Metadata_Plate, Metadata_Well)",
        "CREATE INDEX table_image_idx ON Image(TableNumber, ImageNumber)",
        "CREATE INDEX table_image_object_cells_idx ON Cells(TableNumber, ImageNumber, ObjectNumber)",
        "CREATE INDEX table_image_object_cytoplasm_idx ON Cytoplasm(TableNumber, ImageNumber, ObjectNumber)",
        "CREATE INDEX table_image_object_nuclei_idx ON Nuclei(TableNumber, ImageNumber, ObjectNumber)"
    ]

    for ins in CREATE_INDEX_INSTRUCTIONS:
        con.execute(text(ins))

    con.close()


@dataclass
class PlatePath:
    batch: str
    plate: str
    image_dir: str
    analysis_dir: str
    metadata_dir: str
    paracell_output_dir: str


def get_plate_paths(images_path: str, workspace_path: str, paracell_analysis_dir: str) -> List[PlatePath]:
    """Get all the plates inside the image directory.

    Args:
        images_path (str): Path to the images folder in the cell painting dataset.
        workspace_path (str): Path to the workspace folder in the cell painting dataset.
        paracell_analysis_dir (str): Path for the Paracell analyses to be saved to.

    Returns:
        List[PlatePath]: plates
    """

    plates = []

    for batch_dir in sorted(os.listdir(images_path)):
        batch_dir_path = os.path.join(images_path, batch_dir)

        if not os.path.isdir(batch_dir_path):
            continue

        plate_dirs = os.listdir(os.path.join(batch_dir_path, "images"))
        for plate in sorted(plate_dirs):
            plate_dir_path = os.path.join(batch_dir_path, "images", plate)

            paracell_subdirs = [batch_dir]
            if len(plate_dirs) > 1:
                paracell_subdirs.append(plate)

            plates.append(PlatePath(
                batch=batch_dir,
                plate=plate,
                image_dir=plate_dir_path,
                analysis_dir=os.path.join(workspace_path, "analysis", batch_dir, plate, "analysis"),
                metadata_dir=os.path.join(workspace_path, "metadata", batch_dir),
                paracell_output_dir=os.path.join(paracell_analysis_dir, *paracell_subdirs)
            ))

    return plates
