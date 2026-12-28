import glob
import os
import random
from typing import Dict, List, Optional, Tuple, TypedDict

import pandas as pd

from paracell.paralog import get_paralogger


class PlateSchema(TypedDict):
    """Typings for each individual plate in a plate info schema.

    Properties:
        plate_path (str): Path to folder of Paracell 2 segmented cells.
        platemap_path (str): Path to platemap CSV.
    """

    plate_path: str
    platemap_path: str


def read_plate(plate_path: str, plate_name: str, all_wells: List[pd.DataFrame]):
    """Reads all the wells in the folder `plate_path` and appends them to `all_wells`.

    Args:
        plate_path (str): Folder path.
        plate_name (str): Name of the plate.
        all_wells (List[pd.DataFrame]): List of all the well data.
    """
    # Load the all cells file if we have one of those.
    all_cells_file = os.path.join(plate_path, "all_cells.parquet")
    if os.path.exists(all_cells_file):
        all_cells = pd.read_parquet(all_cells_file)
        all_cells["METADATA__Plate"] = plate_name
        all_wells.append(all_cells)
        return

    csvs = sorted(glob.glob(os.path.join(plate_path, "*.csv")))  # []
    for csv in csvs:
        # ignore the qa csv cell files.
        if csv.endswith("all_cells.parquet") or csv.endswith("plate_cells.parquet"):
            continue

        try:
            well = pd.read_csv(csv)
            well["METADATA__Plate"] = plate_name
            all_wells.append(well)
        except pd.errors.EmptyDataError:
            continue
            # print(f"Empty data in {csv}")


class PseudoreplicateGenerator:
    """Get pseudoreplicate names for each FOV based on quadrant division.

    Pseudoreplicates can be used to aggregate profiles that simulate the effect of having multiple technical replicates at the plate level.

    This can help measure the robustness of aggregate profiles across positions in each well (profiles should be robust across quadrants)."""

    def __init__(self, wells: int, randomize: bool = False):
        """Initialize the PseudoreplicateGenerator

        Args:
            wells (int): Number of wells in the plate
            randomize (bool, optional): Whether or not to randomize quadrant generation based on image number. Defaults to False (will divide into 4 quadrants in order).
        """
        self.wells = wells
        self.randomize = randomize

    @classmethod
    def get_fov_quadrant_from_num(cls, fov_number: int, fovs_per_well: int, randomize=False) -> str:
        cmax = fovs_per_well
        increment = int(cmax / 4)
        base_idxs = [x for x in range(1, cmax + increment, increment)]

        # check if fov_number is in range
        if fov_number not in range(1, cmax + 1):
            raise ValueError(f"fov_number {fov_number} is not in range 1-{cmax}")

        idxs = list(range(1, cmax + 1))

        # deterministic shuffling
        if randomize:
            random.seed(4)
            random.shuffle(idxs)

        # should be the same if unshuffled
        idx_map = {x: i + 1 for i, x in enumerate(idxs)}

        logger = get_paralogger()
        logger.debug(base_idxs, idxs, idx_map)
        lower_limit = 0
        for q, upper_limit in enumerate(base_idxs):
            curr_rand_idx = idx_map[fov_number]

            logger.debug(
                f"Current quadrant: {q}, lower idx: {lower_limit}, upper idx: {upper_limit}"
            )
            logger.debug(
                f"Current number ({fov_number}) - current number's idx: {idx_map[fov_number]}"
            )
            if q > 0 and lower_limit <= curr_rand_idx and curr_rand_idx < upper_limit:
                curr_quadrant = q
            lower_limit = upper_limit

        return f"Q{curr_quadrant}"

    @classmethod
    def get_fov_quadrant(cls, fov_prefix: str, fovs_per_well: int, randomize: bool = False) -> str:
        # parse fov_prefix to return image number (p)
        image_num = int(fov_prefix.split("--P")[0].split("--")[0])

        quadrant = cls.get_fov_quadrant_from_num(image_num, fovs_per_well, randomize=randomize)

        return f"Q{quadrant}"

    def get_image_number(self, fov_prefix: str) -> int:
        # well_name = fov_prefix.split("--")[0]
        image_num = int(fov_prefix.split("--P")[-1].split("--")[0])

        return image_num

    def get_fov_replicate_name(self, fov_prefix: str) -> str:
        # parse fov_prefix to return image number (p)
        well_name = fov_prefix.split("--")[0]
        image_num = int(fov_prefix.split("--P")[-1].split("--")[0])

        quadrant = self.get_fov_quadrant_from_num(image_num, self.wells, self.randomize)

        return f"{well_name}-{quadrant}"


def get_platemap_metadata(plate_info, plate: str, well: str, variable_name: str):
    if plate in plate_info.keys():
        curr_platemap: dict = plate_info[plate]["platemap_metadata_dict"]
    else:
        raise ValueError("Invalid plate name.")

    if well in curr_platemap.keys():
        curr_well = curr_platemap[well]

        if variable_name in curr_well.keys():
            return curr_well[variable_name]
        else:
            raise ValueError(f"Well {well} does not have variable {variable_name}")
    else:
        raise ValueError(f"Well {well} not found in platemap")


# TODO: Make this add data onto the plate info schema.
def plate_info_to_parquet(
    plate_info: Dict[str, PlateSchema], output_path: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregates all the cells from the plate info
    into one DataFrame and saves it as a parquet file.

    Args:
        plate_info (Dict[str, PlateSchema]): The mapping of experiment name to plate schema. Note: data is added to the plate_info schema.
        output_path (Optional[str]): Path to save the aggregate parquet. IF None, will not save.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: Complete and filtered DataFrame respectively.
    """

    # Aggregate the data into one dataframe
    all_wells = []

    for plate_name, plate_data in plate_info.items():
        read_plate(plate_data["plate_path"], plate_name, all_wells)
        plate_data["platemap_object"] = pd.read_csv(plate_data["platemap_path"])
        # Labels the cells with metadata (Plate, Well, other information)
        plate_data["platemap_metadata_dict"] = (
            plate_data["platemap_object"].set_index("Well").to_dict(orient="index")
        )

    complete_df = pd.concat(all_wells, axis=0)

    # Add Plate suffix to metadata columns
    complete_df["METADATA__FOV_PrefixNew"] = (
        complete_df["METADATA__Plate"].astype(str)
        + "-"
        + complete_df["METADATA__FOV_Prefix"].astype(str)
    )

    pseudoreplicate_generator = PseudoreplicateGenerator(wells=64, randomize=False)
    complete_df["METADATA__ReplicateID"] = complete_df["METADATA__FOV_PrefixNew"].map(
        pseudoreplicate_generator.get_fov_replicate_name
    )

    complete_df["METADATA__ReplicateQuadrant"] = complete_df["METADATA__FOV_Prefix"].map(
        lambda x: pseudoreplicate_generator.get_fov_quadrant_from_num(
            pseudoreplicate_generator.get_image_number(x), 64
        )
    )
    complete_df["METADATA__Well"] = complete_df["METADATA__FOV_Prefix"].map(
        lambda x: x.split("--")[0]
    )
    complete_df["METADATA__PlateWell"] = (
        complete_df["METADATA__Plate"] + "-" + complete_df["METADATA__Well"]
    )

    complete_df["METADATA__Change"] = complete_df.apply(
        lambda x: get_platemap_metadata(
            plate_info, x["METADATA__Plate"], x["METADATA__Well"], "Change"
        ),
        axis=1,
    )
    complete_df["METADATA__ClinSig"] = complete_df.apply(
        lambda x: get_platemap_metadata(
            plate_info, x["METADATA__Plate"], x["METADATA__Well"], "Clinical Significance"
        ),
        axis=1,
    )

    # Filter all that have any null
    filtered_df = complete_df.dropna()

    # Use perimeter and area gating and only keep the ones that are not Pbase
    filtered_df = filtered_df[
        (filtered_df["BASIC_SHAPE__Perimeter"] > 100)
        & (filtered_df["BASIC_SHAPE__Area"] > 900)
        & (filtered_df["METADATA__ClinSig"] != "Pbase")
    ]

    if output_path:
        filtered_df.to_parquet(output_path, index=False)

    return complete_df, filtered_df


def qa_filter_complete_df(complete_df: pd.DataFrame, filter: pd.Series):
    """Filter the complete DataFrame based on a filter Series.
    Also prints thew length of the DataFrame before and after.

    Args:
        complete_df (pd.DataFrame): Complete DataFrame.
        filter (pd.Series): Filter Series.

    Returns:
        pd.DataFrame: Filtered DataFrame.
    """

    filtered_df = complete_df[filter]

    print(
        f"Length after filtering: {filtered_df.shape[0]}. Original length: {complete_df.shape[0]}"
    )

    return filtered_df


def qa_compare_filtered_complete_value_counts(
    columns: List[str], complete_df: pd.DataFrame, filtered_df: pd.DataFrame
) -> pd.DataFrame:
    """Compare the value counts of the columns in the complete and filtered DataFrames.

    Args:
        columns (List[str]): Columns to compare.
        complete_df (pd.DataFrame): Complete DataFrame.
        filtered_df (pd.DataFrame): Filtered DataFrame.

    Returns:
        pd.DataFrame: DataFrame that compares the columns of the complete and filtered DataFrames. (For pretty printing with Jupiter.)
    """

    compare_dfs = []

    for col in columns:
        compare_dfs.append(
            pd.DataFrame(
                {
                    "Complete": complete_df[col].value_counts(),
                    "Filtered": filtered_df[col].value_counts(),
                }
            )
        )

    return pd.concat(compare_dfs)


def print_metadata_cols(df: pd.DataFrame):
    """Prints a list of all the metadata column names."""

    print([col for col in df.columns.to_list() if col.startswith("METADATA__")])
