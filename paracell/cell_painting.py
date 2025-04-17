"""
Classes and functions to support analysis of cell painting plates.
"""

import os
from collections import OrderedDict
import json
from uuid import UUID
import cv2
from paracell.paradata import FOV, Plate, Well
from paracell.paralog import get_paralogger


class CellPaintingFOV(FOV):
    def __init__(self, prefix: str, project_dir: str, channel_to_image_name: dict):
        super().__init__(prefix)

        self._project_dir = project_dir
        self._channel_to_image_name = channel_to_image_name

    def load_channels(self, reload=False) -> None:
        if self.is_channels_loaded() and not reload:
            return

        for key, name in self._channel_to_image_name.items():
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
        # The UUID is glued to the channel name.
        channel_name = tokens[3][:2]

        if well_name not in wells:
            wells[well_name] = OrderedDict()
        if fov_name not in wells[well_name]:
            wells[well_name][fov_name] = [None] * len(channel_order)

        channels_list = wells[well_name][fov_name]
        # the name is w1, w2, ...
        channel_idx = int(channel_name[1:])-1

        # It seems like some datasets have a 6th channel, high density.
        if channel_idx == 5:
            continue

        if not channel_name.startswith("w") or channel_idx > 5:
            logger.warning("Possibly unexpected channel name %s.", channel_name)
            continue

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
