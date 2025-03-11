import os
from typing import Optional
import pandas as pd
import cv2
from paracell.paradata import FOV, Plate, Well


class CellPaintingFOV(FOV):
    def __init__(self, prefix: str, project_dir: str, batch: str, plate_name: str):
        super().__init__(prefix)

        self._project_dir = project_dir
        self._batch = batch
        self._plate_name = plate_name

        self._channel_path_map = {}
        analysis_dir = CellPaintingFOV.get_analysis_folder_path(
            project_dir, batch, plate_name
        )
        self._image_csv_path = os.path.join(analysis_dir, prefix, "Image.csv")
        self._image_folder_path = CellPaintingFOV.get_image_folder_path(
            project_dir, batch, plate_name
        )

    def _load_channel_path_map(self):
        images = pd.read_csv(self._image_csv_path)

        channel_path_map = {}
        for key in images.keys():
            if not key.startswith("FileName_Orig"):
                continue

            # remove the "FileName_Orig" prefix
            chan_name = key[13:]
            chan_path = os.path.join(self._image_folder_path, images[key][0])
            channel_path_map[chan_name] = chan_path

        self._channel_path_map = channel_path_map

    def load_channels(self, reload=False) -> None:
        if self.is_channels_loaded() and not reload:
            return

        self._load_channel_path_map()

        for key, path in self._channel_path_map.items():
            self.channels[key] = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        # To remain compatible with chao_lab analysis
        self.channels["DAPI"] = self.channels["DNA"]

    @staticmethod
    def get_image_folder_path(project_dir: str, batch: str, plate_name: str) -> str:
        return os.path.join(project_dir, "images", batch, "images", plate_name)

    @staticmethod
    def get_analysis_folder_path(project_dir: str, batch: str, plate_name: str) -> str:
        return os.path.join(project_dir, "workspace", "analysis", batch, plate_name, "analysis")


def create_cell_painting_plate(
    project_dir: str,
    plate_name: str,
    batch: Optional[str] = None
) -> Plate:
    """Create a CellPainting plate of CellPaintingFOVs.

    This only supports datasets with an workspace/analysis folder.

    Args:
        project_dir(str): Root most directory containing the experiments(batches).
        plate_name(str): Name of the plate.
        batch(str, optional): Batch of the plate. Defaults to the\
            first batch in the workspace/analysis directory.

    Returns:
        A CellPainting plate of CellPaintingFOVs.
    """
    plate = Plate(
        name=plate_name,
        # the concept of a project path doesn't really work here.
        path=project_dir
    )

    if batch is None:
        batches_dir = os.path.join(project_dir, "workspace", "analysis")
        batch = os.listdir(batches_dir)[0]

    # Search for the wells
    # cellpainting-gallery/cpg0031-caicedo-cmvip/broad/workspace/analysis/BBBC043/52649/analysis
    # project_dir is the broad folder.

    analysis_fov_dir = CellPaintingFOV.get_analysis_folder_path(
        project_dir, batch, plate_name
    )
    fov_folders = sorted(os.listdir(analysis_fov_dir))

    # folder format: <plate>-<well>-<site>, so 52649-a01-s1 is well a1.
    # site is fov

    # Find all the wells
    well_count = 0
    for fov_folder in fov_folders:
        well_name = fov_folder.split("-")[1]

        well = plate.get_well(well_name)
        if well is None:
            loc = well_count
            well_count += 1

            well = Well(name=well_name, loc=loc, parent_plate=plate)
            plate.add_well(well)

        # create FOV
        fov = CellPaintingFOV(
            prefix=fov_folder,
            project_dir=project_dir,
            batch=batch,
            plate_name=plate_name
        )
        fov.set_parent(well)
        well.add_fov(fov)

    return plate
