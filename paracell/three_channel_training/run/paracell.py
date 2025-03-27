import os

from typing import List
import cv2
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed
from multiprocessing.pool import ThreadPool

from feature_extraction.analysis import CellAnalysisMixin
from paracell.paradata import Cell, FOV, Well
from paracell.improcess import illumination
from paracell.manager import PlateFactory, WellManager
from paracell.segmentation.segmentors import DefaultCellposeSegmentor
from paracell.three_channel_training.config import Config
from paracell.improcess.ops import cropped_img
from paracell.paralog import get_paralogger

def create_red_mask(hsv_image: np.ndarray):
    """Creates a mask for the dense red pixels."""

    # saturation, value > 20, 15 respectively
    # red is [0, 20] and [150, 180]
    left_red_mask = cv2.inRange(hsv_image, (0, 20, 60), (20, 255, 255))
    right_red_mask = cv2.inRange(hsv_image, (150, 20, 60), (180, 255, 255))

    hsv_mask = cv2.bitwise_or(left_red_mask, right_red_mask)

    # Dilate and erode to remove noise
    mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((8, 8), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((10, 10), np.uint8))
    return (mask > 0).view(np.uint8)

class PseudolabelIntensityAnalysis(CellAnalysisMixin):
    """Adds intensity analysis for the pseudolabelling methods."""

    prefix = "PSEUDOLABEL"
    name = "Pseudolabel Analysis"

    @staticmethod
    def get_fitc_average(cell: Cell, fitc_channel: np.ndarray) -> float:
        """Returns the average FITC intensity for the cell."""
        processed = cropped_img(fitc_channel, cell.bbox)

        # Get and add the mean intensity.
        # Only for the cell inside the mask.
        # Prevents the cell shape affecting the relative means.
        return processed[cell.mask.view(bool)].mean()

    @classmethod
    def analyze_cell(cls, cell: Cell, fov: FOV):
        """Adds pseudolabelling related stats.

            More specifically, FITC mean intensity with and
            without cyan subtraction and the red percentage.
        """

        # Absolute subtraction to remove Cyan bleedthrough.
        if not fov.is_processed_channel("no_bleedthrough", "FITC"):
            cyan = fov.get_channel("Cyan")
            fitc = fov.get_channel("FITC")

            processed = cv2.subtract(fitc, cyan)
            fov.add_processed_channel("no_bleedthrough", "FITC", processed)

        # Count the red cells.
        if not fov.is_processed_channel("red_mask", "FITC"):
            image = np.dstack([
                fov.get_channel("FITC"),
                fov.get_channel("Cyan"),
                fov.get_channel("DAPI")
            ])
            image = cv2.convertScaleAbs(image, alpha=1/256)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            red_mask = create_red_mask(image)
            fov.add_processed_channel("red_mask", "FITC", red_mask)

        cell.add_statistic(
            f"{cls.prefix}__FITC_Mean_Intensity",
            cls.get_fitc_average(cell, fov.get_channel("FITC"))
        )
        cell.add_statistic(
            f"{cls.prefix}__Cyan_Sub_Mean_Intensity",
            cls.get_fitc_average(cell, fov.get_processed_channel("no_bleedthrough", "FITC"))
        )

        cell.add_statistic(
            f"{cls.prefix}__Red_Percentage",
            cls.get_fitc_average(cell, fov.get_processed_channel("red_mask", "FITC"))
        )


def run_paracell_default_segmentor(config: Config) -> None:
    """
    Runs paracell to segment all cells, using cellpose's segmentor.
    """
    paracell_logger = get_paralogger()

    channels = config.channels
    n_workers = config.n_jobs

    for run in config.runs:
        base_path = run.base_path
        raw_image_path = run.raw_image_path
        illumcor_config = run.illumination_correction_config
        illumcor_path = illumcor_config.illumcor_path
        illumcor_model_path = illumcor_config.illumcor_model_path

        # Ensure existence of required dirs.
        os.makedirs(base_path, exist_ok=True)
        os.makedirs(illumcor_path, exist_ok=True)

        # Apply illumcor if needed.
        illumcor = illumination.BaSiCPyWrapper(
            model_path=illumcor_model_path,
            input_path=raw_image_path,
            output_path=illumcor_path,
            channels=channels,
            n_workers=n_workers
        )

        if illumcor_config.use_illumcor:
            if illumcor.is_loaded():
                paracell_logger.info("illumcor model loaded. Transforming all channels...")
                illumcor.transform_all()
            else:
                paracell_logger.info("illumcor model not loaded. Fitting to all channels...")
                illumcor.fit_transform_all()

            illumcor.save(os.path.join(illumcor_path, "illumcor_funcs.npy"))

        # Load the plate
        plate = PlateFactory.from_dir(
            run.plate_name, raw_image_path, divider="--", pattern="*3D Decon*.tif"
        )
        plate.set_output_dir(base_path)
        plate.to_json(os.path.join(base_path, "plate.json"))

        # TODO: add the paracell segmentor configs.
        segmentor = DefaultCellposeSegmentor(output_path=base_path)
        pool = ThreadPool(n_workers) # pool for analysis

        for well in tqdm(plate.wells, desc="Wells"):
            well: Well

            # The ones being segmented are automatically analyzed.
            # Separation is so non-segmented ones don't miss analysis.
            to_segment: List[FOV] = []
            to_analyze: List[FOV] = []

            for fov in well.fovs:
                if os.path.isfile(segmentor.get_seg_path(fov)):
                    paracell_logger.debug("Segmentation file found for %s. Skipping...", fov.prefix)
                    to_analyze.append(fov)
                else:
                    to_segment.append(fov)

            analyses = [PseudolabelIntensityAnalysis()]

            # Add all the analyses first, since segmentation is blocking.
            for fov in to_analyze:
                # This isn't multiprocessed since it causes us to run out of memory.
                # TODO: restructure the analysis to be multiprocessed, without using too much memory.
                WellManager.analyze_fov(well, fov, analyses, raw_image_path, channels, base_path)
                # pool.apply_async(WellManager.analyze_fov, (well, fov, analyses, raw_image_path, channels, base_path))

            for fov in to_segment:
                if not segmentor.is_loaded():
                    segmentor.initialize()

                segmentor.save_seg_output(segmentor.segment_fov(fov, update_fov=True), fov)
                pool.apply_async(WellManager.analyze_fov, (well, fov, analyses, raw_image_path, channels, base_path))
        
            pool.close()
            pool.join()

            pool = ThreadPool(n_workers)

        # Deallocate the segmentor and wait for the tasks to finish.
        segmentor.deallocate()
