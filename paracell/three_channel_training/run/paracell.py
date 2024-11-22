import os

from typing import List
import cv2
from tqdm import tqdm
from joblib import Parallel, delayed
from multiprocessing.pool import ThreadPool

from feature_extraction.analysis import CellAnalysisMixin
from paracell.paradata import Cell, FOV, Well
from paracell.improcess import illumination
from paracell.manager import PlateFactory, WellManager
import paracell.segmentation as segmentation
from paracell.three_channel_training.config import Config
from paracell.improcess.ops import cropped_img
from paracell.paralog import get_paralogger

class FITCIntensityAnalysis(CellAnalysisMixin):
    """Adds only the FITC mean intensity with Cyan removed.
    For pseudolabelling purposes."""

    prefix = "FITC"
    name = "FITC Analysis"

    subtract_cyan = True

    @classmethod
    def analyze_cell(cls, cell: Cell, fov: FOV):
        """Adds stat FITC_Mean_Intensity to the cell."""

        # Absolute subtraction to remove Cyan bleedthrough.
        if cls.subtract_cyan and not fov.is_processed_channel("no_bleedthrough", "FITC"):
            cyan = fov.get_channel("Cyan")
            fitc = fov.get_channel("FITC")

            processed = cv2.subtract(fitc, cyan)
            fov.add_processed_channel("no_bleedthrough", "FITC", processed)

        fitc_chan = (fov.get_processed_channel("no_bleedthrough", "FITC") if cls.subtract_cyan
                     else fov.get_channel("FITC"))
        processed = cropped_img(fitc_chan, cell.bbox)

        # Get and add the mean intensity.
        # Only for the cell inside the mask.
        # Prevents the cell shape affecting the relative means.
        mean_intensity = processed[cell.mask.view(bool)].mean()

        cell.add_statistic(f"{cls.prefix}_Mean_Intensity", mean_intensity)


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
        segmentor = segmentation.DefaultCellposeSegmentor(output_path=base_path, override=False)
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
            
            analyses = [FITCIntensityAnalysis()]

            # Add all the analyses first, since segmentation is blocking.
            for fov in to_analyze:
                pool.apply_async(WellManager.analyze_fov, (well, fov, segmentor, analyses, raw_image_path, channels, base_path))

            for fov in to_segment:
                if not segmentor.is_loaded():
                    segmentor.initialize()

                masks, outlines = segmentor.segment_fov(fov)
                fov.set_masks(masks)
                fov.set_outlines(outlines)

                pool.apply_async(WellManager.analyze_fov, (well, fov, segmentor, analyses, raw_image_path, channels, base_path))
        
        # Deallocate the segmentor and wait for the tasks to finish.
        pool.close()
        pool.join()
        segmentor.deallocate()
