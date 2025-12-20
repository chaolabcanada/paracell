import copy
import datetime
import glob
import logging
import os
import warnings
import zipfile
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from multiprocessing import set_start_method
from typing import List, Optional, Tuple, Union
from uuid import UUID

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from paracell.cell_painting import create_cell_painting_plate, map_to_existing_plate
from paracell.config import (
    AnalysisPipelineConfig,
    IlluminationCorrectionConfig,
    SegmentationConfig,
)
from paracell.feature_extraction import dfe, vision
from paracell.feature_extraction.analysis import (
    CellAnalysisMixin,
    get_cell_analysis_classes,
)
from paracell.improcess.illumination import BaSiCPyWrapper
from paracell.manager import FOVManager, PlateFactory
from paracell.paracell_io import FOVDeserializer, PlateDeserializer
from paracell.paradata import FOV, Plate, Well
from paracell.paralog import add_default_paralog_handlers, get_paralogger
from paracell.segmentation.config import save_config
from paracell.segmentation.segmentors import (
    CellposeLoadSegmentor,
    DefaultCellposeSegmentor,
    SegmentationOutputGeneric,
    ThreeChannelCellposeSegmentor,
)
from paracell.config import PlateType


def create_plate(
    plate_name: str,
    image_dir: str,
    output_dir: str,
    plate_type: PlateType,
    channels: Optional[List[str]] = None,
    overwrite_analysis: Optional[bool] = True
):
    """Creates a plate based on config options.

    Warning:
        This immediately saves the plate.json to the disk. If\
        overwrite_analysis is enabled, this will clear the\
        old plate.json.

    Args:
        plate_name (str): Name of the plate.
        image_dir (str): Directory containing the raw microscopy images.
        output_dir (str): Directory to save analyses and segs.
        plate_type (PlateType): Type of plate.
        channels (List[str], optional): Channels to be loaded for\
            the images. This is used only for cell_painting plate\
            formats, to map w1, w2, ..., w5 to their channels.
        overwrite_analysis (bool, optional): If we redo the analysis\
            and want to overwrite the previous plate data.
    """

    plate_json_path = os.path.join(output_dir, "plate.json")
    is_new_plate = overwrite_analysis or not os.path.exists(plate_json_path)

    # Channels is for cell painting only.
    if plate_type == "chao_lab":
        # Load plate, either from scratch (dir) or from specified JSON file
        if is_new_plate:
            plate = PlateFactory.from_dir(
                plate_name, image_dir, divider="--", pattern="*3D Decon*.tif"
            )
        else:
            plate = PlateDeserializer.from_json(plate_json_path)
    elif plate_type == "cell_painting":
        # The cell painting project dir is actually the batch's dir.
        plate = create_cell_painting_plate(
            image_dir,
            plate_name,
            channels
        )

        # If it's an existing plate, remap the uuids on the wells/fovs.
        if not is_new_plate:
            map_to_existing_plate(plate, plate_json_path)
    else:
        raise ValueError(f"Invalid plate type: {plate_type}")

    # Add FOV metadata to wells for plate.json save.
    for well in plate.wells:
        for fov in well.fovs:
            well.add_fov_metadata(fov)

    plate.set_output_dir(output_dir)
    plate.to_json(plate_json_path)

    # Clear all the FOV metadata, since they will be
    # added back during analysis.
    # There should only be two saves, this initial one
    # and the one after the analysis ends.
    # The analysis pipeline checks for the existence of
    # files.
    for well in plate.wells:
        well._fov_dicts = []

    return plate


def create_segmentor(
    config: SegmentationConfig,
    output_dir: Optional[str] = None
) -> Union[DefaultCellposeSegmentor, ThreeChannelCellposeSegmentor]:
    # The 3ch model doesn't support n chans and the 2ch model only supports cyto3.
    # 3ch model if there is a model path provided.
    n_chans = 2 if config.seg_model_path is None else 3
    channels = config.channels[:n_chans]

    if n_chans == 3:
        return ThreeChannelCellposeSegmentor(
            config.seg_model_path,
            *channels,
            image_diam=config.image_cell_diam,
            output_path=output_dir,
            save_compressed=config.save_compressed
        )
    else:
        return DefaultCellposeSegmentor(
            {},
            *channels,
            image_diam=config.image_cell_diam,
            output_path=output_dir,
            save_compressed=config.save_compressed
        )


class _MockWell:
    """Mock well to simulate parent plate/well.
    Used by FOVTorchDataset to prevent the need
    to pickle the entire plate/well, as they may
    contain references to other FOVs.
    FOV.get_metadata_dict uses this to get the
    parent plate/well metadata.
    """
    def __init__(self, plate_uuid: UUID, well_uuid: UUID):
        self.uuid = well_uuid
        self.plate_uuid = plate_uuid

    def get_parent(self):
        class MockPlate:
            def __init__(self, plate_uuid: UUID):
                self.uuid = plate_uuid

        return MockPlate(self.plate_uuid)


class FOVTorchDataset(Dataset):
    """Dataset to facilitate loading FOVs with pytorch.'

    Attributes:
        well_start_ids: Mapping of FOV start index to\
            well ordering(as in fov_container).

    Important:
        FOVs have parent wells removed to prevent unnecessary pickling.
    """

    def __init__(
        self,
        fov_container: Union[Plate, Well, List[Well]],
        channels: Optional[List[str]] = None
    ):
        self._channels = channels
        self._fovs = []
        self._wells = []
        self.well_start_ids: List[int] = []

        if isinstance(fov_container, Plate):
            for well in fov_container.wells:
                self._add_well(well, len(self._fovs))
        elif isinstance(fov_container, Well):
            self._add_well(fov_container, len(self._fovs))
        elif isinstance(fov_container, list):
            for well in fov_container:
                self._add_well(well, len(self._fovs))
        else:
            raise ValueError(f"Invalid fov container type: {type(fov_container)}")

    def _add_well(self, well: Well, start_id: int):
        self.well_start_ids.append(start_id)

        for fov in well.fovs:
            fov: FOV
            # Prevent unnecessary picking.
            try:
                fov._parent = _MockWell(
                    fov.get_parent().get_parent().uuid,
                    fov.get_parent().uuid
                )
            except Exception as e:
                get_paralogger().warning("Error getting parent for FOV %s: %s", fov.prefix, e)
                fov._parent = None

        self._wells.append(well)
        self._fovs.extend(well.fovs)

    def __getitem__(self, idx: int) -> FOV:
        # Make a deep copy so the loaded channels
        # aren't cached on workers.
        fov: FOV = copy.deepcopy(self._fovs[idx])

        if self._channels is None:
            fov.load_channels()
        else:
            fov.load_channels(suffixes=self._channels)
        return fov, {
            "well_idx": self.get_well_idx(idx)
        }

    def get_well_idx(self, fov_idx: int) -> int:
        well_idx = 0
        while (well_idx < len(self.well_start_ids) and
               fov_idx >= self.well_start_ids[well_idx]):
            well_idx += 1
        return well_idx-1

    def __len__(self) -> int:
        return len(self._fovs)


def collate_fovs(batch) -> List[Tuple[FOV, dict]]:
    """Collate a list of FOVs into a batch."""
    return batch


def analyze_fov(
    fov: FOV,
    analyses: List[CellAnalysisMixin],
    cell_probabilities: np.ndarray,
    well_idx: int,
    output_dir: Optional[str] = None,
    deallocate_when_done: bool = True,
    overwrite_analyses: bool = True
):
    """For analyzing a single FOV, as a multiprocess task.

    It's assumed the FOVs has been segmented, but this will call create cells on FOVs.

    Args:
        fov (FOV): The FOV to analyze.
        analyses (List[CellAnalysisMixin]): The analyses to run.
        cell_probabilities (np.ndarray): List of segmentation probabilities for each cell.
        well_idx (int): Index of the well. Exists for multiprocessed setups.
        output_dir (str, optional): The directory to save the output files. None if not saving.
        deallocate_when_done (bool): Whether to deallocate the FOV when done. Defaults to True.
        overwrite_analyses (bool): If cell analyses should be overwritten. Defaults to True.

    Returns:
        Tuple[int, dict]: well_idx and the FOV metadata
    """
    cell_save_path = fov.csv_path
    # Default the cell save path if needed.
    if cell_save_path is None:
        cell_save_path = os.path.join(output_dir, f"{fov.prefix}_cells.csv")
        fov.set_csv_path(cell_save_path)

    # If cells need to be constructed from scratch.
    from_scratch = True

    # Only load if it's append mode and the file exists.
    # If it's unsuccessful, warn and load from scratch.
    if (not overwrite_analyses) and os.path.exists(cell_save_path):
        if not FOVDeserializer.cells_from_csv(fov):
            get_paralogger().warning(
                "Failed to load FOV cells from csv file %s. Recreating cells. Old data will be lost.",
                fov.csv_path
            )
        elif len(fov.cells) != fov.masks.max():
            # This can also happen due to holes in the masks,
            # but this doesn't happen from cellpose outputs.
            get_paralogger().warning(
                "Loaded csv cell count doesn't match FOV mask cell count. Csv path: %s",
                fov.csv_path
            )
        else:
            # Loaded successfully.
            from_scratch = False

    if from_scratch:
        FOVManager.construct_cells(fov, cell_probabilities)

    # Only do analyses not done already when not overwriting.
    completed_analysis_prefixes = set()
    if not overwrite_analyses and len(fov.cells) > 0:
        cell = fov.cells[0]

        unique_prefixes = np.unique([
            k[:k.index("__")] for k in cell.to_dict().keys()
        ])
        completed_analysis_prefixes = set(unique_prefixes.tolist())

    analyses = [
        analysis for analysis in analyses if
        analysis.prefix not in completed_analysis_prefixes
    ]

    for cell in fov.cells:
        for analysis in analyses:
            analysis.analyze_cell(cell, fov)

    if output_dir is not None:
        # Only save if stuff has been updated.
        if analyses or overwrite_analyses:
            fov.to_csv(cell_save_path)
        fov.to_json(os.path.join(output_dir, f"{fov.prefix}_imdata.json"))

    fov_metadata_dict = fov.get_metadata_dict()

    if deallocate_when_done:
        fov.deallocate()

    return well_idx, fov_metadata_dict


def _save_seg_during_analysis(
    segmentor: Union[DefaultCellposeSegmentor, ThreeChannelCellposeSegmentor],
    seg_output: SegmentationOutputGeneric,
    fov: FOV
):
    """Save the segmentation output and returns the FOV prefix for deallocation."""
    segmentor.save_seg_output(seg_output, segmentor.get_seg_path(fov))
    return fov.prefix


def segment_and_analyze_batch(
    segmentor: Union[DefaultCellposeSegmentor, ThreeChannelCellposeSegmentor],
    analyses: List[CellAnalysisMixin],
    dataloader: DataLoader[FOVTorchDataset],
    output_dir: str,
    analysis_workers: int = 8,
    seg_override: bool = False,
    analysis_override: bool = True
):
    # For compatibility with cuda and deep feature extraction.
    set_start_method("spawn", force=True)
    load_segmentor = CellposeLoadSegmentor(segmentor.save_compressed)
    load_segmentor.set_seg_dir(output_dir)
    io_pool_futures = set()
    analysis_pool_futures = set()

    # FOVs to be deallocated after analysis and saving is done.
    # This is done to prevent deallocation before it's pickled and sent to the
    # analysis processes.
    to_deallocate = {}

    total_fovs = len(dataloader.dataset)

    with ThreadPoolExecutor(max_workers=10) as io_pool:
        with ProcessPoolExecutor(max_workers=analysis_workers) as analysis_pool:
            progress_bar = tqdm(total=total_fovs, desc="FOVs")

            def deallocate_when_done(fov_prefix: str):
                to_deallocate[fov_prefix]["count"] -= 1
                if to_deallocate[fov_prefix]["count"] <= 0:
                    to_deallocate[fov_prefix]["fov"].deallocate()
                    del to_deallocate[fov_prefix]

            def analysis_completed(future):
                well_idx, fov_metadata_dict = future.result()

                # Add the FOV metadata to its parent well.
                # It's not automatically done because we use a mock well
                # in FOVTorchDataset, to reduce pickling.
                dataloader.dataset._wells[well_idx].add_fov_metadata_dict(fov_metadata_dict)

                progress_bar.update(1)

                fov_prefix = fov_metadata_dict["METADATA__Prefix"]
                deallocate_when_done(fov_prefix)

            for batch in iter(dataloader):
                # Some FOVs may have already been segmented.
                to_segment = []
                seg_outputs = []

                for fov, _ in batch:
                    seg_path = load_segmentor.get_seg_path(fov, update_fov=True)
                    process_count = 2
                    if not seg_override and os.path.exists(seg_path):
                        # This could benefit from parallel loading in the future.
                        try:
                            seg_out = load_segmentor.segment_fov(fov)
                            seg_outputs.append(seg_out)
                            process_count = 1
                        except (zipfile.BadZipFile, ValueError, OSError) as _:
                            get_paralogger().warning(
                                "Failed to load FOV segmentation. Possible corrupted file? %s",
                                seg_path
                            )
                            to_segment.append(fov)
                    else:
                        to_segment.append(fov)

                    to_deallocate[fov.prefix] = {
                        "count": process_count,
                        "fov": fov
                    }

                # TODO: use the bulk segmentation in the future.
                # Right now it leaks memory for some reason.
                for fov in to_segment:
                    seg_outputs.append(segmentor.segment_fov(fov))

                # To prevent running out of memory, wait for there to be less
                # than analysis_workers futures in the analysis pool.
                while len(analysis_pool_futures) >= analysis_workers:
                    done, analysis_pool_futures = wait(
                        analysis_pool_futures,
                        return_when=FIRST_COMPLETED
                    )
                    for future in done:
                        analysis_completed(future)

                # Free up memory of FOVs for IO tasks.
                done_io, _ = wait(
                    io_pool_futures,
                    timeout=0,  # Non-blocking check
                    return_when=FIRST_COMPLETED
                )
                for future in done_io:
                    deallocate_when_done(future.result())
                    io_pool_futures.remove(future)

                # Analysis(multiprocessed) needs to be run first.
                # Saving(multithreaded) deallocates the FOV,
                # which is pickled and sent to analysis processes.
                # Both saving and analysis needs to deallocate FOVs due to the copying.
                for (fov, data), seg_outs in zip(batch, seg_outputs):
                    well_idx = data["well_idx"]
                    # Run analysis.
                    future = analysis_pool.submit(
                        analyze_fov,
                        fov, analyses, seg_outs.mask_probabilities, well_idx,
                        output_dir, True, analysis_override
                    )
                    analysis_pool_futures.add(future)

                # Save seg information.
                for fov, seg_output in zip(to_segment, seg_outputs):
                    future = io_pool.submit(
                        _save_seg_during_analysis,
                        segmentor, seg_output, fov
                    )
                    io_pool_futures.add(future)

            # Wait for all futures to complete.
            for future in as_completed(io_pool_futures):
                deallocate_when_done(future.result())
            for future in as_completed(analysis_pool_futures):
                analysis_completed(future)


def run_illumcor(
    config: IlluminationCorrectionConfig,
    image_dir: str,
    output_dir: str,
    channels: Optional[List[str]],
    n_workers: int = 8
) -> str:
    """Run illumination correction on the images in the given directory.

    Note: illumcor won't run if the config has it disabled.

    Args:
        config: The configuration for the illumination correction.
        image_dir: The directory containing the images to be corrected.
        channels: The channels to be corrected.
        n_workers: The number of workers to use for the illumination correction.

    Returns:
        Path containing the images(corrected if illumcor runs).
    """
    illumcor_path = config.illumcor_path
    illumcor_model_path = config.illumcor_model_path
    if config.illumcor_path is None or config.illumcor_path == "default":
        illumcor_path = os.path.join(output_dir, "illumcor")
    os.makedirs(illumcor_path, exist_ok=True)

    if config.illumcor_model_path is None or config.illumcor_model_path == "default":
        illumcor_model_path = os.path.join(illumcor_path, "illumcor_funcs.npy")

    # Fit and save illumination correction
    illumcor = BaSiCPyWrapper(
        model_path=illumcor_model_path,
        input_path=image_dir,
        output_path=illumcor_path,
        channels=channels,
        n_workers=n_workers
    )

    if not config.use_illumcor:
        return image_dir

    logger = get_paralogger()

    # Fit to all channels; save corrected images to INTERMEDIATE_DIR; save illumcor functions to INTERMEDIATE_DIR
    if illumcor.is_loaded():
        logger.info("illumcor model loaded. Transforming all channels...")
        illumcor.transform_all()
    else:
        logger.info("illumcor model not loaded. Fitting to all channels...")
        illumcor.fit_transform_all()

    illumcor.save(os.path.join(illumcor_path, "illumcor_funcs.npy"))

    return illumcor_path


def run_quality_control(
    output_dir: str
):
    """Run quality control on the images in the given directory.

    Args:
        config: The configuration for the analysis.
        output_dir: The directory containing the output.
    """
    cell_csv_paths = glob.glob(os.path.join(output_dir, "*_cells.csv"))

    # Load all cell csvs, ignoring empty ones
    cell_csv_dfs = []
    for csv_path in cell_csv_paths:
        if csv_path.endswith("all_cells.csv") or csv_path.endswith("plate_cells.csv"):
            continue

        try:
            df = pd.read_csv(csv_path, low_memory=False)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
        cell_csv_dfs.append(df)

    if len(cell_csv_dfs) == 0:
        logger = get_paralogger()
        logger.warning("No cell csvs found during quality control.")
        return

    all_cells_df = pd.concat(cell_csv_dfs)
    all_cells_df.to_parquet(os.path.join(output_dir, "all_cells.parquet"), index=False)

    # Filter for numeric/nan columns, then drop nan rows for average stats
    numeric_cols = {}
    for col in all_cells_df.columns:
        try:
            numeric_cols[col] = pd.to_numeric(all_cells_df[col])
        except (ValueError, TypeError):
            pass
    numeric_cols["METADATA__FOV_Prefix"] = all_cells_df["METADATA__FOV_Prefix"]
    numeric_only = pd.DataFrame(numeric_cols)
    numeric_only.dropna(inplace=True)

    # Get cell count per FOV
    fov_cells = numeric_only.groupby("METADATA__FOV_Prefix").mean()

    COLUMN_ORDERING = [
        "METADATA__FOV_Prefix", "METADATA__Cell_Count", "METADATA__Cell_Count_Filtered",
        *fov_cells.columns
    ]

    # This saves the full count instead of just filtered ones.
    fov_cells["METADATA__Cell_Count"] = all_cells_df.groupby("METADATA__FOV_Prefix").size()
    fov_cells["METADATA__Cell_Count_Filtered"] = numeric_only.groupby("METADATA__FOV_Prefix").size()
    fov_cells.reset_index(inplace=True)
    fov_cells = fov_cells[COLUMN_ORDERING]

    fov_cells.to_parquet(os.path.join(output_dir, "plate_cells.parquet"), index=False)

    # Delete all CSVs
    for path in cell_csv_paths:
        os.remove(path)


def run_analysis(config: AnalysisPipelineConfig):
    """Main entry point for the analysis pipeline.
    Segments cells, and then preforms feature extraction.
    """

    warnings.filterwarnings("ignore", message=".*xFormers is available.*")
    logging.getLogger("torch.hub").setLevel(logging.ERROR)

    os.makedirs(config.output_dir, exist_ok=True)

    t_start = datetime.datetime.now()
    logger = get_paralogger()
    logger.handlers.clear()
    add_default_paralog_handlers(
        logger,
        save_path=os.path.join(config.output_dir, "pipeline.log")
    )

    if config.channels is None:
        config.channels = ["DAPI", "Cyan", "Cy3", "Cy5", "FITC"]
    channels = config.channels

    # Save a copy of the config.
    save_config(config, os.path.join(config.output_dir, "config.yaml"))

    image_path = run_illumcor(
        config.illumination_correction_config,
        config.image_dir,
        config.output_dir,
        channels,
        config.n_workers
    )

    plate = create_plate(
        config.plate_name,
        image_path,
        config.output_dir,
        config.plate_type,
        channels,
        config.save_analysis_mode == "overwrite"
    )

    logger.info(
        "Plate name %s, number of wells: %d, number of FOVs: %d",
        plate.name, len(plate.wells), sum([len(well.fovs) for well in plate.wells])
    )

    # load segmentor
    segmentor = create_segmentor(
        config.segmentation_config,
        config.output_dir,
    )

    # This is for pseudolabelling which passes in the
    # constructed analyses classes.
    analyses = config.analyses
    if analyses and isinstance(analyses[0], str):
        analyses = [
            feature_extractor()
            for feature_extractor in get_cell_analysis_classes(
                [vision, dfe],
                config.analyses
            )
        ]

    if logger.isEnabledFor(logging.INFO):
        analysis_names = [analysis.name for analysis in analyses]
        logger.info("Analyses: %s", ", ".join(analysis_names))

    wells = plate.wells[slice(*config.well_range)]
    # Autoload all channels as this is analysis.
    dataset = FOVTorchDataset(wells)
    # TODO: we need better FOV abstraction in the future.
    if config.plate_type == "chao_lab" and config.channels is not None:
        dataset._channels = list(config.channels)
    dataloader = DataLoader(
        dataset,
        batch_size=config.segmentation_config.batch_size,
        num_workers=config.segmentation_config.load_workers,
        shuffle=False,
        collate_fn=collate_fovs
    )

    # Segment and analyze wells
    segment_and_analyze_batch(
        segmentor,
        analyses,
        dataloader,
        config.output_dir,
        config.n_workers,
        config.seg_override,
        config.save_analysis_mode == "overwrite"
    )

    plate.to_json(os.path.join(config.output_dir, "plate.json"))

    t_end = datetime.datetime.now()
    logger.info(
        "Total time elapsed: %s. Started at %s and ended at %s.",
        t_end - t_start, t_start, t_end
    )

    if config.quality_control:
        logger.info("Quality control enabled. Aggregating cell statistics...")
        run_quality_control(config.output_dir)
