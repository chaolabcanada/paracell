from typing import List, Optional
import os
import glob
import sys
import inspect
import cProfile
import joblib
from joblib import Parallel, delayed
from tqdm import tqdm
import datetime
from dataclasses import dataclass
import logging
from omegaconf import OmegaConf
import typer

# temporary imports
import pandas as pd
import time

import paracell.paradata as paradata
import paracell.manager as manager
import paracell.paracell_io as pclio
import paracell.segmentation as segmentation
import paracell.improcess as improcess
from feature_extraction.analysis import get_cell_analysis_classes
from paracell.feature_extraction import dfe, crop, vision
from paracell.improcess import illumination

logging.root.setLevel(logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
app = typer.Typer(pretty_exceptions_enable=False)

@dataclass
class SegmentationConfig():
    seg_chans: int
    seg_model_path: str
    seg_mode: str
    seg_override: bool

@dataclass
class IlluminationCorrectionConfig():
    use_illumcor: bool
    illumcor_model_path: Optional[str]
    illumcor_path: Optional[str]

@dataclass
class ParacellConfig():
    plate_name: str
    image_dir: str
    output_dir: str
    channels: List[str]
    is_new_plate: bool
    start_with: int
    analyze_fovs: bool
    parallel: bool
    n_workers: int

    segmentation_config: SegmentationConfig
    illumination_correction_config: IlluminationCorrectionConfig


def run_analysis(plate_name: str, image_dir: str, output_dir: str, channels: Optional[List[str]] = None, is_new_plate: bool = True, start_with: int = 0, analyze_fovs: bool = True, parallel: bool = False, n_workers: int = 12, seg_chans: int = 2, seg_model_path: Optional[str] = "", seg_mode: str = True, seg_override: bool = False, use_illumcor: bool = True, illumcor_model_path: Optional[str] = None, illumcor_path: Optional[str] = None, qc: bool = False, analysis_prefixes: Optional[List[str]] = None):
    """Main function for running Paracell2 pipeline.

    Args:
        plate_name (str): Name of plate to be analyzed.
        image_dir (str): Directory containing images to be analyzed.
        output_dir (str): Output directory for saving analysis results.
        channels (List[str]): Channels to be analyzed.
        is_new_plate (bool): Whether to create a new plate from scratch.
        start_with (int): Well index to start analysis from (0 is the first well).
        analyze_fovs (bool): Whether to analyze FOVs. Will only perform illumcor/segmentation if False.
        parallel (bool): Whether to analyze FOVs in parallel.
        n_workers (int): Number of workers to use for parallel analysis.
        seg_chans (int): Number of channels to use for segmentation.
        seg_model_path (str): Path for segmentation model.
        seg_mode (str): Whether to perform segmentation in bulk or serially. ("bulk" or "serial")
        seg_override (bool): Whether to override existing segmentation files. If False, will use existing segmentation files.
        use_illumcor (bool): Whether to use illumination correction.
        illumcor_model_path (Optional[str]): Path for illumination correction model
        illumcor_path (Optional[str]): Path where intermediate outputs for illumination correction and segmentation will be saved.
        analysis_prefixes (Optional[List[str]]): List of the prefixes of the analyses to be performed.
    """
    t_start = datetime.datetime.now()

    if channels is None:
        channels = ["DAPI", "Cyan", "Cy3", "Cy5", "FITC"]

    if illumcor_path is None or illumcor_path == "default":
        illumcor_path = os.path.join(output_dir, "illumcor")
    os.makedirs(illumcor_path, exist_ok=True)

    if illumcor_model_path is None or illumcor_model_path == "default":
        illumcor_model_path = os.path.join(illumcor_path, "illumcor_funcs.npy")

    # Fit and save illumination correction
    illumcor = illumination.BaSiCPyWrapper(
        model_path=illumcor_model_path,
        input_path=image_dir,
        output_path=illumcor_path,
        channels=channels,
        n_workers=n_workers
    )
    
    if use_illumcor:
        # Fit to all channels; save corrected images to INTERMEDIATE_DIR; save illumcor functions to INTERMEDIATE_DIR
        if illumcor.is_loaded():
            print(f"illumcor model loaded. Transforming all channels...")
            illumcor.transform_all()
        else:
            print(f"illumcor model not loaded. Fitting to all channels...")
            illumcor.fit_transform_all()

        illumcor.save(os.path.join(illumcor_path, "illumcor_funcs.npy"))

        image_dir = illumcor_path

    # Create output_dir if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Load plate, either from scratch (dir) or from specified JSON file
    if is_new_plate:
        plate = manager.PlateFactory.from_dir(
            plate_name, image_dir, divider="--", pattern="*3D Decon*.tif"
        )
    else:
        plate = pclio.PlateDeserializer.from_json(os.path.join(output_dir, "plate.json"))
        
    plate.set_output_dir(output_dir)
    plate.to_json(os.path.join(output_dir, "plate.json")) # initial save

    # Print information about current plate
    print(f"Plate name: {plate.name}, number of wells: {len(plate.wells)}, number of FOVs: {sum([len(well.fovs) for well in plate.wells])}")

    # load segmentor
    if seg_chans == 3:
        segmentor = segmentation.ThreeChannelCellposeSegmentor(
            model_path=seg_model_path,
            seg_chan1="FITC",
            seg_chan2="Cyan",
            seg_chan3="DAPI",
            output_path=output_dir,
            override=seg_override
        )
    else:
        segmentor = segmentation.DefaultCellposeSegmentor(output_path=output_dir, override=seg_override)

    # Get the classes in vision and dfe for the prefixes, and instantiate them. 
    analyses = [feature_extractor() for feature_extractor in get_cell_analysis_classes([vision, dfe], analysis_prefixes)]

    print(f"[INFO] Current analyses to be used... {','.join([analysis.__repr__() for analysis in analyses])}")
    time.sleep(5)
    
    # Segment and analyze wells
    for i, well in enumerate(tqdm(plate.wells, desc="Wells")):
        well: paradata.Well
        if (i + 1) < start_with:
            print(f"Skipping well {well.name}...")
            continue

        all_fovs_segmented = True

        limit = min(len(well.fovs), 24)
        
        for fov in well.fovs[:limit]:
            if os.path.isfile(segmentor.get_seg_path(fov)):
                print(f"Segmentation file found for {fov.prefix}. Skipping...")
                continue
            else:
                all_fovs_segmented = False
                break
        
        if not all_fovs_segmented:
            if not segmentor.is_loaded():
                segmentor.initialize()
            
            # Segment FOVs serially; skip if segmentation file exists
            if seg_mode == "bulk":
                segmentor.bulk_segment_fovs(well.name, well.fovs, parent_path=image_dir)
            elif seg_mode == "serial":
                for fov in well.fovs:
                    if os.path.isfile(segmentor.get_seg_path(fov)):
                        print(f"Segmentation file found for {fov.prefix}. Skipping...")
                        continue
                    else:
                        fov.load_channels(
                            parent_path=image_dir,
                            divider="--3D Decon_",
                            suffixes=channels
                        )
                        masks, outlines = segmentor.get_seg_outputs(fov)
        
        if analyze_fovs:
            segmentor.deallocate() # no longer needed
            
            # Analyze FOV in parallel
            if parallel:
                fov_metadata_dicts = Parallel(n_jobs=n_workers, prefer="processes")(
                    delayed(manager.WellManager.analyze_fov)(well, fov, segmentor, analyses, image_dir, channels, output_dir, True)
                    for fov in well.fovs
                )

                for fov_metadata_dict in fov_metadata_dicts:
                    well.add_fov_metadata_dict(fov_metadata_dict)
            else:
                for fov in well.fovs:
                    curr_fov_metadata_dict = manager.WellManager.analyze_fov(well, fov, segmentor, analyses, image_dir, channels, output_dir, True)
                    well.add_fov_metadata_dict(curr_fov_metadata_dict)
    
    plate.to_json(os.path.join(output_dir, "plate.json"))

    t_end = datetime.datetime.now()
    print(f"Total time elapsed: {t_end - t_start}. Started at {t_start} and ended at {t_end}.")
    
    # If qc - aggregate all cell statistics and then delete all cells.csv files
    if qc:
        print("Aggregating all cell statistics...")
        cell_csv_paths = glob.glob(os.path.join(output_dir, "*_cells.csv"))
        cell_csv_dfs = [pd.read_csv(cell_csv_path) for cell_csv_path in cell_csv_paths]
        all_cells_df = pd.concat(cell_csv_dfs)
        all_cells_df.to_csv(os.path.join(output_dir, "all_cells.csv"), index=False)
        
        # groupby FOV; average and save
        fov_cells = all_cells_df.groupby("METADATA__FOV_PREFIX").mean()
        
        # Get cell count per FOV
        fov_cells["CELL_COUNT"] = all_cells_df.groupby("METADATA__FOV_PREFIX").size()
        
        fov_cells.to_csv(os.path.join(output_dir, "plate_cells.csv"), index=False)
        
        # Delete all CSVs
        for path in cell_csv_paths:
            os.remove(path)
        
    exit(0)

@app.command("clear")
def clear(config_path: str, illumcor: bool = False, seg: bool = False, outputs: bool = False):
    """Clear intermediate files generated during analysis.

    Args:
        config_path (str): Path for paracell2 configuration file.
    """
    
    
    # Load config file
    config = OmegaConf.load(config_path)
    
    illumcor_path = config.illumination_correction_config.illumcor_path
    illumcor_model_path = config.illumination_correction_config.illumcor_model_path
    output_dir = config.output_dir
    
    if illumcor_path is None or illumcor_path == "default":
        illumcor_path = os.path.join(output_dir, "illumcor")

    if illumcor_model_path is None or illumcor_model_path == "default":
        illumcor_model_path = os.path.join(illumcor_path, "illumcor_funcs.npy")
    
    illumcor_files = glob.glob(os.path.join(illumcor_path, "*"))
    seg_files = glob.glob(os.path.join(output_dir, "*.npy"))
    output_files = glob.glob(os.path.join(output_dir, "*.csv")) + glob.glob(os.path.join(output_dir, "*.json"))
    
    # Print statistics
    print(f"Number of illumination correction files to be deleted: {len(illumcor_files)}")
    print(f"All files: {len(output_files)}")
    print(f"Files to be deleted: {seg_files + output_files}")
    print(f"Sleeping for 10 seconds before deletion...")
    
    time.sleep(10)
    
    if illumcor:
        for fpath in illumcor_files:
            os.remove(fpath)
    
    if seg:
        for fpath in seg_files:
            os.remove(fpath)
    
    if outputs:
        for fpath in output_files:
            os.remove(fpath)


@app.command("run-no-config")
def analyze(plate_name: str, image_dir: str, output_dir: str, channels: List[str], is_new_plate: bool = True, start_with: int = 0, analyze_fovs: bool = True, parallel: bool = False, n_workers: int = 12, seg_chans: int = 2, seg_model_path: str = "", seg_mode: str = "bulk", seg_override: bool = False, use_illumcor: bool = True, illumcor_model_path: Optional[str] = None, illumcor_path: Optional[str] = None, qc: bool = False, analysis_prefixes: List[str] = None):
    run_analysis(
        plate_name=plate_name,
        image_dir=image_dir,
        output_dir=output_dir,
        channels=channels,
        is_new_plate=is_new_plate,
        start_with=start_with,
        analyze_fovs=analyze_fovs,
        parallel=parallel,
        n_workers=n_workers,
        seg_chans=seg_chans,
        seg_model_path=seg_model_path,
        seg_mode=seg_mode,
        seg_override=seg_override,
        use_illumcor=use_illumcor,
        illumcor_model_path=illumcor_model_path,
        illumcor_path=illumcor_path,
        qc=qc,
        analysis_prefixes=analysis_prefixes
    )

@app.command("run")
def analyze_from_config(config_path: str, qc: bool = False):
    """Run analysis using a config file.

    Args:
        config_path (str, optional): Path for paracell2 configuration file. Defaults to "/home/chao_lab/SynologyDrive/chaolab_HCS/paracell-sandbox/paracell2/config.yaml".
    """
    # Check if config file exists
    if not os.path.isfile(config_path):
        logger.critical(f"Config file {config_path} does not exist.")
        sys.exit(1)

    # Print config contents
    print(f"Using config file: {config_path}")
    with open(config_path, "r") as f:
        print(f.read())

    # Load config file
    config = OmegaConf.load(config_path)

    print(f"Type of config: {type(config)}")

    run_analysis(
        plate_name=config.plate_name,
        image_dir=config.image_dir,
        output_dir=config.output_dir,
        channels=config.channels,
        is_new_plate=config.is_new_plate,
        start_with=config.start_with,
        analyze_fovs=config.analyze_fovs,
        parallel=config.parallel,
        n_workers=config.n_workers,
        seg_chans=config.segmentation_config.seg_chans,
        seg_model_path=config.segmentation_config.seg_model_path,
        seg_mode=config.segmentation_config.seg_mode,
        seg_override=config.segmentation_config.seg_override,
        use_illumcor=config.illumination_correction_config.use_illumcor,
        illumcor_model_path=config.illumination_correction_config.illumcor_model_path,
        illumcor_path=config.illumination_correction_config.illumcor_path,
        qc=qc,
        analysis_prefixes=config.analysis_prefixes
    )

if __name__ == "__main__":
    app()
    # cProfile.run("app()", sort="cumtime")
