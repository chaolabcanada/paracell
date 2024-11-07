from cgi import test
from enum import auto
import typer
from omegaconf import OmegaConf
from dataclasses import dataclass
from tqdm import tqdm
from joblib import Parallel, delayed

# import from same module directory
from typing import Optional, Union, List
import pseudolabel
import trainer
import fprocess
import evaluator
import os
from datetime import datetime
import torch
import glob
import logging
from cellpose import train, io, models
import json
from paracell.improcess import illumination
from paracell.manager import PlateFactory, WellManager
from paracell.paradata import Well
import paracell.segmentation as segmentation

io.logger_setup()
logger = logging.getLogger(train.__name__)
logger.setLevel(logging.DEBUG)
app = typer.Typer(pretty_exceptions_enable=False)


@dataclass
class PseudolabelConfig:
    seg_chan1: str
    seg_chan2: str
    no_gfp_wells: List[str]


@dataclass
class FileProcessingConfig:
    red_suffix: str
    green_suffix: str
    blue_suffix: str
    train_split: float
    test_split: float
    holdout_split: float


@dataclass
class CellposeConfig:
    channels_mode: int  # MODE 0: 3 channel training (channels=None); MODE 1: 2 channel training; MODE 2: 3 channel training (EXPERIMENTAL)
    model_name: str
    n_epochs: int
    min_train_masks: int
    diam_mean: int

    # paths
    model_save_path: str
    train_dirs: List[str]
    test_dirs: List[str]
    auto_detect_dirs: bool


@dataclass
class Config:
    raw_images_paths: List[str] # where the raw images are stored (input)
    base_paths: List[str] # where the merged images and seg files are stored (paracell outputs)

    # NOTE: raw_images_paths and base_paths should be the same length and matching in order (indices are corresponding)

    tensorboard_dir: str
    cellpose: CellposeConfig
    fileprocessing: FileProcessingConfig
    pseudolabel: PseudolabelConfig
    n_jobs: int

def _run_paracell(config: Config) -> None: 
    """
    Runs paracell to segment all cells, using cellpose's segmentor.
    """

    channels = config.channels
    n_workers = config.n_jobs

    for base_path, raw_images_path, use_illumcor, plate_name in zip(config.base_paths, config.raw_images_paths, config.use_illumcor, config.plate_names):
        os.makedirs(base_path, exist_ok=True)

        # TODO: allow custom illumcor paths
        illumcor_path = os.path.join(base_path, "illumcor")
        os.makedirs(illumcor_path, exist_ok=True)
        illumcor_model_path = os.path.join(illumcor_path, "illumcor_funcs.npy")

        # Apply illumcor if needed.
        illumcor = illumination.BaSiCPyWrapper(
            model_path=illumcor_model_path,
            input_path=raw_images_path,
            output_path=illumcor_path,
            channels=channels,
            n_workers=n_workers
        )

        if use_illumcor:
            if illumcor.is_loaded():
                print("illumcor model loaded. Transforming all channels...")
                illumcor.transform_all()
            else:
                print("illumcor model not loaded. Fitting to all channels...")
                illumcor.fit_transform_all()

            illumcor.save(os.path.join(illumcor_path, "illumcor_funcs.npy"))

        # Load the plate
        plate = PlateFactory.from_dir(
            plate_name, raw_images_path, divider="--", pattern="*3D Decon*.tif"
        )
        plate.set_output_dir(base_path)
        plate.to_json(os.path.join(base_path, "plate.json"))

        # TODO: add the paracell segmentor configs.
        segmentor = segmentation.DefaultCellposeSegmentor(output_path=base_path, override=False)

        for well in tqdm(plate.wells, desc="Wells"):
            well: Well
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
                
                segmentor.bulk_segment_fovs(well.name, well.fovs, parent_path=raw_images_path)

            segmentor.deallocate() # no longer needed
            fov_metadata_dicts = Parallel(n_jobs=n_workers, prefer="processes")(
                delayed(WellManager.analyze_fov)(well, fov, segmentor, [], raw_images_path, channels, base_path, True)
                for fov in well.fovs
            )

            for fov_metadata_dict in fov_metadata_dicts:
                well.add_fov_metadata_dict(fov_metadata_dict)


def _preprocess(config: Config) -> None:
    # Run all preprocessing steps prior to model training
    # - Illumination correction
    # - Threshold calculation
    # - Pseudolabelling
    # - Flow computation
    # - Saving pseudolabels and flows to _seg.npy files
    # - Train-test-holdout split

    ### BEGIN PREPROCESSING SCRIPT ###

    print(f"The current base paths being preprocessed are: {[base_path for base_path in config.base_paths]}")

    # Check to see if base_path, raw_images_path, and no_gfp_well are all lists of the same length
    if not len(config.base_paths) == len(config.raw_images_paths) == len(config.pseudolabel.no_gfp_wells):
        raise ValueError("base_paths, raw_images_paths, and no_gfp_wells must all be the same length.")

    for curr_base_path, curr_raw_images_path, curr_no_gfp_well in zip(config.base_paths, config.raw_images_paths, config.pseudolabel.no_gfp_wells):
        curr_merge_path = os.path.join(curr_base_path, "merged")

        # create dir if it doesn't exist
        os.makedirs(curr_merge_path, exist_ok=True)

        thresh = pseudolabel.calculate_threshold(
            target_plate_dir=curr_base_path,
            target_well=curr_no_gfp_well,
            target_var="FITC_mean_intensity",
            cutoff=0.95,
        )

        # Generate GFP+ pseudolabels based on threshold
        pseudolabel.pseudolabel_gfp_plus(
            seg_chan1=config.pseudolabel.seg_chan1,
            seg_chan2=config.pseudolabel.seg_chan2,
            target_plate_dir=curr_base_path,
            output_path=curr_base_path,
            fitc_average_threshold=thresh,
            n_jobs=config.n_jobs,
        )

        # Merge raw images into 3-channel RGB images for training / evaluation
        fprocess.merge_images_from_suffixes(
            raw_image_dir=curr_raw_images_path,
            red_suffix=config.fileprocessing.red_suffix,
            green_suffix=config.fileprocessing.green_suffix,
            blue_suffix=config.fileprocessing.blue_suffix,
            output_dir=curr_merge_path,
        )

        # Train-test-holdout split - move files to train/test/holdout directories
        fprocess.train_test_holdout_split(
            parent_dir=curr_base_path,
            merged_img_dir=curr_merge_path,
            train_split=config.fileprocessing.train_split,
            test_split=config.fileprocessing.test_split,
            holdout_split=config.fileprocessing.holdout_split,
        )

    # Remove merged directory after moving files to train/test/holdout directories
    # os.rmdir(config.fileprocessing.merge_path)

    ### END PREPROCESSING ###


def _train_model(config: Config) -> None:
    ### BEGIN CELLPOSE TRAINING SCRIPT ###
    # Infer cellpose settings from config - channel settings and model name
    curr_time = datetime.now().strftime("%d_%m_%Y-%H-%M-%S")
    curr_model_name = f"{config.cellpose.model_name}_{curr_time}"
    curr_chan_raw = config.cellpose.channels_mode

    if curr_chan_raw == 0:
        # ALWAYS RECOMMENDED - OTHERS ARE DEPRECATED
        curr_channels = None
        curr_nchan = 3
    elif curr_chan_raw == 1:
        curr_channels = [2, 1]
        curr_nchan = 2
    else:
        curr_channels = [0, 1, 2]
        curr_nchan = 3

    # Setup logger and tensorboard writer
    train_messages = []
    writer = torch.utils.tensorboard.SummaryWriter(
        log_dir=os.path.join(config.tensorboard_dir, curr_model_name)
    )
    handler = trainer.TrainsegLogHandler(train_messages, writer)
    logger.addHandler(handler)
    curr_filter = trainer.TrainsegLogFilter()
    logger.addFilter(curr_filter)

    # Get train and test files
    train_files = []
    train_labels_files = []
    test_files = []
    test_labels_files = []

    if config.cellpose.auto_detect_dirs:
        # Autodetect train and test directories
        train_dirs = []
        test_dirs = []

        for base_path in config.base_paths:
            # check if train and test directories exist
            if os.path.exists(os.path.join(base_path, "train")):
                train_dirs.append(os.path.join(base_path, "train"))
            else:
                raise ValueError(f"Train directory does not exist in {base_path}. Check if you ran preprocessing first.")
            
            if os.path.exists(os.path.join(base_path, "test")):
                test_dirs.append(os.path.join(base_path, "test"))
            else:
                raise ValueError(f"Test directory does not exist in {base_path}. Check if you ran preprocessing first.")

        print(f"Autodetected train directories: {train_dirs}")
        print(f"Autodetected test directories: {test_dirs}")
    else:
        train_dirs = config.cellpose.train_dirs
        test_dirs = config.cellpose.test_dirs

    # Get matching image-label pairs for training and testing in all directories
    for curr_train_dir, curr_test_dir in zip(train_dirs, test_dirs):
        curr_train_files, curr_train_labels_files = fprocess.get_image_label_pairs(
            curr_train_dir
        )
        curr_test_files, curr_test_labels_files = fprocess.get_image_label_pairs(
            curr_test_dir
        )

        # Append to main lists
        train_files.extend(curr_train_files)
        train_labels_files.extend(curr_train_labels_files)
        test_files.extend(curr_test_files)
        test_labels_files.extend(curr_test_labels_files)

    print(
        f"TRAIN FILES: {len(train_files)}, TRAIN LABELS: {len(train_labels_files)}, TEST FILES: {len(test_files)}, TEST LABELS: {len(test_labels_files)}"
    )

    # train cellpose model
    model = models.CellposeModel(
        model_type=None, gpu=True, nchan=curr_nchan, diam_mean=config.cellpose.diam_mean
    )  # normally, model_type = 'cyto3'

    train_path, X, y, lbl = train.train_seg(
        model.net,
        min_train_masks=config.cellpose.min_train_masks,
        train_files=train_files,
        train_labels_files=train_labels_files,
        test_files=test_files,
        test_labels_files=test_labels_files,
        channels=curr_channels,
        channel_axis=-1,
        batch_size=16,
        normalize=True,
        weight_decay=1e-4,
        SGD=True,
        learning_rate=0.1,
        n_epochs=config.cellpose.n_epochs,
        save_every=5,
        save_path=config.cellpose.model_save_path,
        model_name=curr_model_name,
        nchan=curr_nchan,
    )


### BEGIN CLI SCRIPTS ###
@app.command("preprocess")
def preprocess_from_config(config_path: str):
    # Wrapper for _preprocess
    # In reality, all _ classes should be in another module
    # Only Typer commands should be in the main folder for clarity

    # Load OmegaConf from file
    config: Config = OmegaConf.load(config_path)

    _preprocess(config)

# TODO: Change to fit Cellpose nomenclature (train -> holdout)
@app.command("evaluate")
def evaluate(model_path: str, test_dir: str, channels: int = 0, diam_mean: int = 100, iou: float = 0.5):
    # Call _evaluate with all config params here
    image_stats, image_stats_summary = evaluator._evaluate(
        model_path=model_path,
        test_directory=test_dir,
        cellpose_channels=channels,
        model_diameter=diam_mean,
        iou_threshold=iou
    )

    image_stats: dict
    image_stats_summary: dict

    print(image_stats)
    print(image_stats_summary)

    # Save image_stats and image_stats_summary to JSON
    with open(os.path.join(os.path.dirname(model_path), "image_stats.json"), "w") as f:
        json.dump(image_stats, f)
    
    with open(os.path.join(os.path.dirname(model_path), "image_stats_summary.json"), "w") as f:
        json.dump(image_stats_summary, f)


@app.command("clean")
def clean(config_path: str):
    """Clean up all processed files based on config

    Args:
        config_path (str): Path to config file
    """
    # Load OmegaConf from file
    config: Config = OmegaConf.load(config_path)

    for curr_base_path in config.base_paths:
        # Remove all filtered files in main directory
        filtered_files = sorted(
            glob.glob(os.path.join(curr_base_path, "*_filtered_seg.npy"))
        )
        print(
            f"Cleaning {dir}... removing all files with _filtered_seg.npy ({len(filtered_files)})."
        )

        subdirs = ["train", "test", "holdout"]

        for subdir in subdirs:
            # check if subdir exists
            curr_dir = os.path.join(curr_base_path, subdir)

            if not os.path.exists(curr_dir):
                print(f"Skipping {curr_dir} - does not exist.")
                continue

            dir_files = sorted(glob.glob(os.path.join(curr_base_path, subdir, "*")))

            print(f"Cleaning {curr_dir}... removing all files ({len(dir_files)}).")

            # Remove all files in dir
            for f in dir_files:
                os.remove(f)

            # Remove dir
            os.rmdir(curr_dir)


@app.command("train")
def train_model_from_config(config_path: str):
    # Load OmegaConf from file
    config: Config = OmegaConf.load(config_path)

    # Call _train_model with all config params here
    _train_model(config)


@app.command("run")
def run_pipeline(config_path: str):
    # Run the entire pipeline from preprocessing to model training
    # Load OmegaConf from file
    config: Config = OmegaConf.load(config_path)

    run_options = [
        ("run_paracell", _run_paracell),
        ("run_preprocess", _preprocess),
        ("run_train", _train_model)
    ]
    print(config)
    
    for option_name, fn in run_options:
        if config[option_name]:
            fn(config)


if __name__ == "__main__":
    app()
