"""
File that runs the Paracell feature extraction and then pseudolabelling.
"""

import os

from paracell.config import AnalysisPipelineConfig
from paracell.paralog import get_paralogger
from paracell.pipeline import run_analysis
from paracell.pseudolabel import fprocess, pseudolabel
from paracell.pseudolabel.config import PseudolabelConfig
from paracell.pseudolabel.pseudolabel_fe import PseudolabelIntensityAnalysis


def run_paracell_analysis(config: PseudolabelConfig):
    analyses = [PseudolabelIntensityAnalysis()]

    for run in config.runs:
        pipeline_config = AnalysisPipelineConfig(
            plate_name=run.plate_name,
            plate_type="chao_lab",
            image_dir=run.raw_image_path,
            output_dir=run.base_path,
            channels=config.channels,
            save_analysis_mode="overwrite",
            seg_override=False,
            quality_control=False,
            well_range=[None, None],
            n_workers=config.n_workers,
            analyses=analyses,
            illumination_correction_config=run.illumination_correction_config,
            segmentation_config=config.segmentation_config,
        )

        run_analysis(pipeline_config)


def run_preprocess(config: PseudolabelConfig) -> None:
    # Run all preprocessing steps prior to model training
    # - Illumination correction
    # - Threshold calculation
    # - Pseudolabelling
    # - Flow computation
    # - Saving pseudolabels and flows to _seg.npy files
    # - Train-test-holdout split

    ### BEGIN PREPROCESSING SCRIPT ###

    for run in config.runs:
        curr_merge_path = os.path.join(run.base_path, "merged")

        # create dir if it doesn't exist
        os.makedirs(curr_merge_path, exist_ok=True)

        thresh = pseudolabel.calculate_threshold(
            target_plate_dir=run.base_path,
            raw_img_dir=run.raw_image_path,
            target_wells=run.no_gfp_wells,
            target_var="PSEUDOLABEL__Cyan_Sub_Mean_Intensity",
            cutoff=config.no_gfp_threshold,
        )

        logger = get_paralogger()
        logger.info(f"Pseudolabel threshold: {thresh}")

        # Generate GFP+ pseudolabels based on threshold
        pseudolabel.pseudolabel_gfp_plus(
            target_plate_dir=run.base_path,
            output_path=run.base_path,
            fitc_average_threshold=thresh,
            n_jobs=config.n_workers,
            save_gui_data=config.file_processing.save_gui_data,
            save_cl_flows=config.file_processing.save_cl_flows,
        )

        # Merge raw images into 3-channel RGB images for training / evaluation
        fprocess.merge_images_from_suffixes(
            raw_image_dir=run.raw_image_path,
            red_suffix=config.file_processing.red_suffix,
            green_suffix=config.file_processing.green_suffix,
            blue_suffix=config.file_processing.blue_suffix,
            output_dir=curr_merge_path,
        )

        # Train-test-holdout split - move files to train/test/holdout directories
        fprocess.train_test_holdout_split(
            parent_dir=run.base_path,
            merged_img_dir=curr_merge_path,
            train_split=config.file_processing.train_split,
            test_split=config.file_processing.test_split,
            holdout_split=config.file_processing.holdout_split,
        )

    # Remove merged directory after moving files to train/test/holdout directories
    # os.rmdir(config.file_processing.merge_path)

    ### END PREPROCESSING ###


def run_pseudolabel_pipeline(config: PseudolabelConfig):
    """Main entry point for the pseudolabelling pipeline."""
    # Run feature extraction and segmentation.
    run_paracell_analysis(config)

    # Run pseudolabelling.
    run_preprocess(config)
