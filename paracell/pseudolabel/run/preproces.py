
import os
from paracell.three_channel_training.config import Config
from paracell.three_channel_training import pseudolabel, fprocess
from paracell.paralog import get_paralogger

def run_preprocess(config: Config) -> None:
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
            cutoff=config.pseudolabel.no_gfp_threshold,
        )

        logger = get_paralogger()
        logger.info(f"Pseudolabel threshold: {thresh}")

        # Generate GFP+ pseudolabels based on threshold
        pseudolabel.pseudolabel_gfp_plus(
            target_plate_dir=run.base_path,
            output_path=run.base_path,
            fitc_average_threshold=thresh,
            n_jobs=config.n_jobs,
            save_gui_data=config.pseudolabel.save_gui_data,
            save_cl_flows=config.pseudolabel.save_cl_flows,
        )

        # Merge raw images into 3-channel RGB images for training / evaluation
        fprocess.merge_images_from_suffixes(
            raw_image_dir=run.raw_image_path,
            red_suffix=config.fileprocessing.red_suffix,
            green_suffix=config.fileprocessing.green_suffix,
            blue_suffix=config.fileprocessing.blue_suffix,
            output_dir=curr_merge_path,
        )

        # Train-test-holdout split - move files to train/test/holdout directories
        fprocess.train_test_holdout_split(
            parent_dir=run.base_path,
            merged_img_dir=curr_merge_path,
            train_split=config.fileprocessing.train_split,
            test_split=config.fileprocessing.test_split,
            holdout_split=config.fileprocessing.holdout_split,
        )

    # Remove merged directory after moving files to train/test/holdout directories
    # os.rmdir(config.fileprocessing.merge_path)

    ### END PREPROCESSING ###

