from typing import Tuple, List, Union
import glob
import os
import random
import math
import cv2
from datetime import datetime
from joblib import Parallel, delayed


# 1. IMAGE MERGING FUNCTIONS
def merge_and_export_image(red: str, green: str, blue: str, output_folder: str):
    """Merge three images and export to output folder. Single image processing function.

    Args:
        red (str): Path to red channel image.
        green (str): Path to green channel image.
        blue (str): Path to blue channel image.
        output_folder (str): Path to output folder.
    """
    red_im = cv2.imread(red, cv2.IMREAD_UNCHANGED)
    green_im = cv2.imread(green, cv2.IMREAD_UNCHANGED)
    blue_im = cv2.imread(blue, cv2.IMREAD_UNCHANGED)

    im = cv2.merge([blue_im, green_im, red_im])

    # creates a channel-agnostic output name
    target_name = os.path.basename(red).split("--3D Decon_")[0] + ".tif"

    cv2.imwrite(os.path.join(output_folder, target_name), im)

    print(
        "Exported", os.path.join(output_folder, os.path.basename(red)), datetime.now()
    )

    del im, red_im, green_im, blue_im


def merge_images_from_suffixes(
    raw_image_dir: str,
    red_suffix: str,
    green_suffix: str,
    blue_suffix: str,
    output_dir: str,
    n_jobs: int = 16,
):
    """Merge three sets of images and export to output folder. Single image processing function.

    Args:
        raw_image_dir (str): Path to raw image directory.
        red_suffix (str): Suffix for red channel images.
        green_suffix (str): Suffix for green channel images.
        blue_suffix (str): Suffix for blue channel images.
        output_dir (str): Path to output folder.
    """
    red_images = sorted(glob.glob(os.path.join(raw_image_dir, f"*{red_suffix}*")))
    green_images = sorted(glob.glob(os.path.join(raw_image_dir, f"*{green_suffix}*")))
    blue_images = sorted(glob.glob(os.path.join(raw_image_dir, f"*{blue_suffix}*")))

    # assert that the number of images in each channel is the same
    if not len(red_images) == len(green_images) == len(blue_images):
        raise ValueError("Number of images in each channel must be the same.")

    Parallel(n_jobs=n_jobs)(
        delayed(merge_and_export_image)(red, green, blue, output_dir)
        for red, green, blue in zip(red_images, green_images, blue_images)
    )


def merge_images_from_dirs(
    red_dir: str, green_dir: str, blue_dir: str, output_dir: str, n_jobs: int = 16
):
    """Merge three sets of images and export to output folder. Parallelized image processing function.

    Args:
        red_dir (str): Path to red channel images.
        green_dir (str): Path to green channel images.
        blue_dir (str): Path to blue channel images.
        output_dir (str): Path to output folder.
        n_jobs (int, optional): Number of parallel jobs to run. Defaults to 16
    """
    red_images = sorted(glob.glob(os.path.join(red_dir, "*.tif")))
    green_images = sorted(glob.glob(os.path.join(green_dir, "*.tif")))
    blue_images = sorted(glob.glob(os.path.join(blue_dir, "*.tif")))

    # assert that the number of images in each channel is the same
    if not len(red_images) == len(green_images) == len(blue_images):
        raise ValueError("Number of images in each channel must be the same.")

    Parallel(n_jobs=n_jobs)(
        delayed(merge_and_export_image)(red, green, blue, output_dir)
        for red, green, blue in zip(red_images, green_images, blue_images)
    )


def rename_remove_save(fpath: str, to_remove: str) -> None:
    target_fpath = fpath.replace(to_remove, "")

    os.rename(fpath, target_fpath)

    print(f"Renamed {fpath} to {target_fpath}")


# 2. TRAIN-TEST-HOLDOUT SPLIT FUNCTIONS
def get_fov_prefix(fpath):
    """Get FOV prefix - either from _seg.npy or .tif file.

    Args:
        fpath (str): Path to the file.

    Returns:
        str: Get the FOV prefix to compare.
    """
    basename = os.path.splitext(os.path.basename(fpath))[0]

    basename = basename.replace("_filtered_seg", "")

    basename = basename.replace("_seg", "")

    if "3D Decon" in basename:
        basename = basename.split("--3D Decon")[0]

    return basename


def get_image_label_pairs(
    dir: str, filtered: bool = False
) -> Tuple[List[str], List[str]]:
    """Get image-label pairs from a directory.

    Args:
        dir (str): Directory containing images and labels.

    Returns:
        Tuple[List[str], List[str]]: List of image paths, list of label paths.
    """
    # Get all images and labels
    files = glob.glob(os.path.join(dir, "*.tif"))

    if not filtered:
        labels_files = glob.glob(os.path.join(dir, "*_seg.npy")) + glob.glob(os.path.join(dir, "*_seg.npz"))
    else:
        labels_files = glob.glob(os.path.join(dir, "*_filtered_seg.npy")) + glob.glob(os.path.join(dir, "*_filtered_seg.npz"))

    # Get ones with matching prefixes (FOV-specific)
    prefixes_with_files = [
        get_fov_prefix(fpath) for fpath in files if "flow" not in fpath
    ]
    prefixes_with_labels = [
        get_fov_prefix(fpath) for fpath in labels_files if "flow" not in fpath
    ]

    # Get ones with both images and labels
    has_both = sorted(set(prefixes_with_files).intersection(set(prefixes_with_labels)))

    # Filter out files without labels
    filtered_files = sorted([f for f in files if get_fov_prefix(f) in has_both])
    filtered_labels = sorted([f for f in labels_files if get_fov_prefix(f) in has_both])

    return filtered_files, filtered_labels


def train_test_holdout_split(
    parent_dir: str,
    merged_img_dir: str,
    train_split: float,
    test_split: float,
    holdout_split: float,
):
    # move all _filtered_seg.npy from main directory to merged_img_dir
    seg_files = glob.glob(os.path.join(parent_dir, "*_filtered_seg.npy")) + glob.glob(os.path.join(parent_dir, "*_filtered_seg.npz"))

    for seg_file in seg_files:
        os.rename(seg_file, os.path.join(merged_img_dir, os.path.basename(seg_file)))

    # get all images in merged_img_dir
    input_images, seg_masks = get_image_label_pairs(merged_img_dir, filtered=True)

    # assert that the number of images and segmentation files are the same
    if not len(input_images) == len(seg_masks):
        raise ValueError("Number of images and segmentation files must be the same.")

    # create train, test, holdout directories
    os.makedirs(os.path.join(parent_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(parent_dir, "test"), exist_ok=True)
    os.makedirs(os.path.join(parent_dir, "holdout"), exist_ok=True)

    if input_images:
        # obtain indices and apply random shuffle
        possible_indices = list(range(len(input_images)))

        # shuffle indices
        shuffled_indices = random.sample(possible_indices, len(possible_indices))
        # split indices (get integers) from train-test-holdout split
        train_split = math.floor(len(shuffled_indices) * train_split)
        test_split = math.floor(len(shuffled_indices) * test_split)
        holdout_split = math.floor(len(shuffled_indices) * holdout_split)

        # ensure that they add up to the total length
        print(
            f"train: {train_split}, test: {test_split}, holdout: {holdout_split}, Total: {train_split + test_split + holdout_split}"
        )

        # get train-test-holdout indices
        train_indices = shuffled_indices[:train_split]
        test_indices = shuffled_indices[train_split : train_split + test_split]
        holdout_indices = shuffled_indices[train_split + test_split :]  # gets remainder

        # ensure that dataset length is consistent
        print(
            f"Sum: {len(train_indices) + len(test_indices) + len(holdout_indices)}; Train: {len(train_indices)}, Val: {len(test_indices)}, Test: {len(holdout_indices)}"
        )

    # rename images and segmentation files to move to train, test, holdout directories; and apply correct naming conventions for cellpose input
    # Add each image to the respective directory
    index_set = {
        "train": train_indices,
        "test": test_indices,
        "holdout": holdout_indices,
    }

    for subdir, idx_list in index_set.items():
        for idx in idx_list:
            image_path = input_images[idx]

            target_image_path = os.path.join(
                parent_dir, subdir, os.path.basename(image_path)
            )

            seg_mask_path = seg_masks[idx]

            # The y or z at the end isn't included so it supports _seg.npy and _seg.npz.
            target_seg_basename = os.path.basename(seg_mask_path).replace(
                "_filtered_seg.np", "_seg.np"
            )

            target_seg_path = os.path.join(parent_dir, subdir, target_seg_basename)

            # Check that paths are properly constructed
            if "_seg.npy" not in target_seg_path and "_seg.npz" not in target_seg_path:
                raise ValueError("Segmentation mask path is not properly constructed.")
            elif ".tif" not in target_image_path:
                raise ValueError("Image path is not properly constructed.")

            # move both files to the respective directory + rename accordingly
            os.rename(image_path, target_image_path)
            os.rename(seg_mask_path, target_seg_path)

            print(
                f"Moved {image_path} to {subdir} directory. Renamed to {os.path.basename(image_path)}. Moved {seg_mask_path} to {target_seg_path}."
            )
