import glob
import os
from typing import Dict, List, Tuple

from paracell.pseudolabel import fprocess

# Use: Merge multiple Paracell outputs into a single directory
# Used for training Cellpose segmentation model.

# Requires (for each plate):
# - Path to Paracell outputs
# - Path to Image files

plate_paths = [
    {"plate_name": "e", "img_path": "path/to/img", "seg_path": "path/to/seg"},
    {},
    {},
]


def get_image_label_pairs(
    image_dir: str, label_dir: str, filtered: bool = False
) -> Tuple[List[str], List[str]]:
    """Get image-label pairs from a directory.

    Args:
        dir (str): Directory containing images and labels.

    Returns:
        Tuple[List[str], List[str]]: List of image paths, list of label paths.
    """
    # Get all images and labels
    image_files = glob.glob(os.path.join(image_dir, "*.tif"))
    labels_files = glob.glob(os.path.join(label_dir, "*_seg.npy")) + glob.glob(
        os.path.join(label_dir, "*_seg.npy")
    )

    # Get ones with matching prefixes (FOV-specific)
    prefixes_with_files = [
        fprocess.get_fov_prefix(fpath) for fpath in image_files if "flow" not in fpath
    ]
    prefixes_with_labels = [
        fprocess.get_fov_prefix(fpath) for fpath in labels_files if "flow" not in fpath
    ]

    # Get ones with both images and labels
    has_both = sorted(set(prefixes_with_files).intersection(set(prefixes_with_labels)))

    # Filter out files without labels
    filtered_files = sorted([f for f in image_files if fprocess.get_fov_prefix(f) in has_both])
    filtered_labels = sorted([f for f in labels_files if fprocess.get_fov_prefix(f) in has_both])

    return filtered_files, filtered_labels


def merge_plates(
    plate_dirs: List[Dict[str, str]], output_img_dir: str, output_seg_dir: str
) -> None:
    """
    Merge all plates in parent_dirs into a single output_dir.

    Args:
        plate_dirs: List of dictionaries containing image and segmentation paths.
        output_dir: Output directory to save the merged plates.
    """

    for plate_dir in plate_dirs:
        plate_prefix = plate_dir["plate_name"]

        # Get all images, rename (with added prefix) and move to output_img_dir
        image_dir_files = glob.glob(os.path.join(plate_dir["img_path"], "*"))

        for img_file in image_dir_files:
            basename = os.path.basename(img_file)
            new_basename = f"{plate_prefix}_{basename}"
            os.rename(img_file, os.path.join(output_img_dir, new_basename))

        # Get all segmentations, rename (with added prefix) and move to output_seg_dir
        seg_dir_files = glob.glob(os.path.join(plate_dir["seg_path"], "*"))

        for seg_file in seg_dir_files:
            basename = os.path.basename(seg_file)
            new_basename = f"{plate_prefix}_{basename}"
            os.rename(seg_file, os.path.join(output_seg_dir, new_basename))

    print(f"Merged plates to {output_img_dir} and {output_seg_dir}.")


def merge_plate_from_configs(config_paths: List[str]):
    pass
