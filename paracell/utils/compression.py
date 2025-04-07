import os
import numpy as np
from paracell.paralog import get_paralogger
from paracell.segmentation.segmentors import DefaultCellposeSegmentor, CellposeSegmentationOutput
from paracell.segmentation.utils import get_cell_probabilities


def compress_seg_npy(seg_path: str, save_path: str):
    """Converts a seg.npy into a compressed seg.npz.

    Note: Flows will NOT be saved! The only properties
    kept from the previous seg file are masks, outlines,
    and mask_probabilities (or calculated from flows).

    Args:
        seg_path (str): Path to the seg.npy file.
        save_path (str): Path to save the compressed seg.npz file.
    """

    save_segmentor = DefaultCellposeSegmentor(save_flows=False, save_compressed=True)
    dat = np.load(seg_path, allow_pickle=True).item()

    flows = dat.get("flows", None)
    masks = dat.get("masks", None)
    outlines = dat.get("outlines", None)
    mask_probabilities = dat.get("mask_probabilities", None)

    # Convert cell probs to [0, 1]
    if mask_probabilities is None and flows is not None:
        cellprob = flows[1][0]
        if cellprob.dtype != np.uint8:
            raise ValueError("Cell probability is not uint8.")
        cellprob = cellprob.astype(np.float32) / 255
        mask_probabilities = get_cell_probabilities(masks, cellprob)
    elif mask_probabilities is None:
        get_paralogger().warning("No mask_probabilities found but no flows to calculate it from.")

    seg_output = CellposeSegmentationOutput(masks, outlines, None, mask_probabilities)
    save_segmentor.save_seg_output(seg_output, save_path)


def compress_directory(seg_dir: str):
    """Compresses all seg.npy files in a directory into
    compressed seg.npz files.
    
    Exisiting seg.npz will not be overwritten.
    seg.npy will not be deleted after compression.
    Conversion is done with `compress_seg_npy`.

    Args:
        seg_dir (str): Path to the directory containing the seg.npy files.
    """
    files = os.listdir(seg_dir)
    seg_files = [
        os.path.join(seg_dir, f) for f in files
        if f.endswith("_seg.npy")
    ]
    seg_files = sorted(seg_files)
    for seg_path in seg_files:
        save_path = os.path.join(seg_dir, seg_path.replace("_seg.npy", "_seg.npz"))
        try:
            if not os.path.exists(save_path):
                compress_seg_npy(seg_path, save_path)
        except Exception as e:
            get_paralogger().error(f"Error compressing {seg_path}: {e}")
