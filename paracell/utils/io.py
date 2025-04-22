import numpy as np

def load_seg(seg_path: str) -> dict:
    """Loads a Cellpose or Paracell modified seg file.

    This works on both compressed npz and not compressed npy.

    Args:
        seg_path (str): Path to the seg file.

    Returns:
        dict: Cellpose segmentation data.
    """

    dat = np.load(seg_path, allow_pickle=True)

    if isinstance(dat, np.lib.npyio.NpzFile):
        dat = dat["arr_0"]

    return dat.item()
