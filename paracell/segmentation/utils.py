import numpy as np


def collate_fn(batch):
    """
    Because our dataset returns (image, target), this collate_fn
    will group all images into one list, and all targets into another list.
    """
    return tuple(zip(*batch))


def get_cell_probabilities(masks: np.ndarray, cellprob: np.ndarray) -> np.ndarray:
    """Gets the average cell probability for each cell.

    Args:
        masks (np.ndarray): Cellpose styled masks of each\
            cell. 0 is background, pixels 1, ..., n are cells.\
            This assumes there are no holes in the numbering.
        cellprob (np.ndarray): The cell probabilities output\
            of the model. Assumed to be between [0, 1],\
            otherwise [-10, 10] is assumed.

    Returns:
        np.ndarray: List of average probabilities for cells in
        order 1, ..., n. Note: holes in the numbering, indices
        with no cells, have probability 0.
    """
    # If it's not in the [0, 1] range,
    # assume it's in the [-10.0, 10.0] range cellpose usually uses.
    if cellprob.max() > 1 or cellprob.min() < 0:
        cellprob = (cellprob / 20.0 + 0.5).clip(0, 1)

    # Compute per cell probabilities.
    mask_count = masks.max()

    flattened_probs = cellprob.ravel()
    flattened_masks = masks.ravel()

    prob_sums = np.bincount(flattened_masks, weights=flattened_probs, minlength=mask_count + 1)
    cell_px_counts = np.bincount(flattened_masks, minlength=mask_count + 1)
    prob_averages = np.divide(
        prob_sums, cell_px_counts,
        out=np.zeros_like(prob_sums),
        where=cell_px_counts != 0
    )

    # Remove the background.
    return prob_averages[1:]
