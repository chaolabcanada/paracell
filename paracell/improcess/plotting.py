import itertools
import random
import string
from typing import Dict, List, Optional, Tuple, Union

import cv2
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import ImageGrid

from paracell.improcess import manipulation as manip
from paracell.improcess import ops
from paracell.improcess.ops import RGBColor
from paracell.paradata import FOV, Cell

ChannelColourMap = Dict[str, RGBColor]


def get_cell_gallery(
    cells: List[Cell],
    n: Optional[int] = None,
    chan_colors: Optional[ChannelColourMap] = None,
    mask_cells: Optional[bool] = False,
):
    """Create a matplotlib plot of many cells in a square grid.

    Args:
        cells (FOV): FOV with loaded channels.
        n (int, optional): Amount of cells to show. This is a random subset.
        chan_colors (ChannelColourMap, optional): Mapping of chanel names to\
            their colouring.\
            Defaults to red for FITC, blue for DAPI and green for Cyan.
        mask_cells (bool, optional): Only show region of cell within cell mask.

    Raises:
        ValueError: If n > amount of cells.
    """
    # Shuffle to get diverse selection
    random.Random(0).shuffle(cells)

    if n is not None:
        if n > len(cells):
            raise ValueError(f"n={n} exceeds the number of cells in the list")
        else:
            cells = cells[:n]

    # default channel colours
    if chan_colors is None:
        chan_colors = {"FITC": RGBColor.RED, "DAPI": RGBColor.BLUE, "Cyan": RGBColor.GREEN}

    # Get merged cell images for each cell
    cell_images = []

    for cell in cells:
        curr_fov = cell.get_parent()
        curr_fov.load_channels(suffixes=list(chan_colors.keys()))
        cell_im_chans = []
        for channel, colour in chan_colors.items():
            cell_chan_im = ops.cropped_img(curr_fov.get_channel(channel), cell.bbox).copy()

            if mask_cells:
                # Clear region outside of cell mask.
                cell_chan_im[~cell.mask.view(bool)] = 0

            # Get square crop of image
            sqcrop_cell_chan_im = ops.centre_paste(cell_chan_im, cell_chan_im, mode="dynamic")

            curr_im = ops.colour_image(
                cv2.normalize(
                    sqcrop_cell_chan_im, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
                ).astype(np.uint8),
                colour.value,
            )
            cell_im_chans.append(curr_im)

        cell_images.append(ops.get_composite(cell_im_chans))

    # Get closest square grid size
    grid_size = int(np.floor(np.sqrt(len(cells))))

    fig = plt.figure(figsize=(grid_size, grid_size))

    grid = ImageGrid(
        fig,
        111,
        nrows_ncols=(grid_size, grid_size),
        axes_pad=0.1,
    )

    # Show all images in the grid
    for ax, im in zip(grid, cell_images):
        ax.imshow(im)
        ax.axis("off")

    # Add legend to final plot (RGBColor.ENUM.name: channel)
    patches = [
        mpatches.Patch(color=colour.value, label=f"{colour.name}")
        for colour in chan_colors.values()
    ]
    plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.0)

    plt.show()


def get_merged_fov_image(fov: FOV, chan_colors: Optional[Dict[str, RGBColor]] = None) -> np.ndarray:
    """Combines all monotone channels inside `chan_colors`,
    using their respective colours, in an FOV into a coloured
    image.

    Note the FOV channels are normalized to 0-255.

    Args:
        fov (FOV): FOV with loaded channels.
        chan_colors (Optional[Dict[str, RGBColor]]): Mapping of chanel names to their colouring.\
            Defaults to red for FITC, blue for DAPI and green for Cyan.

    Raises:
        ValueError: If the FOV is not loaded.

    Returns:
        np.ndarray: coloured image.
    """
    # ensure that fov channels are loaded
    if not fov.is_channels_loaded():
        raise ValueError(f"FOV {fov._uuid} channels are empty!")

    # default channel colours
    if chan_colors is None:
        chan_colors = {"FITC": RGBColor.RED, "DAPI": RGBColor.BLUE, "Cyan": RGBColor.GREEN}

    coloured_chans = []

    for chan_name, color in chan_colors.items():
        chan = cv2.normalize(
            fov.get_channel(chan_name), None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
        )
        coloured_im = ops.colour_image(chan, color.value)
        coloured_chans.append(coloured_im)

    return ops.get_composite(coloured_chans).astype(np.uint8)


OutlineColouring = Union[List[Tuple[int, int, int]], np.ndarray]


def colour_mapping_to_list(mapping: Dict[Tuple[int, int, int], List[int]]) -> np.ndarray:
    """Converts a mapping of colours to outline idx to a list of colours.

    Args:
        mapping (Dict[Tuple[int, int, int], List[int]]): A mapping of RGB\
            colours to outline indicies.

    Returns:
        np.ndarray: A [C, 3] array of colours, where C is the maximum\
            outline idx in the mapping. Note the first item is the\
            first cell, not background. Gaps are filled with white.
    """
    max_idx = 0
    for key, value in mapping.items():
        if len(value) > 0:
            max_idx = max(max_idx, max(value))

    colouring = np.full((max_idx, 3), 255, dtype=np.uint8)
    for key, value in mapping.items():
        for idx in value:
            # to exclude background
            colouring[idx - 1] = key
    return colouring


def get_outlined_image(
    image: np.ndarray,
    outlines: np.ndarray,
    thickness: int = 5,
    colouring: Optional[OutlineColouring] = None,
) -> np.ndarray:
    """Adds outlines to an rgb image.

    Args:
        image (np.ndarray): The image to add outlines to.
        outlines (np.ndarray): Cellpose styled outlines of cells.\
            The idx of the outlines are 0 for background,\
            and 1, 2, 3, ... for different cells.
        thickness (int, optional): The thickness of the outlines.\
            Defaults to 5.
        colouring (OutlineColouring, optional): The\
            colouring of the outlines. Should correspond to the\
            cells in order. First item should be first cell, not\
            background. If None, the outlines will be white.

    Returns:
        np.ndarray: Copy of the image with outlines added.

    Raises:
        ValueError: If the colouring is not the same length as the number of cells.
    """
    if colouring is not None and len(colouring) != np.max(outlines):
        raise ValueError(
            f"Colouring must be the same length as the number of cells. "
            f"Got {len(colouring)} for {np.max(outlines)} cells."
        )

    thickened_outlines = manip.thicken_outline(outlines, thickness)
    foreground_mask = thickened_outlines != 0
    outlined_image = image.copy()

    # Can just colour the outlines to be all white.
    if colouring is None:
        outlined_image[foreground_mask] = np.array([255, 255, 255])
        return outlined_image

    # Colour outlines with given colouring. Add extend
    colouring = np.insert(colouring, 0, (0, 0, 0), axis=0)
    outlined_image[foreground_mask] = colouring[thickened_outlines[foreground_mask]]

    return outlined_image


def get_outlined_fov(fov: FOV, thickness: int = 5) -> np.ndarray:
    """Merges all channels into one using paracell's `get_merged_fov_image`.
    Then, outlines around cells are added with specified thickness.

    Args:
        fov (FOV): FOV of the cells and channels.
        thickness (int, optional): Thickness of outlines. Defaults to 10.

    Returns:
        np.ndarray: Combined and outlined image.
    """
    merged_fov = get_merged_fov_image(fov)

    return get_outlined_image(merged_fov, fov.outlines, thickness)


def visualize_fov(
    fov: FOV,
    outlines_arr: Optional[np.ndarray] = None,
    masks_arr: Optional[np.ndarray] = None,
    title: str = "visualized fov",
):
    """Creates a matplotlib plot of the images:
        - combined and coloured FOVs
        - FOVs with outlines
        - masks
        - FOVs with masks applied

    Args:
        fov (FOV): FOV to visualize.
        outlines_arr (Optional[np.ndarray]): Outlines to apply on the FOV. Defaults to the FOV outlines.
        masks_arr (Optional[np.ndarray]): Masks to apply on the FOV. Defaults to the FOV masks.
        title (str, optional): Plot title. Defaults to "visualized fov".
    """

    # default parameters
    if outlines_arr is None:
        outlines_arr = fov.outlines

    if masks_arr is None:
        masks_arr = fov.masks

    _, axs = plt.subplots(nrows=1, ncols=4, figsize=(20, 5))

    # left-most pane
    merged_fov = get_merged_fov_image(fov)
    default_outline_coords = np.where(outlines_arr > 0)
    merged_fov[default_outline_coords] = 255
    axs[0].imshow(merged_fov)
    axs[0].set_title("merged fov")

    # show thickened outlines_arr; set on top of merged_fov
    outlined_fov = get_outlined_fov(fov, merged_fov=merged_fov, outlines=outlines_arr)
    axs[1].imshow(outlined_fov)
    axs[1].set_title("outline overlay")

    # show fov masks
    axs[2].imshow(masks_arr)
    axs[2].set_title("masks")

    # right-most pane
    masked_fov = merged_fov * np.repeat((masks_arr > 0)[:, :, np.newaxis], 3, axis=2)
    axs[3].imshow(masked_fov)
    axs[3].set_title("masked fov")

    plt.suptitle(title)
    plt.show()


def well_cell_heat_map(cells, ax: plt.Axes, title: str, norm: Optional[Normalize] = None):
    """Creates a heatmap on the axes `ax` for the given cells.

    Args:
        cells: an array-like of Cell objects.
            Assumed to be 24 cells in a 4x6 grid.
            Should be in order A1, A2, ..., D6.
        ax (plt.Axes): axes to plot on.
        title (str): title of the plot. We append "Cells Per Well" to it.
        norm (Optional[Normalize]): Scaling of the heatmap. Defaults to None.
    """
    platemap_counts = np.reshape(cells, (-1, 6))
    rows, cols = platemap_counts.shape

    heatmap = ax.imshow(platemap_counts, cmap="coolwarm", norm=norm)

    ax.set_yticks(np.arange(4), labels=string.ascii_uppercase[0:rows])
    ax.set_xticks(np.arange(6), labels=list(range(1, cols + 1)))
    ax.set_title(f"{title} Cells Per Well")

    for x, y in itertools.product(range(0, cols), range(0, rows)):
        ax.text(
            x,
            y,
            platemap_counts[y, x],
            ha="center",
            va="center",
            color="w",
            path_effects=[pe.withStroke(linewidth=3, foreground="black")],
        )

    return heatmap
