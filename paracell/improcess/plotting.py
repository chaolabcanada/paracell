from typing import List, Optional
import cv2
import numpy as np
import random
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
import matplotlib.patches as mpatches
from paracell.paradata import FOV, Cell
from paracell.improcess import manipulation as manip
from paracell.improcess import ops
from paracell.improcess.ops import RGBColor

def get_cell_gallery(cells: List[Cell], n: Optional[int] = None):
    # Shuffle to get diverse selection
    random.Random(0).shuffle(cells)

    if n is not None:
        if n > len(cells):
            raise ValueError(f"n={n} exceeds the number of cells in the list")
        else:
            cells = cells[:n]
    
    # Get merged cell images for each cell
    channels = list(cells[0].get_parent().channels.keys())
    colours = [RGBColor.RED, RGBColor.GREEN, RGBColor.BLUE, RGBColor.MAGENTA, RGBColor.CYAN][:len(channels)]
    cell_images = []

    for cell in cells:
        curr_fov = cell.get_parent()
        curr_fov.load_channels(suffixes=channels)
        cell_im_chans = []
        for channel, colour in zip(channels, colours):
            cell_chan_im = ops.cropped_img(curr_fov.get_channel(channel), cell.bbox)

            # Get square crop of image
            sqcrop_cell_chan_im = ops.centre_paste(cell_chan_im, cell_chan_im, mode="dynamic")
            
            curr_im = ops.colour_image(
                cv2.normalize(sqcrop_cell_chan_im, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX).astype(np.uint8),
                colour.value
            )
            cell_im_chans.append(curr_im)
        
        cell_images.append(ops.get_composite(cell_im_chans))
    
        
    # Get closest square grid size
    grid_size = int(np.floor(np.sqrt(len(cells))))

    fig = plt.figure(figsize=(grid_size, grid_size))
                 
    grid = ImageGrid(
        fig,
        111,
        nrows_ncols=(10, 10),
        axes_pad=0.1,
    )

    # Show all images in the grid
    for ax, im in zip(grid, cell_images):
        ax.imshow(im)
        ax.axis('off')
    
    # Add legend to final plot (RGBColor.ENUM.name: channel)
    patches = [mpatches.Patch(color=colours[i].value, label=f"{colours[i].name}") for i in range(len(colours))]
    plt.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)

    plt.show()


def get_merged_fov_image(fov: FOV) -> np.ndarray:
    # ensure that fov channels are loaded
    if not fov.is_channels_loaded():
        raise ValueError(f"FOV {fov._uuid} channels are empty!")

    chan_names = sorted(list(fov.channels.keys()), reverse=True)
    
    colors = [RGBColor.RED.value, RGBColor.BLUE.value, RGBColor.GREEN.value, RGBColor.MAGENTA.value, RGBColor.CYAN.value]
    coloured_chans = []

    for i, chan_name in enumerate(chan_names):
        if chan_name == "Cy5" or chan_name == "Cy3":
            continue

        curr_color = colors[i]
        chan = cv2.normalize(fov.get_channel(chan_name), None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        coloured_im = ops.colour_image(chan, curr_color)
        coloured_chans.append(coloured_im)
    
    return ops.get_composite(coloured_chans).astype(np.uint8)

def visualize_fov(fov: FOV, outlines_arr: np.ndarray, masks_arr: np.ndarray, title: str = "visualized fov"):
    fig, axs = plt.subplots(nrows=1, ncols=4, figsize=(20,5))

    # left-most pane
    merged_fov = get_merged_fov_image(fov)
    default_outline_coords = np.where(fov.outlines > 0)
    merged_fov[default_outline_coords] = 255
    print(f"shape: {merged_fov.shape}")
    axs[0].imshow(merged_fov)
    axs[0].set_title("merged fov")

    # show thickened outlines_arr; set on top of merged_fov
    thickened_outlines = manip.thicken_outline((outlines_arr > 0).astype(np.uint8), thickness=10)
    outline_coords = np.where(thickened_outlines > 0)
    outlined_fov = np.copy(merged_fov)
    outlined_fov[outline_coords] = 255 # 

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