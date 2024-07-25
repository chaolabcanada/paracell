import cv2
import numpy as np
import matplotlib.pyplot as plt
from paracell.paradata import FOV
from paracell.improcess import manipulation as manip
from paracell.improcess import ops
from paracell.improcess.ops import RGBColor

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