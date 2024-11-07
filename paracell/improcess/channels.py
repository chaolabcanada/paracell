"""A collection of functions for adding types of processed channels."""

from paracell.paradata import FOV
from paracell.improcess.ops import thresh_img

def add_thresh_channels(fov: FOV):
    """Ensures all Otsu's thresholded channels are added to the
    processed channels. Nothing is done if they already exist. 
    All thresholded channels have the label `thresh`.

    Args:
        fov (FOV): FOV to add thresholded channels to.
    """
    for chan in fov.channels.keys():
        if fov.is_processed_channel("thresh", chan):
            continue

        thresh_chan = thresh_img(fov.get_channel(chan))
        fov.add_processed_channel("thresh", chan, thresh_chan)
