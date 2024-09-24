import logging
import numpy as np
import cv2
from typing import Callable

logger = logging.getLogger(__name__)

def print_image_statistics(image: np.ndarray, label: str = "Image", print_func: Callable[[str], None] = logger.debug) -> None:
    """
    Print debug statistics for the given image (numpy array).
    
    Parameters:
        image (numpy.ndarray): The image array.
        label (str): The label for the image.
        print_func (Callable[[str], None]): The function to use for printing the statistics. Defaults to logger.debug.
    """
    print_func(f"Image Statistics for {label}:")
    print_func("------------------")
    print_func(f"Shape: {image.shape}")
    print_func(f"Data type: {image.dtype}")
    print_func(f"Min value: {image.min()}")
    print_func(f"Max value: {image.max()}")
    print_func(f"Mean value: {image.mean()}")
    print_func(f"Standard deviation: {image.std()}")
    print_func(f"Median value: {np.median(image)}")
    print_func("------------------")
