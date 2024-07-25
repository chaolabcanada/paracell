import logging
import numpy as np
import cv2 

logger = logging.getLogger(__name__)

def print_image_statistics(image: np.ndarray, label: str = "Image") -> None:
    """
    Print debug statistics for the given image (numpy array).
    
    Parameters:
        image (numpy.ndarray): The image array.
    """
    logger.debug(f"Image Statistics for {label}:")
    logger.debug("------------------")
    logger.debug(f"Shape: {image.shape}")
    logger.debug(f"Data type: {image.dtype}")
    logger.debug(f"Min value: {image.min()}")
    logger.debug(f"Max value: {image.max()}")
    logger.debug(f"Mean value: {image.mean()}")
    logger.debug(f"Standard deviation: {image.std()}")
    logger.debug(f"Median value: {np.median(image)}")
    logger.debug("------------------")
