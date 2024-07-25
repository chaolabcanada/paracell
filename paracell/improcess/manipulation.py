# Image manipulation functions for Cellpose outputs
# Author: David Nguyen
# Source: /home/chao_lab/SynologyDrive/chaolab_HCS/paracell-sandbox/segmentation/outlines_masks.ipynb

from numba import jit
import numpy as np
import cv2
import matplotlib.pyplot as plt
import cellpose.utils as cp_utils

# ------
# Mask functions
# ------
def get_cell_indices(cp_masks: np.ndarray) -> list:
    """Get cell indices from Cellpose masks.
    
    Args:
        cp_masks (np.ndarray): Cellpose masks.
    
    Returns: List of cell indices.
    """
    cell_indices = np.unique(cp_masks)

    # remove indices with VALUE == 0 as it is the background
    idx = np.argwhere(cell_indices == 0)
    final_indices = np.delete(cell_indices, idx)

    return final_indices

def get_mask(masks: np.ndarray, idx: int, dtype: np.dtype = bool) -> np.ndarray:
    """Get a binary mask for a given cell index in image.
    
    Args:
        masks (np.ndarray): 2D array with cell indices.
        idx (int): Cell index to get mask for (range: 1 - X cells).
        dtype (np.dtype): Data type for the mask.
    
    Returns: Image with binary mask for given cell index (not cropped).
    """
    # np.bool type for binary mask 
    mask_coords = masks == idx
    
    if dtype == bool:
        return mask_coords
    else:
        mask = np.zeros_like(masks, dtype=dtype)
        mask[mask_coords] = np.iinfo(dtype).max

    return mask

def get_bbox(obj: np.ndarray) -> tuple:
    """Get x1, y1, x2, y2 coordinates for bounding box of object.
    
    Object can be either a cell mask or a cell outline"""
    if len(np.unique(obj)) < 2:
        raise ValueError("Object is empty.")
    if len(np.unique(obj)) > 2:
        raise ValueError("Object is not binary.")

    # Get x, y coordinates for object
    y_coords, x_coords = np.where(obj > 0)
    x1 = np.min(x_coords)
    x2 = np.max(x_coords)
    y1 = np.min(y_coords)
    y2 = np.max(y_coords)

    return x1, y1, x2, y2

def crop_image(image: np.ndarray, bbox: tuple):
    """Crop image based on bounding box coordinates.
    
    Args:
        image (np.ndarray): Image to crop.
        bbox (tuple): Bounding box coordinates (x1, y1, x2, y2).
    
    Returns: Cropped image.
    """
    x1, y1, x2, y2 = bbox
    cropped_image = image[y1:y2, x1:x2]

    return cropped_image

def get_cropped_mask(masks: np.ndarray, idx: int, dtype: np.dtype = np.uint16) -> np.ndarray:
    """Get a cropped binary mask for a given cell index in image.

    Args:
        masks (np.ndarray): Mask image from Cellpose
        idx (int): Cell index to get mask for (range: 1 - X cells).
        dtype (np.dtype, optional): Data type for the mask. Defaults to np.uint16.

    Returns:
        np.ndarray: _description_
    """
    mask = get_mask(masks, idx, dtype)
    bbox = get_bbox(mask)

    cropped_mask = crop_image(mask, bbox)

    return cropped_mask

# ---------
# Outline Functions
# ---------
# Tests must be implemented before use

def get_outline_coords(dat_outlines: np.ndarray, idx: int, mode: str = "npwhere"):
    """Coordinates in np.where output format - is a tuple of format (y_coords: list, x_coords: list)."""
    outline_coords = np.where(dat_outlines == idx)

    if mode == "npwhere":
        return outline_coords
    else:
        return npwhere_to_xy_coords(outline_coords)

def npwhere_to_xy_coords(coords: tuple):
    """Cellpose output format 
    All (x, y) pairs form the outline of the cell"""
    y_coords = coords[0]
    x_coords = coords[1]
    xy_coords = [(x, y) for y, x in zip(y_coords, x_coords)]

    return xy_coords

def xy_coords_to_npwhere(xy_coords: list):
    """Convert list of (x, y) coordinates to np.where format.
    """
    y_coords = [y for _, y in xy_coords]
    x_coords = [x for x, _ in xy_coords]

    coords = (y_coords, x_coords)

    return coords

def get_outline(outlines: np.ndarray, idx: int, dtype: np.dtype = np.uint16) -> np.ndarray:
    """Get a binary mask for a given cell index in image.
    
    Args:
        outlines (np.ndarray): Outlines image.
        idx (int): Cell index to get mask for (range: 1 - X cells).
        dtype (np.dtype): Data type for the mask.
    
    Returns: 
        outline_img: Image with binary outline mask for given cell index (not cropped).
    """
    # np.bool type for binary mask 
    outline_coords = outlines == idx
    
    if dtype == bool:
        return outline_coords
    else:
        outline = np.zeros_like(outlines, dtype=dtype)
        outline[outline_coords] = np.iinfo(dtype).max

        return outline

def thicken_outline(outline_img: np.ndarray, thickness: int = 0, dtype=np.uint16) -> np.ndarray:
    """Dilates outline of cell by specified thickness

    Args:
        outline_img (np.ndarray): Image to dilate
        thickness (int, optional): Level of thickness (iterations). Defaults to 0.
        dtype (_type_, optional): dtype of original image. Defaults to np.uint16.

    Returns:
        np.ndarray: _description_
    """
    kernel = np.ones((2, 2), np.uint8)
    outline_dilated = cv2.dilate(outline_img, kernel, iterations=thickness)
    outline_dilated[np.where(outline_dilated > 0)] == np.iinfo(dtype).max

    return outline_dilated

def show_outline(dat_outlines, outline_coords, dtype: np.dtype = np.uint16, thickness=0) -> np.ndarray:
    """Show outlines (can alter thickness)
    
    Returns image to show"""
    outline_img = np.zeros_like(dat_outlines, dtype=dtype)
    outline_img[outline_coords] = np.iinfo(dtype).max

    if thickness > 0:
        outline_dilated = thicken_outline(outline_img, thickness=thickness, dtype=dtype)
        plt.imshow(outline_dilated)
        
        return outline_dilated
    else:
        plt.imshow(outline_img)

        return outline_img

def masks_to_outlines(masks: np.ndarray) -> np.ndarray:
    """Get labelled outlines from Cellpose masks.

    Args:
        masks (np.ndarray): Numpy array of masks, with unique intensities for each cell.

    Returns:
        np.ndarray: Get labelled outlines (same as the dat['outlines'] from Cellpose after exporting)
    """
    # cp_utils.masks_to_outlines() returns a binary mask of the outline (0 = background, 1 = outline)
    # multiplying by mask -> gives unique mask number for each cell
    # 1 = cell 1, 2 = cell 2, etc.
    outlines = masks * cp_utils.masks_to_outlines(masks)

    return outlines

# ------
# Validation functions
# ------
def validate_mask_outline_parity(masks: np.ndarray, outlines: np.ndarray):
    """Validate that the mask and outline are of the same cell.
    
    MUST be Cellpose inputs dat['masks'] and dat['outlines'] for a SINGLE image."""

    cells = np.unique(masks)

    for i in range(1, len(cells) + 1):
        if i == 0:
            # skip 0 as it is background
            continue

        mask_coords = np.where(masks == i)
        outline_coords = np.where(outlines == i)

        mask_coords_xy = sorted(npwhere_to_xy_coords(mask_coords))
        outline_coords_xy = sorted(npwhere_to_xy_coords(outline_coords))

        if len(outline_coords_xy) == 0 or len(mask_coords_xy) == 0:
            print(f"Cell {i} has no mask or outline.")
            continue

        # check if outline_coords_xy contains any elements not in mask_coords_xy
        if not set(outline_coords_xy).issubset(mask_coords_xy):
            print(f"Cell {i} has outline not matching mask.")
            
            # calculate percent of outline not matching mask
            outline_not_in_mask = len(set(outline_coords_xy) - set(mask_coords_xy))
            outline_proportion = outline_not_in_mask / len(outline_coords_xy)

            if outline_proportion < 0.8:
                print(f"Outline not matching mask: {outline_proportion * 100:.2f}%")
            
            return False
        else:
            return True
        