"""Illumination correction module - BaSiC wrapper

Source: https://github.com/peng-lab/BaSiCPy
License: MIT
Copyright 2022 BaSiCPy developing collaboration group
"""

from __future__ import annotations

import glob
import logging
import multiprocessing
import os
import warnings
from typing import List

import cv2
import numpy as np
from tqdm import tqdm

try:
    from basicpy import BaSiC
except ImportError:
    BaSiC = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def get_min_value(dtype: np.dtype) -> float:
    """Retrieve the minimum value of a given dtype.

    Args:
        dtype (np.dtype): numpy datatype

    Returns:
        float: theoretical minimum value of dtype
    """
    if np.issubdtype(dtype, np.integer):
        return np.iinfo(dtype).min
    elif np.issubdtype(dtype, np.floating):
        return np.finfo(dtype).min
    else:
        raise TypeError("dtype must be an integer or floating-point type")


def get_max_value(dtype: np.dtype) -> float:
    """Retrieve the maximum value of a given dtype.

    Args:
        dtype (np.dtype): numpy datatype

    Returns:
        float: theoretical maximum value of dtype
    """
    if np.issubdtype(dtype, np.integer):
        return np.iinfo(dtype).max
    elif np.issubdtype(dtype, np.floating):
        return np.finfo(dtype).max
    else:
        raise TypeError("dtype must be an integer or floating-point type")


def norm_minmax_convert(arr: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    """Scale and convert intensities of input array 'arr' to a specified numpy dtype, using minmax normalization [0,1] prior to conversion.

    Args:
        arr (np.ndarray): numpy array
        target_dtype (np.dtype): desired dtype of converted array

    Returns:
        np.ndarray: Same numpy array but scaled to target dtype
    """
    if arr.size == 0:
        return np.array([], dtype=target_dtype)

    # Scale to [0, 1] using min-max normalization
    max_val = np.max(arr)
    min_val = np.min(arr)

    # Check for division by zero
    if max_val == min_val:
        scaled_im = np.zeros_like(arr, dtype=target_dtype)
    else:
        scaled_im = (arr - min_val) / (max_val - min_val)

    # Convert to target dtype
    target_max_val = get_max_value(target_dtype)
    target_im = (scaled_im * target_max_val).astype(target_dtype)

    return target_im


def norm_dtype_convert(arr: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    """Convert intensities of input array 'arr' from original dtype to specified dtype.

    Scales using DTYPE range instead of ARRAY range - irrespective of the array's intensity values.

    Args:
        arr (np.ndarray): numpy array
        target_dtype (np.dtype): desired dtype of converted array

    Returns:
        np.ndarray: Same numpy array but scaled to target dtype
    """
    if arr.size == 0:
        return np.array([], dtype=target_dtype)

    # Scale to [0, 1] using min-max normalization according to DTYPE range
    max_val = get_max_value(arr.dtype)
    min_val = get_min_value(arr.dtype)

    # Check for division by zero
    if max_val == min_val:
        scaled_im = np.zeros_like(arr, dtype=target_dtype)
    else:
        scaled_im = (arr - min_val) / (max_val - min_val)

    # Convert to target dtype
    target_max_val = get_max_value(target_dtype)
    target_im = (scaled_im * target_max_val).astype(target_dtype)

    return target_im


class BaSiCPyWrapper:
    def __init__(
        self,
        input_path: str,
        output_path: str,
        channels: List[str],
        model_path: str = "",
        ext: str = ".tif",
        overwrite: bool = False,
        n_workers=-1,
    ):
        self.input_path = input_path
        self.output_path = output_path
        self.channels = channels
        self.overwrite = overwrite

        if os.path.exists(model_path):
            self.illumcor_funcs = np.load(model_path, allow_pickle=True).item()
        else:
            logger.warning(
                f"Found no illumination correction functions at {model_path} when loading BaSiCPy."
            )
            self.illumcor_funcs = {}  # k=channel: v=BaSiC object

        self.ext = ext
        self.n_workers = n_workers

    def add_channel(self, channel: str, func: BaSiC) -> None:
        if channel in self.illumcor_funcs.keys():
            warnings.warn(f"Channel {channel} already exists! Overwriting with new function...")
            self.illumcor_funcs[channel] = func
        else:
            self.illumcor_funcs[channel] = func

    def get_illumcorf(self, channel: str) -> BaSiC:
        """Get illumination correction function for target channel.

        Args:
            channel (str): Target channel to apply illumcorf to.

        Raises:
            ValueError: Occurs when illumcorf does not match expected type.

        Returns:
            BaSiC: BaSiC object used for illumination correction.
        """
        if channel in self.illumcor_funcs.keys():
            basic = self.illumcor_funcs[channel]

            if BaSiC is None or isinstance(basic, BaSiC):
                return basic
            else:
                raise ValueError("Illumination correction is not of correct object type.")

    def save(self, target_path: str) -> None:
        """Save illumcor_funcs to file.

        Args:
            target_path (str): File path where illumcor_funcs will be saved.
        """
        np.save(target_path, self.illumcor_funcs)

    def load(self, file_path: str):
        self.illumcor_funcs = np.load(file_path, allow_pickle=True).item()

    def fit(self, target_chan: str, target_im_paths: List[str] = []):
        if not target_im_paths:
            target_im_paths = sorted(
                glob.glob(os.path.join(self.input_path, f"*{target_chan}*{self.ext}"))
            )

            target_im_paths = target_im_paths[::2]

        images = []
        print(f"Fitting BaSiC for {target_chan} channel with {len(target_im_paths)} images")

        for fpath in target_im_paths:
            curr_im = cv2.imread(fpath, cv2.IMREAD_UNCHANGED)
            images.append(curr_im)

        if BaSiC is None:
            raise ImportError("basicpy is required to fit illumination correction models.")
        basic = BaSiC(
            get_darkfield=True, smoothness_flatfield=1, max_reweight_iterations=50, max_workers=10
        )

        images_arr = np.array(images)

        basic.fit(images_arr)

        # add illumcor function to object
        self.add_channel(target_chan, basic)

        # Fit
        logger.info(f"Fitting BaSiCPy to {len(target_im_paths)} images in {target_chan} channel...")

        return self

    def is_loaded(self) -> bool:
        return len(self.illumcor_funcs.keys()) > 0

    def transform(self, target_chan: str, target_im: np.ndarray) -> np.ndarray:
        """Transform and save target image to

        Args:
            target_ims (List[str]): _description_
        """
        basic = self.get_illumcorf(target_chan)

        if basic is None:
            raise ValueError(
                "BaSiC object not yet fitted. Fit model before illumination correction!"
            )

        image_transformed = np.squeeze(basic.transform(target_im))

        # convert and normalize to np.unt16 from np.float32
        im_final = norm_minmax_convert(image_transformed, target_dtype=np.uint16)

        return im_final

    def save_transform(self, target_chan: str, target_im_path: str) -> None:
        """Transform single image (at specified path) and save to folder set during instantiation.

        Args:
            target_chan (str): Channel of image to be transformed.
            target_im_path (str): Path to target image to transform.
        """
        # load target im
        save_path = os.path.join(self.output_path, f"{os.path.basename(target_im_path)}")

        print(f"Processing {target_im_path}... attempting to process and save to {save_path}")

        # check if save path exists, if it does, skip
        if os.path.exists(save_path) and not self.overwrite:
            print(f"Skipping {save_path} as it already exists.")
            return

        im = cv2.imread(target_im_path, cv2.IMREAD_UNCHANGED)

        # perform image correction
        im_final = self.transform(target_chan, im)

        # save corrected image to path
        logger.debug(
            f"Saving image with modified shape {im_final.shape} (dtype={im_final.dtype}), original shape {im.shape} (dtype={im.dtype}) to {save_path}."
        )
        logger.debug(
            f"Min: {np.min(im_final)}, Max: {np.max(im_final)}"
        )  # output image stats (min max)
        cv2.imwrite(save_path, im_final)

    def fit_transform_channel(self, target_chan: str, target_ims: List[str] = [], fit=True):
        """Fit BaSiCPy to target channel (with default parameters).

        Then, transform channel images using fitted function.

        Args:
            target_chan (str): Channel to convert (image correction functions are channel-specific).
            target_ims (List[str], optional): List of paths to images to transform using fitted model. Defaults to [].
            save (bool, optional): Whether or not to save the images to the specified save folder. Defaults to True.
        """

        # get target paths
        target_fpaths = sorted(glob.glob(os.path.join(self.input_path, f"*{target_chan}*.tif")))

        # filter target paths to see if they are already corrected
        target_fpaths_filtered = []

        for fpath in target_fpaths:
            curr_save_path = os.path.join(self.output_path, f"{os.path.basename(fpath)}")
            if not os.path.exists(curr_save_path):
                target_fpaths_filtered.append(fpath)

        print(
            f"{len(target_fpaths_filtered)} images to process for {target_chan} channel ({len(target_fpaths)} before filtering for images already corrected)."
        )

        # correct images and save to disk
        if len(target_fpaths_filtered) > 0:
            # fit images
            if fit and target_chan not in self.illumcor_funcs.keys():
                self.fit(target_chan=target_chan, target_im_paths=target_fpaths_filtered[::2])
            with multiprocessing.Pool(self.n_workers) as pool:
                # patch in lists of images to process

                # TODO: Ensure that this works properly... (otherwise switch to joblib)
                list(
                    tqdm(
                        pool.starmap(
                            self.save_transform,
                            [(target_chan, fpath) for fpath in target_fpaths_filtered],
                        ),
                        total=len(target_fpaths_filtered),
                    )
                )

    def fit_transform_all(self) -> None:
        """Fit to channel and transform channel for each of the channels specified when instantiating the object."""
        for channel in self.channels:
            self.fit_transform_channel(channel)

    def transform_all(self) -> None:
        """Transform all images in the input folder using the fitted BaSiCPy functions."""
        for channel in self.channels:
            # check if channel is fitted
            if channel not in self.illumcor_funcs.keys():
                raise ValueError(
                    f"Channel {channel} not yet fitted. Fit model before illumination correction!"
                )

            self.fit_transform_channel(channel, fit=False)
