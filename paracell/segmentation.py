from abc import ABC, abstractmethod
from typing import List
import warnings
import os
import logging
from datetime import datetime

import numpy as np
import torch

from cellpose import models, utils, io, plot
from paradata import Cell, FOV, Well, Plate
import paracell.improcess.manipulation as manip

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

class Segmentor(ABC):
    @abstractmethod
    def get_seg_outputs(self, fov: FOV) -> tuple:
        pass
    
    @abstractmethod
    def is_loaded(self) -> bool:
        pass

    @classmethod
    @abstractmethod
    def seg_outputs_from_file(self, seg_path: str) -> tuple:
        pass
    
    @classmethod
    @abstractmethod
    def get_seg_path(self, fov: FOV) -> str:
        pass

class DefaultCellposeSegmentor(Segmentor):
    def __init__(self, params: dict = {}, seg_chan1: str = "Cyan", seg_chan2: str = "DAPI", output_path: str = "", diameter: int = 100, override=False):
        """Class for segmenting cells using Cellpose model.

        Args:
            params (dict, optional): Parameters of the model - kwargs. Defaults to {}.
            seg_chan1 (str, optional): Membrane (primary) channel for segmentation. Defaults to "Cyan".
            seg_chan2 (str, optional): Nuclear (secondary) channel for segmentation. Defaults to "DAPI".
            override (bool, optional): Override existing file masks or not. True will always resegment the FOV, False will use existing masks if they exist. Defaults to False.
        """
        self.params = params
        warnings.warn(f"Got the following kwargs for eval: {self.params}. DefaultCellposeSegmentor does not check for valid parameters. Please ensure that the parameters are valid for the model.")

        self._model = models.CellposeModel(gpu=True, model_type="cyto3", device=torch.device('cuda'))
        self.seg_chan1 = seg_chan1
        self.seg_chan2 = seg_chan2
        self.suffixes = [seg_chan1, seg_chan2]
        # Red and green channels, based on cellpose conventions.
        self.channels = [1, 2]
        self.channel_axis = None
        self.diameter = diameter
        self.outlines = None # previous outlines
        self.override = override
        self.output_path = output_path

    def is_loaded(self) -> bool:
        return self._model is not None

    def initialize(self):
        # TODO: set up the diam mean properly.
        self._model = models.CellposeModel(gpu=True, model_type="cyto3", device=torch.device('cuda'), nchan=2)
    
    def deallocate(self):
        self._model = None
    
    def set_override(self, override: bool) -> None:
        self.override = override

    def get_seg_input(self, fov: FOV) -> np.ndarray:
        """Get segmentation input for FOV.

        Args:
            fov (FOV): FOV to get segmentation input for.

        Returns:
            np.ndarray: Segmentation input for FOV.
        """
        seg_input = np.dstack([
            fov.get_channel(self.seg_chan1),
            fov.get_channel(self.seg_chan2),
            np.zeros_like(fov.channels[self.seg_chan1])
        ])

        return seg_input

    def bulk_segment_fovs(self, label: str, fovs: List[FOV], parent_path: str, divider: str = "--3D Decon_", suffixes: list = ["Cyan", "DAPI"]):
        """Get segmentation masks for a list of FOVs.

        Args:
            label (str): Label for logging purposes.
            fovs (List[FOV]): List of FOVs to segment.
            parent_path (str): Parent path for FOVs.
            divider (str, optional): Divider for loading channel paths. Defaults to "--3D Decon_".
            suffixes (list, optional): Channels to load. Defaults to ["Cyan", "DAPI"].
        """
        load_tstart = datetime.now()
        seg_inputs = []
        for fov in fovs:
            # load channels
            fov.load_channels(parent_path=parent_path, divider=divider, suffixes=self.suffixes)

            # create seg input
            seg_input = self.get_seg_input(fov)
            seg_inputs.append(seg_input)

        load_tend = datetime.now()
        load_tdelta = load_tend - load_tstart
        print(f"[{label}] Loaded {len(fovs)} FOVs in {load_tdelta}")

        seg_tstart = datetime.now()
        masks, flows, styles = self._model.eval(
            seg_inputs,
            channels=self.channels,
            diameter=self.diameter,
            batch_size=8,
            channel_axis=self.channel_axis,
            normalize=True,
            **self.params
        )

        seg_tend = datetime.now()
        seg_tdelta = seg_tend - seg_tstart
        print(f"[{label}] Segmented {len(fovs)} FOVs in {seg_tdelta}")

        output_tstart = datetime.now()
        out_paths = [self.get_seg_path(fov).replace("_seg.npy", "") for fov in fovs]

        for seg_input, mask, flow, out_path in zip(seg_inputs, masks, flows, out_paths):
            # Save to segmentation path
            io.masks_flows_to_seg(
                images=seg_input,
                masks=mask,
                flows=flow,
                file_names=out_path,
                channels=None,
                diams=None
            )
        output_tend = datetime.now()
        output_tdelta = output_tend - output_tstart
        print(f"[{label}] Saved {len(fovs)} FOVs in {output_tdelta}")

        del seg_inputs, masks, flows, styles, out_paths

    def segment_image(self, seg_input: np.ndarray, include_outlines_list: bool = False) -> tuple:
        masks, flows, styles = self._model.eval(
            seg_input,
            channels=self.channels,
            diameter=self.diameter,
            batch_size=8,
            channel_axis=self.channel_axis,
            normalize=True,
            **self.params
        )

        outlines = manip.masks_to_outlines(masks)

        if include_outlines_list:
            return masks, outlines, utils.outlines_list(masks)
        else:
            return masks, outlines

    def segment_fov(self, fov: FOV, include_outlines_list: bool = False) -> tuple:
        """Segment FOV (not from disk, perform inference) using Cellpose model.

        Args:
            fov (FOV): FOV object to be segmented.
            include_outlines_list (bool, optional): Whether or not to compute outlines list. Takes additional computational power. Defaults to False.
        Returns:
            tuple: masks, outlines, outlines_list (if requested)
        """
        # Get current time for logging
        tstart = datetime.now()

        # Load the FOV channels if they aren't loaded
        if not fov.channels:
            fov.load_channels()

        # Stack into 3 channel image, with red = seg_chan1, blue = seg_chan2, green = empty
        seg_input = self.get_seg_input(fov)

        # Use Cellpose model to run segmentation on FOV images
        masks, flows, styles = self._model.eval(
            seg_input,
            channels=self.channels,
            diameter=self.diameter,
            batch_size=8,
            channel_axis=self.channel_axis,
            normalize=True,
            **self.params
        ) # masks, flows, styles

        outlines = manip.masks_to_outlines(masks)
        
        if include_outlines_list:
            outlines_list = utils.outlines_list(masks)

        out_path = self.get_seg_path(fov).replace("_seg.npy", "")

        # Save to segmentation path
        io.masks_flows_to_seg(
            images=seg_input,
            masks=masks,
            flows=flows,
            file_names=out_path,
            channels=None,
            diams=None
        )
        
        tend = datetime.now()
        tdelta = tend - tstart
        
        print(f"Segmented FOV {fov._uuid}, saved segmentation to {out_path} ({tdelta})")

        if include_outlines_list:
            return masks, outlines, outlines_list
        else:
            return masks, outlines

    def get_seg_outputs(self, fov: FOV, include_outlines_list: bool = False) -> tuple:
        """Get segmentation masks and outlines for a FOV.

        Args:
            fov (FOV): FOV to be segmented by the model.

        Returns:
            tuple: Returns outputs of segmentation - masks, outlines and outlines_list if specified.
        """
        # Load outputs from file if available and not overridden
        if not self.override:
            seg_path = self.get_seg_path(fov)
            if os.path.isfile(seg_path):

                load_t0 = datetime.now()
                outlines, masks = self.seg_outputs_from_file(seg_path, include_outlines_list=include_outlines_list)
                load_t1 = datetime.now()

                print(f"[Paracell] Loaded segmentation masks from {seg_path} in {load_t1 - load_t0}")

                return outlines, masks
        
        # Ensure that the channels are loaded if we must perform segmentation
        if not fov.is_channels_loaded():
            raise ValueError("Channels must be loaded before segmentation can be performed.")

        # Segment FOV - return outlines and masks (only occurs if not loaded from file)
        masks, outlines = self.segment_fov(fov, include_outlines_list=False)

        # Get outlines list if requested
        if include_outlines_list:
            outlines_list = utils.outlines_list(masks)

            return masks, outlines, outlines_list
        else:
            return masks, outlines

    @classmethod
    def get_dat(cls, seg_path: str) -> dict:
        dat = np.load(seg_path, allow_pickle=True).item()

        return dat

    def seg_outputs_from_file(self, seg_path: str, include_outlines_list=False) -> tuple:
        dat = self.get_dat(seg_path)

        masks = dat['masks']
        outlines = dat['outlines']
        if include_outlines_list:
            outlines_list = utils.outlines_list(masks)

            return masks, outlines, outlines_list
        else:
            return masks, outlines

    def seg_outlines_list_from_file(self, seg_path: str) -> List[np.ndarray]:
        dat = self.get_dat(seg_path)
        outlines = utils.outlines_list(dat['masks'])

        print(f"[Paracell] Loaded outlines from {seg_path}")

        return outlines

    @classmethod
    def get_outlines_from_file(cls, fpath: str) -> list:
        return np.load(fpath, allow_pickle=True).tolist()

    @classmethod
    def save_outlines(cls, outlines: list, fpath: str):
        np.save(fpath, np.array(outlines, dtype=object))
    
    def get_seg_path(self, fov: FOV) -> str:
        """Calculates expected segmentation path for FOV if not set.

        Args:
            fov (FOV): FOV

        Returns:
            str: Path for segmentation file of FOV
        """
        # Check if FOV already has seg path set
        if fov.seg_path is not None:
            seg_path = fov.seg_path
            return seg_path
        # Check if self has seg path
        elif len(self.output_path) > 0:
            seg_path = os.path.join(self.output_path, f"{fov.prefix}_seg.npy")
        # Check if FOV has a parent plate with seg path
        elif fov.seg_path is None and fov.get_parent() is not None and fov.get_parent().get_parent() is not None:
            seg_path = os.path.join(fov.get_parent().get_parent().output_dir, f"{fov.prefix}_seg.npy")
        # DEFAULT - export in same directory as FOV
        else:
            seg_path = os.path.join(fov.parent_path, f"{fov.prefix}_seg.npy")

        fov.set_seg_path(seg_path)
        return seg_path

class ThreeChannelCellposeSegmentor(DefaultCellposeSegmentor):
    def __init__(self, model_path: str, params: dict = {}, seg_chan1: str = "FITC", seg_chan2: str = "Cyan", seg_chan3: str = "DAPI", output_path: str = "", channel_axis: int = -1, override=False):
        """Class for segmenting cells using Cellpose model.

        Args:
            params (dict, optional): Parameters of the model. Defaults to {}.
            seg_chan1 (str, optional): Primary channel for segmentation. Defaults to "Cyan".
            seg_chan2 (str, optional): Secondary channel for segmentation. Defaults to "DAPI".
            seg_chan3 (str, optional): Tertiary channel for segmentation. Defaults to "FITC".
            override (bool, optional): Override existing file masks or not. True will always resegment the FOV, False will use existing masks if they exist. Defaults to False.
        """
        eval_params = {
            'flow_threshold': 0.7,
            'cellprob_threshold': -3,
        }
        
        self.params = eval_params
        warnings.warn(f"Got the following kwargs for eval: {self.params}. ThreeChannelCellposeSegmentor does not check for valid parameters. Please ensure that the parameters are valid for the model.")

        self._model = models.CellposeModel(gpu=True, pretrained_model=model_path, device=torch.device('cuda'), diam_mean=100, nchan=3)
        self.model_path = model_path
        self.seg_chan1 = seg_chan1
        self.seg_chan2 = seg_chan2
        self.seg_chan3 = seg_chan3
        self.suffixes = [seg_chan1, seg_chan2, seg_chan3]
        self.channels = None # Cellpose takes None for 3 channels
        self.channel_axis = channel_axis
        self.outlines = None # previous outlines
        self.override = override
        self.output_path = output_path

    def get_seg_input(self, fov: FOV) -> np.ndarray:
        """Get segmentation input for FOV.

        Args:
            fov (FOV): FOV to get segmentation input for.

        Returns:
            np.ndarray: Segmentation input for FOV.
        """
        seg_input = np.dstack([
            fov.get_channel(self.seg_chan1),
            fov.get_channel(self.seg_chan2),
            fov.get_channel(self.seg_chan3)
        ])

        return seg_input

    def initialize(self):
        self._model = models.CellposeModel(gpu=True, pretrained_model=self.model_path, device=torch.device('cuda'), diam_mean=100, nchan=3)
