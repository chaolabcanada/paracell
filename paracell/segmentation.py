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

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

class Segmentor(ABC):
    @abstractmethod
    def get_seg_masks(self, fov: FOV) -> List[np.ndarray]:
        pass
    
    @abstractmethod
    def is_loaded(self) -> bool:
        pass

    @classmethod
    @abstractmethod
    def seg_masks_from_file(self, seg_path: str) -> List[np.ndarray]:
        pass
    
    @classmethod
    @abstractmethod
    def get_seg_path(self, fov: FOV) -> str:
        pass

class DefaultCellposeSegmentor(Segmentor):
    def __init__(self, params: dict = {}, seg_chan1: str = "Cyan", seg_chan2: str = "DAPI", output_path: str = "", override=False):
        """Class for segmenting cells using Cellpose model.

        Args:
            params (dict, optional): Parameters of the model. Defaults to {}.
            seg_chan1 (str, optional): Membrane (primary) channel for segmentation. Defaults to "Cyan".
            seg_chan2 (str, optional): Nuclear (secondary) channel for segmentation. Defaults to "DAPI".
            override (bool, optional): Override existing file masks or not. True will always resegment the FOV, False will use existing masks if they exist. Defaults to False.
        """
        if params != {}:
            warnings.warn("DefaultCellposeSegmentor does not accept parameters. Write another segmentor class if you want to pass in parameters!")

        self._model = models.CellposeModel(gpu=True, model_type="cyto3", device=torch.device('cuda'))
        self.seg_chan1 = seg_chan1
        self.seg_chan2 = seg_chan2
        self.outlines = None # previous outlines
        self.override = override
        self.output_path = output_path

    def is_loaded(self) -> bool:
        return self._model is not None

    def bulk_segment_fovs(self, label: str, fovs: List[FOV], parent_path: str, divider: str = "--3D Decon_", suffixes: list = ["Cyan", "DAPI"]):
        load_tstart = datetime.now()
        seg_inputs = []
        for fov in fovs:
            # load channels
            fov.load_channels(parent_path=parent_path, divider=divider, suffixes=suffixes)

            # create seg input
            seg_input = np.dstack([
                fov.get_channel(self.seg_chan1),
                fov.get_channel(self.seg_chan2),
                np.zeros_like(fov.channels[self.seg_chan1])
            ])

            seg_inputs.append(seg_input)
        load_tend = datetime.now()
        load_tdelta = load_tend - load_tstart
        print(f"[{label}] Loaded {len(fovs)} FOVs in {load_tdelta}")

        seg_tstart = datetime.now()
        masks, flows, styles = self._model.eval(
            seg_inputs,
            channels=[0, 1],
            diameter=85,
            batch_size=512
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


    def segment_fov(self, fov: FOV) -> List[np.ndarray]:
        # Get current time for logging
        tstart = datetime.now()

        # Stack into 3 channel image, with red = seg_chan1, blue = seg_chan2, green = empty
        seg_input = np.dstack(
            [
                fov.get_channel(self.seg_chan1),
                fov.get_channel(self.seg_chan2),
                np.zeros_like(fov.channels[self.seg_chan1])
            ]
        )

        # Use Cellpose model to run segmentation on FOV images
        masks, flows, styles = self._model.eval(
            seg_input,
            channels=[0, 1],
            diameter=85,
            batch_size=256
        ) # masks, flows, styles

        outlines = utils.outlines_list(masks)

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

        return outlines

    def get_seg_masks(self, fov: FOV) -> List[np.ndarray]:
        """Segment cells in FOV using Cellpose model.

        Args:
            fov (FOV): FOV to be segmented
            seg_chan1 (str): Name of primary PM channel for segmentation.
            seg_chan2 (str): Name of secondary (nuclear) channel for segmentation.

        Returns:
            List[np.ndarray]: List of segmentation outlines for each cell in FOV.
        """
        # Ensure that the channels are loaded
        if not fov.is_channels_loaded():
            raise ValueError("Channels must be loaded before segmentation can be performed.")
        
        if not self.override:
            seg_path = self.get_seg_path(fov)
            if os.path.isfile(seg_path):
                self.outlines = self.seg_masks_from_file(seg_path)

                return self.outlines
            
        self.outlines = self.segment_fov(fov)

        if self.outlines is None:
            raise ValueError("Segmentation failed. Please check the input channels and try again.")

        return self.outlines

    @classmethod
    def get_dat(cls, seg_path: str) -> dict:
        dat = np.load(seg_path, allow_pickle=True).item()

        return dat

    def seg_masks_from_file(self, seg_path: str) -> List[np.ndarray]:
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