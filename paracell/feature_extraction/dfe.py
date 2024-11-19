"""Deep Feature Extraction analysis module."""

import logging
from typing import Optional
import cv2
import numpy as np
import torch
from torchvision import transforms

from feature_extraction.analysis import CellAnalysisMixin, ImageAnalysisMixin
from paracell.feature_extraction.crop import CropGenerator
from paracell.paradata import Cell, FOV, Well, Plate
from paracell.improcess import ops, debug
from paracell.improcess.ops import RGBColor

logger = logging.getLogger(__name__)


class DINOV2FeatureExtractor(CellAnalysisMixin, ImageAnalysisMixin):
    """Singleton class for extracting deep features from images using DINO architecture."""
    name = 'DINOv2'
    prefix = 'DINO'

    def __init__(self, crop_generator: Optional[CropGenerator] = None):
        self.model = None

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        # Define required transformations
        # Should be the same as DINOV2 training transforms
        # https://github.com/facebookresearch/dino/blob/main/eval_image_retrieval.py

        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

        self.transforms = transforms.Compose(
            [transforms.ToTensor(), transforms.Resize(size=224), normalize]
        )

        # TODO: Implement cell_processing_channels in paradata.py to store processed/cropped channels for reuse in multiple analyses
        # TODO: Implement support from all Croppers in crop.py
        self.crop_generator = crop_generator

    def load_model(self) -> torch.nn.Module:
        """Load the DINO model."""

        if self.model is None:
            self.model: torch.nn.Module = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vitl14"
            )
            self.model.to(self.device)

        return self.model

    def extract_features(self, image: np.ndarray) -> np.ndarray:
        if self.model is None:
            self.load_model()

        # Preprocess image
        preprocessed_image: torch.Tensor = self.transforms(image)
        input_image = preprocessed_image.unsqueeze(0).to(
            self.device, dtype=torch.float32
        )

        # Extract features
        with torch.no_grad():
            # Perform feature extraction on transformed image
            dino_embeddings = self.model(input_image)

            # flatten to 1D array
            embeddings = np.array(dino_embeddings[0].cpu().numpy())

            return embeddings

    def analyze_image(self, fov: FOV):
        if fov.is_channels_loaded():
            for chan_name, chan_image in fov.channels.items():
                # repeat each channel to become grayscale 3-chan image
                chan_stacked = np.stack((chan_image,) * 3, axis=-1)

                # perform feature extraction
                img_embeddings = self.extract_features(chan_stacked)

                # add to fov statistics
                for i, emb in enumerate(img_embeddings):
                    fov.add_statistic(f"DINOV2__{chan_name}_chan_feature_{i+1}", emb)

    def analyze_cell(self, cell: Cell, fov: FOV):
        # create requisite preprocessed FOV images
        for chan_name, chan_image in fov.channels.items():
            if fov.is_processed_channel(plabel="float32", channel=chan_name):
                continue

            img_float32 = (chan_image / 65535.0).astype(np.float32)
            fov.add_processed_channel(
                plabel="float32", channel=chan_name, arr=img_float32
            )

        for chan_name in fov.channels.keys():
            chan_image = fov.get_processed_channel(plabel="float32", channel=chan_name)

            # get cell mask
            masked_chan_image = chan_image * cell.mask

            # crop to cell boundaries
            cell_chan_image = ops.cropped_img(masked_chan_image, cell.bbox)

            # repeat each channel to become grayscale 3-chan image
            chan_stacked = np.stack((cell_chan_image,) * 3, axis=-1)

            # turn into square crop
            centred_cell_image = ops.centre_paste(chan_stacked, chan_stacked, "dynamic")

            # create uint8 version for visualization (model will get float32 version)
            centred_cell_image_uint8 = cv2.normalize(
                centred_cell_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
            ).astype(np.uint8)

            debug.print_image_statistics(
                masked_chan_image,
                f"masked_chan_image - Cell {cell.outline_idx}__{chan_name}",
            )
            debug.print_image_statistics(
                cell_chan_image,
                f"cell_chan_image - Cell {cell.outline_idx}__{chan_name}",
            )
            debug.print_image_statistics(
                chan_stacked, f"chan_stacked - Cell {cell.outline_idx}__{chan_name}"
            )
            debug.print_image_statistics(
                centred_cell_image,
                f"centred_cell_image - Cell {cell.outline_idx}__{chan_name} - Single Channel",
            )

            # output image into sandbox
            cv2.imwrite(
                f"/mnt/FNX/paracell2_outputs/Sandbox/cv2_outputs/SingChan/FOV_{fov.prefix}__CELL_{cell.outline_idx}_{chan_name}.png",
                centred_cell_image_uint8,
            )

            # perform feature extraction
            img_embeddings = self.extract_features(centred_cell_image)

            # add to cell statistics
            for i, emb in enumerate(img_embeddings):
                cell.add_statistic(f"DINO__{chan_name}_feature_{i+1}", emb)


class RGBDINOv2FeatureExtractor(DINOV2FeatureExtractor):
    # Merge given channels using RGB false colormapping (LUT)
    # Then extract features using DINOv2 model

    name = 'RGBDINOv2'
    prefix = 'RGBDINO'

    def __init__(self):
        self.colour_dict = {
            "DAPI": RGBColor.BLUE,
            "Cyan": RGBColor.GREEN,
            "FITC": RGBColor.RED,
            "Cy3": RGBColor.RED,
            "Cy5": RGBColor.MAGENTA,
        }
        super().__init__()

    def analyze_cell(self, cell: Cell, fov: FOV) -> None:
        for k in fov.channels.keys():
            if k not in self.colour_dict.keys():
                raise ValueError(
                    f"Channel {k} not mapped to colour for RGB DINO feature extraction."
                )
        ims = []

        # create requisite preprocessed FOV images
        for chan_name, chan_image in fov.channels.items():
            img_float32 = (chan_image / 65535.0).astype(np.float32)
            fov.add_processed_channel(
                plabel="float32", channel=chan_name, arr=img_float32
            )

        for chan_name in fov.channels.keys():
            chan_image = fov.get_processed_channel(plabel="float32", channel=chan_name)
            curr_colour = self.colour_dict[chan_name]

            # multiply by mask
            masked_chan_image = chan_image * cell.mask

            # crop to cell boundaries
            cell_chan_image = ops.cropped_img(masked_chan_image, cell.bbox)

            # Get colored image
            coloured_im = ops.colour_image(cell_chan_image, curr_colour.value)
            ims.append(coloured_im)

        # Create composite image
        composite_im = ops.get_composite(ims)

        # paste into centre of image
        centred_cell_image = ops.centre_paste(composite_im, composite_im, "dynamic")
        debug.print_image_statistics(
            centred_cell_image, f"Cell {cell.outline_idx} - centred_cell_image - RGB"
        )
        composite_im_uint8 = cv2.normalize(
            centred_cell_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
        ).astype(np.uint8)

        # output image into sandbox
        debug.print_image_statistics(
            composite_im_uint8, f"Cell {cell.outline_idx} - composite_im_uint8 - RGB"
        )
        cv2.imwrite(
            f"/mnt/FNX/paracell2_outputs/Sandbox/cv2_outputs/RGB/FOV_{fov.prefix}__CELL_{cell.outline_idx}.png",
            composite_im_uint8,
        )

        # Perform feature extraction on composite
        img_embeddings = self.extract_features(composite_im_uint8)

        # add to cell statistics
        for i, emb in enumerate(img_embeddings):
            cell.add_statistic(f"RGBDINO_feature_{i+1}", emb)
