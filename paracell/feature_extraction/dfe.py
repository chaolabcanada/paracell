"""Deep Feature Extraction analysis module."""

import logging
from typing import Optional, List
import warnings
import cv2
import numpy as np
import torch
from torchvision import transforms
from paracell.feature_extraction.analysis import CellAnalysisMixin, ImageAnalysisMixin
from paracell.feature_extraction.crop import CropGenerator
from paracell.paradata import Cell, FOV
from paracell.improcess import ops, debug
from paracell.improcess.ops import RGBColor
from paracell.paralog import get_paralogger


class DINOv2Singleton:
    _model: torch.nn.Module = None
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def get_device(cls):
        return cls._device

    @classmethod
    def get_model(cls):
        if cls._model is None:
            warnings.filterwarnings("ignore", message="xFormers is available.*")
            cls._model = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vitl14",
                verbose=False
            )
            cls._model.to(cls._device)
            cls._model.share_memory()
        return cls._model

    @classmethod
    def deallocate_model(cls):
        if cls._model is not None:
            del cls._model
            cls._model = None


class DINOV2FeatureExtractor(CellAnalysisMixin, ImageAnalysisMixin):
    """Singleton class for extracting deep features from images using DINO architecture."""
    name = 'DINOv2'
    prefix = 'DINO'

    def __init__(self, crop_generator: Optional[CropGenerator] = None):
        # Define required transformations
        # Should be the same as DINOV2 training transforms
        # https://github.com/facebookresearch/dino/blob/main/eval_image_retrieval.py

        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

        self._batch_transforms = transforms.Compose(
            [normalize]
        )

        self._resize_transforms = transforms.Compose(
            [transforms.ToTensor(), transforms.Resize(size=224)]
        )

        # TODO: Implement cell_processing_channels in paradata.py to store processed/cropped channels for reuse in multiple analyses
        # TODO: Implement support from all Croppers in crop.py
        self.crop_generator = crop_generator

    def get_transformed_batch(self, images: List[np.ndarray]) -> torch.Tensor:
        images = [self._resize_transforms(im) for im in images]
        return self._batch_transforms(torch.stack(images))

    def extract_features(self, images: List[np.ndarray]) -> np.ndarray:
        model = DINOv2Singleton.get_model()

        # Preprocess image
        input_image = self.get_transformed_batch(images).to(
            DINOv2Singleton.get_device(), dtype=torch.float32
        )

        # Extract features
        with torch.no_grad():
            # Perform feature extraction on transformed image
            dino_embeddings = model(input_image)

            # flatten to 1D array
            embeddings = np.array(dino_embeddings.cpu().numpy())

            return embeddings

    def analyze_image(self, fov: FOV):
        if fov.is_channels_loaded():
            for chan_name, chan_image in fov.channels.items():
                # repeat each channel to become grayscale 3-chan image
                chan_stacked = np.stack((chan_image,) * 3, axis=-1)

                # perform feature extraction
                img_embeddings = self.extract_features([chan_stacked])[0]

                # add to fov statistics
                for i, emb in enumerate(img_embeddings):
                    fov.add_statistic(f"{self.prefix}__{chan_name}_Chan_Feature_{i+1}", emb)

    def analyze_cell(self, cell: Cell, fov: FOV):
        logger = get_paralogger()

        # create requisite preprocessed FOV images
        for chan_name, chan_image in fov.channels.items():
            if fov.is_processed_channel(plabel="float32", channel=chan_name):
                continue

            img_float32 = (chan_image / 65535.0).astype(np.float32)
            fov.add_processed_channel(
                plabel="float32", channel=chan_name, arr=img_float32
            )

        channel_images = []

        for chan_name in fov.channels.keys():
            chan_image = fov.get_processed_channel(plabel="float32", channel=chan_name)

            # crop to cell boundaries and mask it
            cell_chan_image = ops.cropped_img(chan_image, cell.bbox) * cell.mask

            # repeat each channel to become grayscale 3-chan image
            chan_stacked = np.stack((cell_chan_image,) * 3, axis=-1)

            # turn into square crop
            centred_cell_image = ops.centre_paste(chan_stacked, chan_stacked, "dynamic")

            if logger.isEnabledFor(logging.DEBUG):
                debug.print_image_statistics(
                    cell_chan_image,
                    f"cell_chan_image - Cell {cell.outline_idx}__{chan_name}",
                    logger
                )
                debug.print_image_statistics(
                    chan_stacked, f"chan_stacked - Cell {cell.outline_idx}__{chan_name}",
                    logger
                )
                debug.print_image_statistics(
                    centred_cell_image,
                    f"centred_cell_image - Cell {cell.outline_idx}__{chan_name} - Single Channel",
                    logger
                )

            channel_images.append(centred_cell_image)

        if channel_images:
            # perform feature extraction
            img_embeddings = self.extract_features(channel_images)

            # add to cell statistics
            for embeddings, chan_name in zip(img_embeddings, fov.channels.keys()):
                for i, emb in enumerate(embeddings):
                    cell.add_statistic(f"{self.prefix}__{chan_name}_Feature_{i+1}", emb)


class RGBDINOv2FeatureExtractor(DINOV2FeatureExtractor):
    # Merge given channels using RGB false colormapping (LUT)
    # Then extract features using DINOv2 model

    name = 'RGBDINOv2'
    prefix = 'RGBDINO'

    def __init__(self):
        self.chao_lab_colour_dict = {
            "DAPI": RGBColor.BLUE,
            "Cyan": RGBColor.GREEN,
            "FITC": RGBColor.RED,
            "Cy3": RGBColor.RED,
            "Cy5": RGBColor.MAGENTA,
        }
        self.cell_painting_colour_dict = {
            "DNA": RGBColor.BLUE,
            "AGP": RGBColor.GREEN,
            "Mito": RGBColor.RED,
            "ER": RGBColor.RED,
            "RNA": RGBColor.MAGENTA,
        }
        super().__init__()

    def analyze_cell(self, cell: Cell, fov: FOV) -> None:
        logger = get_paralogger()

        colour_dict = (self.chao_lab_colour_dict if "DAPI" in fov.channels.keys()
                       else self.cell_painting_colour_dict)

        for k in fov.channels.keys():
            if k not in colour_dict.keys():
                logger.warning(
                    "Channel %s not mapped to colour for RGB DINO feature extraction. Skipping.",
                    k
                )
        ims = []

        # create requisite preprocessed FOV images
        for chan_name, chan_image in fov.channels.items():
            if fov.is_processed_channel(plabel="float32", channel=chan_name):
                continue

            img_float32 = (chan_image / 65535.0).astype(np.float32)
            fov.add_processed_channel(
                plabel="float32", channel=chan_name, arr=img_float32
            )

        for chan_name in colour_dict.keys():
            if not fov.is_processed_channel(plabel="float32", channel=chan_name):
                logger.warning(
                    "Missing required channel %s for RGB DINO feature extraction. Skipping feature extraction on FOV %s.",
                    chan_name, fov.prefix
                )

                return

            chan_image = fov.get_processed_channel(plabel="float32", channel=chan_name)
            curr_colour = colour_dict[chan_name]

            # crop to cell boundaries and mask the channel
            cell_chan_image = ops.cropped_img(chan_image, cell.bbox) * cell.mask

            # Get colored image
            coloured_im = ops.colour_image(cell_chan_image, curr_colour.value)
            ims.append(coloured_im)

        # Create composite image
        composite_im = ops.get_composite(ims)

        # paste into centre of image
        centred_cell_image = ops.centre_paste(composite_im, composite_im, "dynamic")
        composite_im_uint8 = cv2.normalize(
            centred_cell_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
        ).astype(np.uint8)

        if logger.isEnabledFor(logging.DEBUG):
            debug.print_image_statistics(
                centred_cell_image, f"Cell {cell.outline_idx} - centred_cell_image - RGB",
                logger
            )
            debug.print_image_statistics(
                composite_im_uint8, f"Cell {cell.outline_idx} - composite_im_uint8 - RGB",
                logger
            )

        # Perform feature extraction on composite
        img_embeddings = self.extract_features([composite_im_uint8])[0]

        # add to cell statistics
        for i, emb in enumerate(img_embeddings):
            cell.add_statistic(f"{self.prefix}__Feature_{i+1}", emb)
