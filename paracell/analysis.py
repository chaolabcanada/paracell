from abc import ABC, abstractmethod
from collections import OrderedDict
import numpy as np
from paradata import Plate, FOV, Cell
from improcess import ops

class Analysis(ABC):
    @abstractmethod
    def analyze_cell(self, cell: Cell, fov: FOV):
        """Theoretically, calls to analyze individual cells would require reference
        to the parent image (needs to load the file)"""
        pass

    @abstractmethod
    def analyze_image(self, fov: FOV):
        pass


class ImageAnalysisMixin(ABC):
    @abstractmethod
    def analyze_image(self, cell: Cell, fov: FOV):
        pass


class CellAnalysisMixin(ABC):
    @abstractmethod
    def analyze_cell(self, fov: FOV):
        pass

class CropGenerator(ABC):
    """Generates cropped cell image for all 5 channels.
    """
    @abstractmethod
    def generate_crop(self, cell: Cell, fov: FOV) -> np.ndarray:
        pass

class CentreCropGenerator(CropGenerator):
    # generate crop based on centre of cell + some padding
    def generate_crop(self, cell: Cell, fov: FOV, crop_hw: int) -> OrderedDict:
        """Generate crop based on centre of cell + some padding.

        Args:
            cell (Cell): Cell whose image will be cropped.
            fov (FOV): Parent FOV of the cell.
            crop_hw (int): Height/width of the cell.

        Returns:
            np.ndarray: Cropped cell image.
        """
        if crop_hw % 2 != 0:
            raise ValueError("Crop of the cell must be an even number.")

        # Define the centre of the cell
        x1, y1, x2, y2 = cell.bbox

        cX = (x1 + x2) // 2
        cY = (y1 + y2) // 2

        # Expand outwards
        d = crop_hw / 2

        dx1 = cX - d
        dx2 = cX + d
        dy1 = cY - d
        dy2 = cY + d

        # New coords
        d_coords = (dx1, dy1, dx2, dy2)

        # Warn if any of the coords are out of bounds
        if ops.is_indexable(d_coords, fov.get_channel()):
            cropped_cell_chan_imgs = ops.get_cropped_cell_chan_imgs(d_coords, fov.channels.items())

        return cropped_cell_chan_imgs

class CanvasCropGenerator(CropGenerator):
    def generate_crop(self, cell: Cell, fov: FOV, crop_hw: int) -> OrderedDict:
        """Generate crop of cell based on cell (masked), pasted into a square empty canvas.

        Args:
            cell (Cell): Cell whose image will be cropped.
            fov (FOV): Parent FOV of the cell.
            crop_hw (int): Height/width of the blank canvas (square).

        Returns:
            np.ndarray: Cropped cell image.
        """
        # get cell * mask
        cell_mask = cell.mask
        canvas = np.zeros((crop_hw, crop_hw))
        cell_chan_dict = OrderedDict()

        for chan_name, chan_image in fov.channels.items():
            cell_chan_image = ops.cropped_img(cell.bbox, chan_image) # crop FOV to cell boundaries
            masked_cell_chan_image = cell_mask * cell_chan_image # get part of cell within segmentation mask

            cell_chan_dict[chan_name] = ops.centre_paste(masked_cell_chan_image, canvas, mode='static')

        return cell_chan_dict

    # paste cell (masked) into empty square canvas
    pass

class LegacyCropGenerator(CropGenerator):
    # crop based on bounding box + padding (for smallest side)

    def generate_crop(self, cell: Cell, fov: FOV) -> OrderedDict:
        """Generate crop of each cell based on old parameters (expand cell crop to become square)

        Args:
            cell (Cell): Cell to be cropped.
            fov (FOV): Parent FOV of the cell.

        Returns:
            OrderedDict: Maps channel name to cropped cell channel images. {chan_name: cropped_chan_img}
        """
        sq_bbox = ops.expand_sqcrop(cell.bboxes, 1)
        cropped_binary_cell_fill = ops.cropped_img(sq_bbox, cell.mask)
        
        cell_chan_dict = OrderedDict()

        for chan_name, chan_image in fov.channels.items():
            cropped_chan = ops.cropped_img(sq_bbox, img=chan_image) * cropped_binary_cell_fill
            cell_chan_dict[chan_name] = cropped_chan

        return cell_chan_dict

class BasicImageFeatureAnalysis(ImageAnalysisMixin, CellAnalysisMixin):
    @classmethod
    def analyze_image(cls, fov: FOV):
        if fov.is_channels_loaded():
            for chan_name, chan_image in fov.channels.items():
                fov.add_statistic(f"{chan_name}_mean_intensity", np.mean(chan_image))
                fov.add_statistic(f"{chan_name}_std_intensity", np.std(chan_image))
                fov.add_statistic(f"{chan_name}_total_intensity", np.sum(chan_image))

    @classmethod
    def analyze_cell(cls, cell: Cell, fov: FOV):
        for chan_name, chan_image in fov.channels.items():
            # crop to cell boundaries
            cell_chan_image = ops.cropped_img(cell.bbox, chan_image)

            # calculate and add statistics
            cell.add_statistic(f"{chan_name}_mean_intensity", np.mean(cell_chan_image))
            cell.add_statistic(f"{chan_name}_std_intensity", np.std(cell_chan_image))
            cell.add_statistic(f"{chan_name}_total_intensity", np.sum(cell_chan_image))


class HybridFeatureAnalysis(ImageAnalysisMixin, CellAnalysisMixin):
    def analyze_image(self, fov):
        print("f")

    def analyze_cell(self, fov, cell):
        print("a")
