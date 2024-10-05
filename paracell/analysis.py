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


class CellAnalysisMixin(ABC):
    @abstractmethod
    def analyze_cell(self, cell: Cell, fov: FOV):
        pass


class ImageAnalysisMixin(ABC):
    @abstractmethod
    def analyze_image(self, fov: FOV):
        pass


class MorphologyAnalysis(CellAnalysisMixin):
    @classmethod
    def analyze_cell(cls, cell: Cell, fov: FOV):
        # location
        x1, y1, x2, y2 = cell.bbox
        cX = int((x1 + x2) / 2.0)
        cY = int((y1 + y2) / 2.0)
        cell.add_statistic("POSITION__cX", cX)
        cell.add_statistic("POSITION__cY", cY)
        cell.add_statistic("POSITION__x1", x1)
        cell.add_statistic("POSITION__y1", y1)
        cell.add_statistic("POSITION__x2", x2)
        cell.add_statistic("POSITION__y2", y2)

        # calculate area
        cell.add_statistic("MORPHOLOGY__Area", np.sum(cell._mask))
        cell.add_statistic("MORPHOLOGY__Perimeter", np.sum(cell._outline))
        cell.add_statistic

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
            # chan_image_masked = ops.get_masked_img(chan_image, cell.mask)
            cell_chan_image = ops.cropped_img(chan_image, cell.bbox)

            # calculate and add statistics
            cell.add_statistic(f"{chan_name}_mean_intensity", np.mean(cell_chan_image))
            cell.add_statistic(f"{chan_name}_std_intensity", np.std(cell_chan_image))
            cell.add_statistic(f"{chan_name}_total_intensity", np.sum(cell_chan_image))

class HybridFeatureAnalysis(ImageAnalysisMixin, CellAnalysisMixin):
    def analyze_image(self, fov):
        print("f")

    def analyze_cell(self, cell, fov):
        print("a")