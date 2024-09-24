import warnings
import logging
import cv2
import mahotas.features as mhf
from paracell.improcess import ops
from paracell.analysis import CellAnalysisMixin, ImageAnalysisMixin
from paracell.paradata import Cell, FOV
import numpy as np

logger = logging.getLogger(__name__)

class TextureAnalysis(CellAnalysisMixin):
    prefix = 'TEXTURE'

    @classmethod
    def analyze_cell(cls, cell: Cell, fov: FOV) -> None:
        for chan_name in fov.channels.keys():
            # Crop to cell image
            # NOTE: We do not mask for texture analysis
            cropped_chan_image = ops.cropped_img(fov.get_channel(chan_name), cell.bbox)
            
            # Scale and convert image to uint8
            cropped_chan_image_uint8 = cv2.normalize(cropped_chan_image, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
            
            # Check if entire image is None
            if cropped_chan_image_uint8 is None:
                logger.warning(f'Channel {chan_name} is None for cell {cell.id}. Skipping.')
                
                # Replace with random noise from 0 to 1
                cropped_chan_image_uint8 = (np.ones_like(cropped_chan_image_uint8) * np.random.randint(0, 2)).astype('uint8')
            
            # Calculate Haralick texture features
            try:
                curr_haralick_features = mhf.haralick(cropped_chan_image_uint8, return_mean=True)
                # Add each feature set to cell statistics
                for i, feature in enumerate(curr_haralick_features):
                    cell.add_statistic(f'{cls.prefix}__{chan_name}_Haralick_Feature_{i}', feature)
            except ValueError as e:
                warnings.warn(f'Error calculating Haralick features for cell {cell._outline_idx} in channel {chan_name}. {e}')
                

            # Calculate parameter-free Threshold Adjacency Statistics (PFTAS)
            curr_pftas_features = mhf.pftas(cropped_chan_image_uint8)

            # Calculate Zernike moments
            curr_zernike_features = mhf.zernike_moments(cropped_chan_image_uint8, radius=cropped_chan_image_uint8.shape[0]//2, degree=8)

            for i, feature in enumerate(curr_pftas_features):
                cell.add_statistic(f'{cls.prefix}__{chan_name}_PFTAS_Feature_{i}', feature)
            
            for i, feature in enumerate(curr_zernike_features):
                cell.add_statistic(f'{cls.prefix}__{chan_name}_Zernike_Moment_{i}', feature)


class ColocalizationAnalysis(CellAnalysisMixin):
    # use cucim.skimage.colocalization to calculate colocalization using GPU
    pass

class LegacyMorphologyAnalysis(CellAnalysisMixin):
    pass

class IntensityDistributionAnalysis(CellAnalysisMixin):
    pass

class LegacyCompartmentAnalysis(CellAnalysisMixin):

    class CompartmentSegmentor:
        pass
    
    class DilateCompartmentSegmentor(CompartmentSegmentor):
        pass
    
    pass

class LegacyObjectAnalysis(CellAnalysisMixin):
    pass
