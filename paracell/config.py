"""
Data classes and utility for Paracell analysis and pseudolabelling config.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Literal, Union
from omegaconf import OmegaConf
from paracell.feature_extraction.analysis import CellAnalysisMixin


@dataclass
class SegmentationConfig:
    channels: List[str]
    # none defaults to cyto3
    seg_model_path: Optional[str]
    save_compressed: bool
    batch_size: int
    load_workers: int
    image_cell_diam: int


@dataclass
class IlluminationCorrectionConfig:
    use_illumcor: bool
    illumcor_model_path: Optional[str]
    illumcor_path: str


@dataclass
class AnalysisPipelineConfig:
    plate_name: str
    plate_type: Literal["chao_lab", "cell_painting"]
    image_dir: str
    output_dir: str
    # Defaults to our 5 main channels
    channels: Optional[List[str]]
    save_analysis_mode: Literal["append", "overwrite"]
    seg_override: bool
    quality_control: bool
    well_range: Tuple[int, Optional[int]]

    # for analysis and illumination correction}
    n_workers: int
    # none defaults to all
    analyses: Optional[Union[List[str], List[CellAnalysisMixin]]]

    illumination_correction_config: IlluminationCorrectionConfig
    segmentation_config: SegmentationConfig


def load_analysis_config(config_path: str) -> AnalysisPipelineConfig:
    config = OmegaConf.load(config_path)
    return config
