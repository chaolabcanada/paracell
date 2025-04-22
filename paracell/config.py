"""
Data classes and utility for Paracell analysis and pseudolabelling config.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Literal, Union, Any
from dataclasses import dataclass, is_dataclass, fields
from omegaconf import OmegaConf, dictconfig, listconfig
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


def clean_dataclass_export(obj: Any) -> Any:
    """Recursively converts dataclass to plain dict
    
    This is designed to convert configs loaded with omegaconf
    into plain dicts.
    """
    if isinstance(obj, dictconfig.DictConfig):
        obj = OmegaConf.to_container(obj, resolve=True)

    if is_dataclass(obj):
        result = {}
        for field in fields(obj):
            value = getattr(obj, field.name)
            # Skip private/internal fields and None values
            if not field.name.startswith('_') and value is not None:
                result[field.name] = clean_dataclass_export(value)
        return result
    elif isinstance(obj, (list, tuple, listconfig.ListConfig)):
        return [clean_dataclass_export(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: clean_dataclass_export(v) for k, v in obj.items()}
    else:
        return obj


def load_analysis_config(config_path: str) -> AnalysisPipelineConfig:
    config = OmegaConf.load(config_path)
    return AnalysisPipelineConfig(**config)
