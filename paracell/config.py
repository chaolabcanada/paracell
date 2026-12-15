"""
Data classes and utility for Paracell analysis and pseudolabelling config.
"""

from dataclasses import dataclass, fields, is_dataclass
from typing import Any, List, Literal, Optional, Tuple, Union
from omegaconf import OmegaConf, dictconfig, listconfig
from paracell.feature_extraction.analysis import CellAnalysisMixin

PlateType = Literal["chao_lab", "cell_painting"]


@dataclass
class SegmentationConfig:
    channels: List[str]
    # none defaults to cyto3
    seg_model_path: Optional[str]
    save_compressed: bool
    batch_size: int
    load_workers: int
    image_cell_diam: int
    # "cellpose3" (default: cyto3 / 3ch custom model) or "cellpose_sam" (Cellpose v4 cpsam).
    seg_backend: str = "cellpose3"
    # Interpreter of an isolated cellpose>=4 env; only used when seg_backend == "cellpose_sam".
    external_python: Optional[str] = None


@dataclass
class IlluminationCorrectionConfig:
    use_illumcor: bool
    illumcor_model_path: Optional[str]
    illumcor_path: str


@dataclass
class AnalysisPipelineConfig:
    plate_name: str
    plate_type: PlateType
    image_dir: str
    output_dir: str
    # Defaults to our 5 main channels
    channels: Optional[List[str]]
    # "overwrite" recomputes all FOVs; "append" / "resume" skips completed FOVs and appends missing analyses.
    save_analysis_mode: Literal["append", "overwrite", "resume"]
    seg_override: bool
    quality_control: bool
    well_range: Tuple[int, Optional[int]]

    # for analysis and illumination correction}
    n_workers: int
    # none defaults to all
    analyses: Optional[Union[List[str], List[CellAnalysisMixin]]]

    illumination_correction_config: IlluminationCorrectionConfig
    segmentation_config: SegmentationConfig

    # Optional multi-process / multi-GPU sharding (e.g. one Slurm array task or one
    # GPU per shard). FOVs are split deterministically by ``fov_index % num_shards``.
    # The defaults reproduce the unsharded pipeline exactly.
    shard_idx: int = 0
    num_shards: int = 1
    # Embedding granularity: "single_cell" (default: Cellpose-SAM + per-cell classical/deep),
    # "fov" (segmentation-free whole-FOV/tiled foundation embeddings), or "both" (multiscale).
    embedding_mode: Literal["single_cell", "fov", "both"] = "single_cell"
    fov_tile_grid: int = 2

    def __post_init__(self):
        from paracell.utils.sharding import validate_shard
        validate_shard(int(self.shard_idx), int(self.num_shards))
        if self.embedding_mode not in ("single_cell", "fov", "both"):
            raise ValueError(
                f"embedding_mode must be 'single_cell', 'fov', or 'both'; got {self.embedding_mode!r}"
            )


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
