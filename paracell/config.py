"""
Data classes and utility for Paracell analysis and pseudolabelling config.
"""

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, List, Literal, Optional, Tuple, Union

from omegaconf import OmegaConf, dictconfig, listconfig

from paracell.feature_extraction.analysis import CellAnalysisMixin

PlateType = Literal["chao_lab", "cell_painting", "generic", "auto"]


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
class VirtualStainingConfig:
    """Optional label-free brightfield -> Virtual Cell Painting configuration.

    Disabled by default (``enabled=False``) so all existing fluorescence pipeline
    configurations remain 100% unchanged.
    """

    enabled: bool = False
    checkpoint_path: Optional[Union[str, List[str]]] = None
    hf_repo_id: Optional[str] = None
    hf_filename: Optional[str] = None
    encoder_name: str = "resnet34"
    input_channels: List[str] = field(default_factory=lambda: ["HighZBF", "Brightfield", "LowZBF"])
    output_channels: List[str] = field(default_factory=lambda: ["Mito", "AGP", "RNA", "ER", "DNA"])
    use_tie_dpc: bool = True
    tile_mode: Literal["quadrant", "tiled_blend", "full"] = "tiled_blend"
    tile_size: int = 256
    tile_overlap: int = 64
    batch_size: int = 32
    work_size: Optional[int] = None
    channel_strategy: Literal["replace", "append"] = "replace"
    output_prefix: str = "Virt_"
    save_virtual_tiffs: bool = False
    virtual_tiff_dir: Optional[str] = None
    restore_orig_shape: bool = True

    def __post_init__(self):
        if self.tile_mode not in ("quadrant", "tiled_blend", "full"):
            raise ValueError(
                f"tile_mode must be 'quadrant', 'tiled_blend', or 'full'; got {self.tile_mode!r}"
            )
        if self.channel_strategy not in ("replace", "append"):
            raise ValueError(
                f"channel_strategy must be 'replace' or 'append'; got {self.channel_strategy!r}"
            )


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
    # Optional brightfield / Virtual Cell Painting extensions (all disabled/defaulted for
    # strict backwards compatibility with existing fluorescence pipeline configs).
    virtual_staining_config: Optional[VirtualStainingConfig] = None
    fov_channel_mode: Literal["bag_of_channels", "rgb_triplet"] = "bag_of_channels"
    fov_rgb_channels: Optional[List[str]] = None
    fov_include_global: bool = True

    def __post_init__(self):
        from paracell.utils.sharding import validate_shard

        validate_shard(int(self.shard_idx), int(self.num_shards))
        if self.embedding_mode not in ("single_cell", "fov", "both"):
            raise ValueError(
                f"embedding_mode must be 'single_cell', 'fov', or 'both'; got {self.embedding_mode!r}"
            )
        if self.fov_channel_mode not in ("bag_of_channels", "rgb_triplet"):
            raise ValueError(
                f"fov_channel_mode must be 'bag_of_channels' or 'rgb_triplet'; got {self.fov_channel_mode!r}"
            )
        if isinstance(self.virtual_staining_config, (dict, dictconfig.DictConfig)):
            vs_dict = (
                OmegaConf.to_container(self.virtual_staining_config, resolve=True)
                if isinstance(self.virtual_staining_config, dictconfig.DictConfig)
                else dict(self.virtual_staining_config)
            )
            self.virtual_staining_config = VirtualStainingConfig(**vs_dict)


def clean_dataclass_export(obj: Any) -> Any:
    """Recursively converts dataclass to plain dict

    This is designed to convert configs loaded with omegaconf
    into plain dicts.
    """
    if isinstance(obj, dictconfig.DictConfig):
        obj = OmegaConf.to_container(obj, resolve=True)

    if is_dataclass(obj):
        result = {}
        for dc_field in fields(obj):
            value = getattr(obj, dc_field.name)
            # Skip private/internal fields and None values
            if not dc_field.name.startswith("_") and value is not None:
                result[dc_field.name] = clean_dataclass_export(value)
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
