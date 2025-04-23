import yaml
from typing import Optional, Tuple, Any
from dataclasses import dataclass, is_dataclass, fields
import torch
from omegaconf import OmegaConf, dictconfig


@dataclass
class PathsConfig:
    train_dir: str
    validation_dir: str
    model_save_path: str
    image_suffix: str
    mask_suffix: str


@dataclass
class ModelConfig:
    name: str
    cell_diameter: int
    pretrained_model_path: Optional[str]


@dataclass
class TrainingConfig:
    learning_rate: float
    batch_size: int
    n_epochs: int
    normalize: bool
    resize: Optional[Tuple[int, int]]
    n_workers: int
    save_every: int
    eval_every: int
    device: str

    # Early stopping params
    early_stop: bool = False
    early_stop_metric: str = "AP50"
    early_stop_patience: int = 5
    early_stop_min_delta: float = 0.0


@dataclass
class CellposeTrainConfig:
    paths: PathsConfig
    model: ModelConfig
    training: TrainingConfig


def get_training_config(config_path: str) -> CellposeTrainConfig:
    """Loads a cellpose training config from a yaml file."""
    config = OmegaConf.load(config_path)
    config = CellposeTrainConfig(**config)

    # Default the device to cpu/cuda depending on availability.
    if (config.training.device is None or
        config.training.device == "default"):
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
        config.training.device = default_device

    # Make resize a tuple if it's not None.
    if config.training.resize is not None:
        config.training.resize = tuple(config.training.resize)

    return config


def clean_dataclass_export(obj: Any) -> Any:
    """Recursively converts dataclass to plain dict, filtering unwanted fields"""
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
    elif isinstance(obj, (list, tuple)):
        return [clean_dataclass_export(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: clean_dataclass_export(v) for k, v in obj.items()}
    else:
        return obj

def save_config(config: CellposeTrainConfig, save_path: str):
    """Saves a cellpose training config to a yaml file."""
    config_dict = clean_dataclass_export(config)
    with open(save_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)
