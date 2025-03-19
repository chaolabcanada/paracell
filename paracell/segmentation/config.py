import torch
from typing import Optional, Tuple
import torch
from typing import Optional, Tuple
from dataclasses import dataclass
from omegaconf import OmegaConf

@dataclass
class PathsConfig:
    train_dir: str
    validation_dir: str
    model_save_path: str
    tensorboard_dir: str
    image_suffix: str
    mask_suffix: str
    image_suffix: str
    mask_suffix: str


@dataclass
class ModelConfig:
    name: str
    name: str
    cell_diameter: int
    pretrained_model_path: Optional[str]
    pretrained_model_path: Optional[str]


@dataclass
class TrainingConfig:
    learning_rate: float
    batch_size: int
    batch_size: int
    n_epochs: int
    normalize: bool
    resize: Optional[Tuple[int, int]]
    n_workers: int
    normalize: bool
    resize: Optional[Tuple[int, int]]
    n_workers: int
    save_every: int
    device: str
    device: str


@dataclass
class CellposeTrainConfig:
    paths: PathsConfig
    model: ModelConfig
    training: TrainingConfig


def get_config(config_path: str) -> CellposeTrainConfig:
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