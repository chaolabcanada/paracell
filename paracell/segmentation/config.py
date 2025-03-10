from dataclasses import dataclass
from omegaconf import OmegaConf

@dataclass
class PathsConfig:
    train_dir: str
    validation_dir: str
    model_save_path: str
    tensorboard_dir: str


@dataclass
class ModelConfig:
    model_name: str
    cell_diameter: int


@dataclass
class TrainingConfig:
    learning_rate: float
    n_epochs: int
    save_every: int
    normalize: bool


@dataclass
class CellposeTrainConfig:
    paths: PathsConfig
    model: ModelConfig
    training: TrainingConfig


def get_config(config_path: str) -> CellposeTrainConfig:
    config = OmegaConf.load(config_path)
    return CellposeTrainConfig(**config)
