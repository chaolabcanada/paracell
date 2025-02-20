"""
Data classes for the configs in the config file and
helper methods to load them with defaults.
"""
import os
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from omegaconf import OmegaConf


# TODO: Refactor paracell too.
@dataclass
class IlluminationCorrectionConfig():
    """Configuration for illumination correction."""
    use_illumcor: bool
    illumcor_model_path: str
    illumcor_path: str


@dataclass
class RunConfig:
    """Configuration per plate for running the pipeline."""
    raw_image_path: str
    base_path: str
    no_gfp_wells: List[str]
    plate_name: str
    train_dir: str
    test_dir: str
    illumination_correction_config: IlluminationCorrectionConfig


@dataclass
class PseudolabelConfig:
    """Configuration for general pseudolabelling."""
    seg_chan1: str
    seg_chan2: str
    no_gfp_threshold: float
    save_cl_flows: bool
    save_gui_data: bool


@dataclass
class FileProcessingConfig:
    """Configuration for the generation of the output,
    (ie train, test, holdout and merged) files and images."""
    red_suffix: str
    green_suffix: str
    blue_suffix: str
    train_split: float
    test_split: float
    holdout_split: float


@dataclass
class CellposeConfig:
    """Configuration for cellpose.

    Attributes:
        -  channels_mode
            - MODE 0: 3 channel training (channels=None)
            - MODE 1: 2 channel training
            - MODE 2: 3 channel training (EXPERIMENTAL)
    """
    channels_mode: int
    model_name: str
    n_epochs: int
    min_train_masks: int
    diam_mean: int

    # paths
    model_save_path: str
    pretrained_model: Optional[str]
    learning_rate: float
    save_every: int


@dataclass
class Config:
    """Config for the pseudolabelliong pipeline.
    Represents the loaded version of the yaml file."""
    run_paracell: bool
    run_pseudolabel: bool
    run_train: bool

    default_missing_run_properties: Optional[bool]

    runs: List[RunConfig]

    n_jobs: int
    channels: List[str]
    tensorboard_dir: str
    cellpose: CellposeConfig
    fileprocessing: FileProcessingConfig
    pseudolabel: PseudolabelConfig


def add_property(data: Dict[str, Any], key: str, default_value: Any, str_default_is_default: bool = True):
    """Sets a property to its default value if it does not exist or is None.

    Args:
        data (Dict[str, Any]): The dictionary to add the property to.
        key (str): The key of the property.
        default_value (Any): The value of the property.
        str_default_is_default (bool): If true, "default" is considered as None.
    """
    if (key not in data) or (data[key] is None) or (str_default_is_default and data[key] == "default"):
        data[key] = default_value


def load_config(config_path: str) -> Config:
    """Loads the config.yaml file for the pseudolabelling pipeline.

    Args:
        config_path (str): Path to the config.yaml file.
    Returns:
        Config: The loaded config.
    """

    config = OmegaConf.load(config_path)

    add_defaults = ("default_missing_run_properties" in config and
                    config.default_missing_run_properties)

    if not add_defaults:
        # TODO: maybe in the future add error handling to ensure the config is valid.
        return config

    # Add defaults to the runs config.
    for i, run in enumerate(config.runs):
        if not run.raw_image_path or not run.base_path:
            raise ValueError(
                f"Run at index {i} is missing required property raw_image_path or base_path."
            )

        base_path = run.base_path

        add_property(run, "plate_name", os.path.basename(base_path) + "_for_pseudolabelling")
        add_property(run, "train_dir", os.path.join(base_path, "train"))
        add_property(run, "test_dir", os.path.join(base_path, "test"))

        illum_cor_default = IlluminationCorrectionConfig(
            use_illumcor=True,
            illumcor_model_path="default",
            illumcor_path="default"
        )
        add_property(run, "illumination_correction_config", illum_cor_default)
        illum_cor = run.illumination_correction_config
        add_property(illum_cor, "use_illumcor", True)
        add_property(illum_cor, "illumcor_path", os.path.join(base_path, "illumcor"))
        add_property(illum_cor, "illumcor_model_path", os.path.join(illum_cor.illumcor_path, "illumcor_funcs.npy"))

        # Set up the no gfp wells.
        # Input can be a str separated by , or a list of str
        no_gfp_wells = run.no_gfp_wells if "no_gfp_wells" in run else []
        if type(no_gfp_wells) is str:
            no_gfp_wells = no_gfp_wells.split(",")
        elif no_gfp_wells is None:
            no_gfp_wells = []
        run.no_gfp_wells = no_gfp_wells

    return config
