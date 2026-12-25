"""Virtual Cell Painting translation (label-free brightfield -> 5-channel fluorescence)."""

from paracell.virtual_staining.inference import (
    ChannelStrategy,
    TileMode,
    VirtualCPTranslator,
)
from paracell.virtual_staining.losses import VirtualCPLoss, compute_batch_ssim_pearson
from paracell.virtual_staining.models import (
    DEFAULT_BF_INPUT_CHANNELS,
    DEFAULT_VIRTUAL_CP_CHANNELS,
    VirtualCPUNet,
)
from paracell.virtual_staining.train import (
    PairedPatchDataset,
    VirtualCPTrainConfig,
    load_paired_npz_dataset,
    train_virtual_cp,
)

__all__ = [
    "DEFAULT_BF_INPUT_CHANNELS",
    "DEFAULT_VIRTUAL_CP_CHANNELS",
    "VirtualCPUNet",
    "VirtualCPLoss",
    "compute_batch_ssim_pearson",
    "TileMode",
    "ChannelStrategy",
    "VirtualCPTranslator",
    "VirtualCPTrainConfig",
    "PairedPatchDataset",
    "load_paired_npz_dataset",
    "train_virtual_cp",
]
