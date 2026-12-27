"""Virtual Cell Painting translation (label-free brightfield -> 5-channel fluorescence).

Implements modular neural training and inference for predicting multiplexed Cell Painting
fluorescence channels (``Mito``, ``AGP``, ``RNA``, ``ER``, ``DNA``) directly from
transmitted-light brightfield Z-stacks and Transport-of-Intensity Digital Phase Contrast
(TIE-DPC) inputs.

References
----------

* Cross-Zamirski, J. O., Mouchet, E., Williams, G., Schönlieb, C.-B., Turkki, R., &
  Wang, Y. (2022). Label-free prediction of cell painting from brightfield images.
  *Scientific Reports*, 12, 10001. https://doi.org/10.1038/s41598-022-12914-x
* Cross-Zamirski, J. O., Williams, G., Mouchet, E., Schönlieb, C.-B., Turkki, R., &
  Wang, Y. (2023). Class-guided image-to-image diffusion: cell painting from brightfield
  images with class labels. *Proc. IEEE/CVF ICCV Workshops*, 3800-3809.
  https://doi.org/10.1109/ICCVW60793.2023.00411
* Christiansen, E. M., Yang, S. J., Ando, D. M., et al. (2018). In silico labeling:
  predicting fluorescent labels in unlabeled images. *Cell*, 173(3), 792-803.e19.
  https://doi.org/10.1016/j.cell.2018.03.040
* Ounkomol, C., Seshamani, S., Maleckar, M. M., Collman, F., & Johnson, G. R. (2018).
  Label-free prediction of three-dimensional fluorescence images from transmitted-light
  microscopy. *Nature Methods*, 15(11), 917-920. https://doi.org/10.1038/s41592-018-0111-2
* Bray, M.-A., Singh, S., Han, H., et al. (2016). Cell Painting, a high-content
  image-based assay for morphological profiling using multiplexed fluorescent dyes.
  *Nature Protocols*, 11(9), 1757-1774. https://doi.org/10.1038/nprot.2016.105
"""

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
