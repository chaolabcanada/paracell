# Third-Party Dependencies and Model Weights

Paracell source code is released under the **BSD 3-Clause License** (see [`LICENSE`](./LICENSE)).

## Python Dependencies

| Package(s) | Scope | License |
| --- | --- | --- |
| `cellpose`, `numpy`, `scipy`, `pandas`, `scikit-image`, `scikit-learn`, `omegaconf`, `roifile` | Core / `train` | BSD-3-Clause |
| `mahotas`, `natsort`, `sqlalchemy`, `typer`, `pyyaml`, `polars`, `BaSiCPy` | Core / `v3` / `illumcor` | MIT |
| `pyarrow`, `opencv-python`, `timm`, `huggingface-hub`, `safetensors`, `torch`, `torchvision`, `jax`, `tensorboard` | Core / `v3` / `illumcor` | Apache-2.0 / BSD |
| `matplotlib` | Core | PSF-based |
| `tqdm`, `joblib` | Core | MPL-2.0 / MIT / BSD |
| `pycocotools` | Optional (`[train]`) | FreeBSD |
| `fastremap` (transitive via `cellpose`) | Transitive | LGPL-3.0 (dynamically imported) |
| `harmonypy` | Optional (`[harmony]`, `[all]`) | **GPL-3.0-or-later** |

> **Note on `harmonypy` (`[harmony]` and `[all]` extras):** `harmonypy` is licensed under GPL-3.0-or-later and is excluded from Paracell's core dependencies and `[v3]` extra. Installing `paracell[harmony]` or `paracell[all]` brings GPL-3.0-or-later obligations for combined distributions.

## Pretrained Model Weights (Downloaded at Runtime)

Paracell does not bundle pretrained model weights in the repository or PyPI/conda distributions. When a user configures a backbone or segmentor, weights are downloaded at runtime under their respective upstream licenses:

| Model | Source | Upstream License |
| --- | --- | --- |
| Cellpose 3 (`cyto3`) / Cellpose-SAM v4 (`cpsam`) | MouseLand / Cellpose | BSD-3-Clause |
| OpenPhenom | `recursionpharma/OpenPhenom` (Hugging Face) | CC-BY-NC-SA 4.0 (non-commercial research) |
| DINOv2 / DINOv2-Reg4 | Meta AI (`timm` / TorchHub) | Apache-2.0 |
| DINOv3 | Meta AI (`timm` / Hugging Face) | Meta DINOv3 License |
