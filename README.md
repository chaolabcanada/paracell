<p align="center">
  <img src="./docs/_static/banner.png" alt="Paracell — GPU-Accelerated Morphological Profiling" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/chaolabcanada/paracell/actions/workflows/ci.yml"><img src="https://github.com/chaolabcanada/paracell/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://codecov.io/gh/chaolabcanada/paracell"><img src="https://codecov.io/gh/chaolabcanada/paracell/branch/main/graph/badge.svg" alt="Codecov"/></a>
  <a href="https://paracell.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/paracell/badge/?version=latest" alt="Documentation"/></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-BSD_3--Clause-2563EB?style=flat-square" alt="BSD-3-Clause License"/></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.0+"/></a>
  <a href="https://github.com/chaolabcanada/paracell/stargazers"><img src="https://img.shields.io/github/stars/chaolabcanada/paracell?style=flat-square&logo=github&color=eab308" alt="GitHub Stars"/></a>
  <a href="https://chaolabcanada.github.io/chaolab/"><img src="https://img.shields.io/badge/Chao%20Lab-Sunnybrook-B40000?style=flat-square" alt="Chao Lab, Sunnybrook"/></a>
  <a href="https://pypi.org/project/paracell"><img src="https://img.shields.io/pypi/v/paracell?style=flat-square" alt="PyPI"/></a>
  <!-- Uncomment once published to conda-forge:
  <a href="https://anaconda.org/conda-forge/paracell"><img src="https://img.shields.io/conda/vn/conda-forge/paracell?style=flat-square" alt="conda-forge"/></a>
  -->
</p>

<div align="center">

[Overview](#overview) •
[Installation](#installation) •
[Quick Start](#quick-start) •
[Supported Models](#supported-models) •
[Python API](#python-api) •
[Multi-GPU & Slurm](#multi-gpu-and-slurm) •
[Testing](#testing) •
[Attribution](#attribution)

</div>

---

## Overview

Paracell is a Python package and CLI for GPU-accelerated morphological profiling of high-content fluorescence microscopy plates (Cell Painting and custom multi-channel immunofluorescence). It combines instance segmentation, vectorized classical cell descriptors, vision foundation models, constant-memory Parquet aggregation, inductive batch correction, and zero-label multi-modal feature fusion in one reproducible workflow.

Key capabilities:

- **Instance segmentation:** Cellpose 3 (`cyto3` and custom 3-channel models) and Cellpose-SAM v4 (`cpsam`, native or isolated subprocess bridge) with batched multi-FOV execution.
- **Classical descriptors (956 features/cell):** Vectorized intensity, compartment, sparse GLCM Haralick texture, degree-8 Zernike shape, Manders/Pearson colocalization, and cell geometry.
- **Foundation vision backbones:** Batched mixed-precision GPU inference for OpenPhenom (384-D aggregated or 1,920-D channelwise, single-cell and FOV), DINOv2, DINOv2-Reg4, DINOv3-ViT-L, DINOv3-ViT-H+ (Bag-of-Channels or joint 3-plane `rgb_triplet` for brightfield/DPC), and custom `timm` Vision Transformers.
- **Label-free brightfield & Virtual Cell Painting:** Multi-Z brightfield pseudo-RGB and Transport-of-Intensity Digital Phase Contrast (`paracell.improcess.brightfield`), optical-contrast QC, and a self-contained ResNet34-UNet Virtual Cell Painting translator (`paracell.virtual_staining`, opt-in via `virtual_staining_config`, pretrained U2OS weights on Hugging Face at [`nguyenldavid/paracell-virtual-cp`](https://huggingface.co/nguyenldavid/paracell-virtual-cp)) supporting quadrant and seam-free Hann-blended tiling.
- **Flexible granularity:** Single-cell (`single_cell`), segmentation-free whole-field/tiled (`fov`), and multiscale (`both`) embedding modes sharing a single GPU backbone cache.
- **Constant-memory streaming and crash-resume:** Atomic per-FOV Parquet checkpoints, `save_analysis_mode: resume`, buffered Parquet aggregation, Polars acceleration, and deterministic multi-GPU FOV sharding.
- **Downstream normalization and fusion:** Inductive control-fitted ZCA-cor / analytical Chen–OAS shrinkage (`reg="oas"`), microscope-grouped whitening (`paracell.batch_correction`), and zero-label multi-modal fusion (`paracell.fusion`).

---

## Installation

### Base installation

Create a Python 3.9–3.11 environment with PyTorch 2.0+ (with CUDA if running on GPU), then install Paracell:

```bash
git clone https://github.com/chaolabcanada/paracell.git
cd paracell
pip install -e .
```

### Modern GPU backbones and Polars streaming (recommended)

```bash
pip install -e ".[v3]"
```

This installs `polars`, `timm`, `huggingface-hub`, and `safetensors` (all MIT/Apache-2.0 licensed).

### Optional feature extras

| Extra | Command | Purpose |
| --- | --- | --- |
| `v3` | `pip install -e ".[v3]"` | OpenPhenom, DINOv2-Reg4, DINOv3 backbones, and Polars Parquet streaming |
| `cli` | `pip install -e ".[cli]"` | Interactive arrow-key CLI prompts (`questionary`) for `paracell init` |
| `illumcor` | `pip install -e ".[illumcor]"` | BaSiCPy flat-field illumination correction |
| `train` | `pip install -e ".[train]"` | Custom 3-channel Cellpose model training and COCO evaluation |
| `harmony` | `pip install -e ".[harmony]"` | Optional Harmony batch-correction wrapper (`harmonypy`, GPL-3.0-or-later) |
| `analysis` | `pip install -e ".[analysis]"` | Downstream clustering and visualization (`seaborn`, `plotly`, `umap-learn`, `xgboost`) |
| `all` | `pip install -e ".[all]"` | All runtime extras above (`v3`, `illumcor`, `train`, `analysis`, and GPL-3.0-or-later `harmony`) |
| `docs` | `pip install -e ".[docs]"` | Sphinx HTML documentation build |
| `dev` | `pip install -e ".[v3,dev]"` | Testing (`pytest`, `pytest-cov`), linting (`ruff`), and packaging (`build`, `twine`) |

### Optional: Cellpose-SAM v4 (`cpsam`)

Paracell keeps `cellpose==3.1.1.1` as its default dependency for backward compatibility with existing Cellpose 3 models. To use Cellpose-SAM v4 (`seg_backend: cellpose_sam`), either:

1. Install `cellpose>=4` directly in your environment (native mode), or
2. Install `cellpose>=4` in a separate virtual environment and point `segmentation_config.external_python` to its Python executable (isolated subprocess bridge).

---

## Quick Start

### 1. Inspect, configure, or run directly on any image folder

Paracell auto-detects Chao Lab, Broad Cell Painting (5-ch / 8-ch), Opera Phenix, delimited channel-suffix layouts, multi-page TIFF / RGB stacks, and flat image folders:

```bash
# Inspect detected wells, FOVs, channels, and local GPUs/extras
paracell inspect /path/to/raw/images/

# Launch the interactive configuration wizard (writes paracell.yaml)
paracell init /path/to/raw/images/

# Or run directly without writing a config first (--dry-run to preview)
paracell run /path/to/raw/images/ --preset v3 --out /path/to/outputs/example_plate/
```

For multi-plate screens, enqueue folders or globs and dispatch across local GPUs or export a Slurm array script:

```bash
paracell queue add "plates/plate_*" --preset fov --shards 2
paracell jobs
paracell queue start --gpus 0,1
# Or generate a Slurm array script:
paracell queue slurm --out run_screen.sbatch --partition gpu
```

### 2. Or run from an explicit YAML configuration

Start from [`config.yaml`](./config.yaml) and set `image_dir`, `output_dir`, `plate_type` (`cell_painting`, `chao_lab`, `generic`, or `auto`), `channels`, and `analyses`:

```yaml
plate_name: example_plate
plate_type: cell_painting # cell_painting or chao_lab
image_dir: /path/to/raw/images/
output_dir: /path/to/paracell_outputs/example_plate/
channels: [DNA, ER, RNA, AGP, Mito]
save_analysis_mode: resume # resume, append, or overwrite
seg_override: false
quality_control: true
well_range: [0, null]
n_workers: 8
embedding_mode: single_cell # single_cell, fov, or both
fov_tile_grid: 2
illumination_correction_config:
  use_illumcor: false
  illumcor_model_path: default
  illumcor_path: default
segmentation_config:
  seg_backend: cellpose3 # cellpose3 or cellpose_sam
  channels: [AGP, DNA]
  seg_model_path: null
  save_compressed: true
  batch_size: 8
  load_workers: 2
  image_cell_diam: 100
analyses:
  - Basic Shape Analysis
  - Intensity Analysis
  - Texture Analysis
  - Colocalization Analysis
  - Object Analysis
  - Compartment Analysis
  - OpenPhenom
  - DINOv3-ViT-L
```

### 2. Run the analysis pipeline

```bash
paracell analyze config.yaml
```

Outputs are written to `output_dir`:

- `plate.json` — plate, well, and FOV metadata
- `all_cells.parquet` — aggregated single-cell feature table (when `quality_control: true`)
- `plate_cells.parquet` — FOV-level aggregated summaries
- `fov_embeddings.parquet` — whole-field/tiled embeddings (when `embedding_mode` is `fov` or `both`)

### CLI commands

| Command | Purpose |
| --- | --- |
| `paracell inspect [DIR]` | Auto-detect plate layout, wells, FOVs, channels, and local hardware/extras |
| `paracell init [DIR]` | Interactive CLI wizard that generates a runnable `paracell.yaml` |
| `paracell run [DIR]` | Run directly on any directory of images (or an existing `paracell.yaml`) |
| `paracell queue <add\|list\|start\|logs\|retry\|cancel\|clear\|slurm>` | Local SQLite multi-plate job queue, multi-GPU runner, and Slurm array exporter |
| `paracell jobs` | Shortcut for `paracell queue list` |
| `paracell analyze config.yaml` | Run segmentation, feature extraction, and Parquet QC aggregation |
| `paracell analyze config.yaml --shard-idx 0 --num-shards 4` | Run one deterministic FOV shard on a multi-GPU node or cluster |
| `paracell train seg_config.yaml` | Fine-tune a 3-channel Cellpose segmentation model |
| `paracell virtual-stain train / predict` | Train or apply a label-free brightfield $\to$ Virtual Cell Painting model |
| `paracell regenerate <output_dir> <image_dir> <plate_type>` | Rebuild `plate.json` or rename a plate directory |

See `docs/cli.rst` and `docs/config.rst` for full CLI documentation and interactive asciinema demos.

---

## Supported Models

### Segmentors (`segmentation_config.seg_backend`)

| Backend | Setting | Notes |
| --- | --- | --- |
| Cellpose 3 (`cyto3`) | `seg_backend: cellpose3`, `seg_model_path: null` | Default 2-channel cytoplasm + nucleus segmentation |
| Custom 3-channel Cellpose 3 | `seg_backend: cellpose3`, `seg_model_path: /path/to/model.pt` | Selective GFP+ / 3-channel segmentation |
| Cellpose-SAM v4 (`cpsam`) | `seg_backend: cellpose_sam` | Native `cellpose>=4` or isolated subprocess via `external_python` |

### Vision Backbones (`analyses`)

| Config Name | Output Dims (5 ch) | Mode |
| --- | --- | --- |
| `OpenPhenom` | 384 | Channel-aggregated microscopy MAE (Recursion) |
| `OpenPhenom (Channelwise)` | 1,920 | Per-channel microscopy MAE embeddings |
| `DINOv3-ViT-L` | 5,120 | Per-channel ViT-L/16 (`timm`, 1,024-D/channel) |
| `DINOv3-ViT-H+` | 6,400 | Per-channel ViT-H+/16 (`timm`, 1,280-D/channel) |
| `DINOv2-Reg4-ViT-L` | 5,120 | Per-channel DINOv2 with registers (`timm`) |
| `DINOv2` / `RGBDINOv2` | 5,120 / 1,024 | Legacy TorchHub DINOv2 with PyTorch 2.x SDPA |

### Classical Feature Modules (`analyses`)

`Basic Shape Analysis`, `Intensity Analysis`, `Texture Analysis`, `Colocalization Analysis`, `Object Analysis`, `Compartment Analysis` (956 features per cell across 5 channels).

### Virtual Cell Painting (`virtual_staining_config`)

Pretrained 5-fold ResNet34-UNet weights trained on JUMP-CP (`cpg0016`) U2OS brightfield Z-triplets + TIE-DPC (`5 -> 5` Cell Painting channels) are hosted in `.safetensors` format on Hugging Face Hub at [`nguyenldavid/paracell-virtual-cp`](https://huggingface.co/nguyenldavid/paracell-virtual-cp):

```python
from paracell.virtual_staining import VirtualCPTranslator

translator = VirtualCPTranslator(
    hf_repo_id="nguyenldavid/paracell-virtual-cp",
    tile_mode="tiled_blend",
)
```

---

## Python API

### Inductive batch correction (`paracell.batch_correction`)

Control-fitted ZCA-cor whitening normalizes each plate from internal negative or wild-type controls with zero historical drift when new plates arrive:

```python
import numpy as np
from paracell.batch_correction import control_zca_cor_correct, per_plate_mad_correct

# X: (n_samples, n_features), batches: plate IDs, ctrl_mask: boolean control mask
Z_zca = control_zca_cor_correct(X, batches=batches, ctrl_mask=ctrl_mask, reg=0.1)

# For small, unbalanced multi-plate cohorts
Z_mad = per_plate_mad_correct(X, batches=batches, ctrl_mask=ctrl_mask)
```

### Zero-label multi-modal fusion (`paracell.fusion`)

```python
from paracell.fusion import FastZCAWhitener, l2_normalize

whitener = FastZCAWhitener(reg=0.1, beta=0.25, l2_norm=True).fit(X_controls)
Z_all = whitener.transform(X_all)
```

---

## Multi-GPU and Slurm

Paracell splits fields of view deterministically (`fov_index % num_shards`) with zero inter-worker coordination:

```bash
# Submit a 4-GPU single-node job (or add --array=0-3 ARRAY_SIZE=4 for 16 GPUs)
PARACELL_CONFIG=config.yaml \
IMAGE_SRC=/path/to/raw/images \
RESULT_DIR=/path/to/outputs \
  sbatch --account=<YOUR_SLURM_ACCOUNT> slurm/paracell_gpu_array.sbatch

# Merge completed shard parquets and plate metadata once all tasks finish
python slurm/merge_shards.py \
  --shard-dir /path/to/outputs \
  --out-dir /path/to/outputs/merged \
  --num-shards 4
```

See [`docs/hpc_slurm.rst`](./docs/hpc_slurm.rst) for staging, thread pinning, and merge validation details.

---

## Project Structure

```text
paracell/
├── paracell/
│   ├── batch_correction.py      # Inductive ZCA-cor, per-plate MAD, ComBat/Harmony wrappers
│   ├── cell_painting.py         # Cell Painting plate & SQLite/metadata adapters
│   ├── cli/                     # Typer CLI (`paracell analyze`, `train`, `regenerate`)
│   ├── config.py                # Typed YAML pipeline & segmentation configs
│   ├── feature_extraction/
│   │   ├── backbones.py         # OpenPhenom, DINOv2-Reg4, DINOv3, generic timm extractors
│   │   ├── dfe.py               # Batched GPU DINOv2 / RGBDINOv2 with SDPA & BF16
│   │   ├── fov_backbones.py     # Segmentation-free whole-field & tiled embeddings
│   │   └── vision.py            # Vectorized classical descriptors (956 features/cell)
│   ├── fusion.py                # Control-fitted multi-modal whitening & fusion operators
│   ├── improcess/               # Illumination correction, masking, channel ops, plotting
│   ├── pipeline.py              # Streaming Parquet pipeline, crash-resume, O(1)-RAM QC
│   ├── segmentation/            # Cellpose 3, Cellpose-SAM v4 native/bridge, training
│   └── utils/                   # Atomic Parquet/JSON I/O, Polars aggregation, sharding
├── slurm/
│   ├── paracell_gpu_array.sbatch # Generic multi-GPU Slurm array template
│   └── merge_shards.py           # Validated shard merger for Parquet & plate.json
├── docs/                         # Sphinx documentation source
└── tests/                        # Unit and numerical-parity test suite
```

---

## Testing

Run the CPU unit and numerical-parity test suite with coverage:

```bash
pytest --cov=paracell --cov-report=term-missing
```

Build the Sphinx documentation locally:

```bash
cd docs && make html
```

---

## License

Paracell source code is licensed under the **BSD 3-Clause License** ([`LICENSE`](./LICENSE)). Core dependencies and the `[v3]`, `[illumcor]`, `[train]`, and `[analysis]` extras use permissive licenses (BSD, MIT, Apache-2.0). Optional pretrained model weights downloaded at runtime and the opt-in `[harmony]` / `[all]` extras (`harmonypy`, GPL-3.0-or-later) remain subject to their respective upstream licenses; see [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md).

---

## Attribution

Developed in the [Chao Lab](https://chaolabcanada.github.io/chaolab/) at the Biological Sciences Platform, Sunnybrook Research Institute, and the Department of Medical Biophysics, University of Toronto.

*In memory of Dr. Jesse Chao.*

### Companion Manuscript & Reproducibility

Manuscript source, figures, and benchmark scripts for *PTEN*/*APC*/*CDH1* clinical variant interpretation, Broad cmVIP (cpg0031), bortezomib resistance (cpg0028), and RxRx3-core are maintained in the companion repository: [`nguyenldavid/2026-Nguyen-et-al-Paracell`](https://github.com/nguyenldavid/2026-Nguyen-et-al-Paracell).

```bibtex
@article{nguyen2026paracell,
  title   = {Paracell: A Generalizable GPU-Accelerated Morphological Profiling Platform for Clinical Variant Interpretation and Drug Resistance Phenotyping},
  author  = {Nguyen, David and Wen, Jasmine and Singh, Ajay and Khan, Vedanta and Martin, Ben and Zhang, Richard and Panday, Adrit and Soman, Saily and Acharya, Shrey and Chao, Jesse T.},
  year    = {2026},
  note    = {Sunnybrook Research Institute and University of Toronto}
}
```

### Methodological References

Paracell builds upon and integrates methods from the broader bioimage-analysis and machine-learning communities; please cite the corresponding upstream works when using these modules:

- **Cell Painting & JUMP-CP:** Bray et al. (*Nat. Protoc.* 2016, [`10.1038/nprot.2016.105`](https://doi.org/10.1038/nprot.2016.105)); Chandrasekaran et al. (*Nat. Methods* 2025, [`10.1038/s41592-025-02753-9`](https://doi.org/10.1038/s41592-025-02753-9)).
- **Virtual Cell Painting & Label-Free Fluorescence Prediction:** Cross-Zamirski et al. (*Sci. Rep.* 2022, [`10.1038/s41598-022-12914-x`](https://doi.org/10.1038/s41598-022-12914-x)); Cross-Zamirski et al. (*ICCVW* 2023, [`10.1109/ICCVW60793.2023.00411`](https://doi.org/10.1109/ICCVW60793.2023.00411)); Christiansen et al. (*Cell* 2018, [`10.1016/j.cell.2018.03.040`](https://doi.org/10.1016/j.cell.2018.03.040)); Ounkomol et al. (*Nat. Methods* 2018, [`10.1038/s41592-018-0111-2`](https://doi.org/10.1038/s41592-018-0111-2)); Wang, Simoncelli, & Bovik (*Asilomar* 2003, MS-SSIM, [`10.1109/ACSSC.2003.1292216`](https://doi.org/10.1109/ACSSC.2003.1292216)).
- **Brightfield Profiling & TIE-DPC Optics:** Teague (*J. Opt. Soc. Am.* 1983, [`10.1364/JOSA.73.001434`](https://doi.org/10.1364/JOSA.73.001434)); Tian & Waller (*Opt. Express* 2015, [`10.1364/OE.23.011394`](https://doi.org/10.1364/OE.23.011394)); Harrison et al. (*PLOS Comput. Biol.* 2023, [`10.1371/journal.pcbi.1011323`](https://doi.org/10.1371/journal.pcbi.1011323)).
- **Segmentation & Vision Backbones:** Pachitariu et al. (Cellpose-SAM, *bioRxiv* 2025, [`10.1101/2025.04.28.651001`](https://doi.org/10.1101/2025.04.28.651001)); Kraus et al. (OpenPhenom, *CVPR* 2024, [`10.1109/cvpr52733.2024.01117`](https://doi.org/10.1109/cvpr52733.2024.01117)); Oquab et al. (DINOv2, *TMLR* 2024, [`10.48550/arXiv.2304.07193`](https://doi.org/10.48550/arXiv.2304.07193)); Darcet et al. (DINOv2-Reg, *ICLR* 2024, [`10.48550/arXiv.2309.16588`](https://doi.org/10.48550/arXiv.2309.16588)); Siméoni et al. (DINOv3, *arXiv* 2025, [`10.48550/arXiv.2508.10104`](https://doi.org/10.48550/arXiv.2508.10104)).
- **Batch Correction & Whitening:** Kessy, Lewin, & Strimmer (ZCA-cor, *Am. Stat.* 2018, [`10.1080/00031305.2016.1277159`](https://doi.org/10.1080/00031305.2016.1277159)); Chen et al. (OAS shrinkage, *IEEE TSP* 2010, [`10.1109/TSP.2010.2053029`](https://doi.org/10.1109/TSP.2010.2053029)); Arevalo et al. (*Nat. Commun.* 2024, [`10.1038/s41467-024-50613-5`](https://doi.org/10.1038/s41467-024-50613-5)); Korsunsky et al. (Harmony, *Nat. Methods* 2019, [`10.1038/s41592-019-0619-0`](https://doi.org/10.1038/s41592-019-0619-0)).
