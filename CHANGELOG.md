# Changelog

All notable changes to Paracell are documented in this file.

## [0.3.0] - 2026-12-23

### Added
- **Foundation vision backbones** (`paracell.feature_extraction.backbones`): OpenPhenom (aggregated 384-D and channelwise 1,920-D), DINOv2-Reg4-ViT-L, DINOv3-ViT-L, DINOv3-ViT-H+, and generic `timm` Vision Transformer extractors with mixed-precision GPU batching and OOM backoff.
- **Segmentation-free whole-field and multiscale modes** (`paracell.feature_extraction.fov_backbones`): `embedding_mode` (`single_cell`, `fov`, `both`) and `fov_tile_grid` sharing a single GPU backbone cache.
- **Cellpose-SAM v4 support** (`paracell.segmentation.segmentors`, `_cpsam_worker.py`): native `cellpose>=4` and isolated subprocess bridge (`seg_backend: cellpose_sam`), plus multi-FOV `bulk_segment_fovs` batching.
- **O(1)-RAM Parquet streaming and crash-resume** (`paracell.pipeline`, `paracell.utils.tabular`, `paracell.utils.io`): atomic per-FOV Parquet checkpoints, `save_analysis_mode: resume`, buffered RowGroup `ParquetWriter` aggregation, and Polars backend.
- **Deterministic multi-GPU sharding** (`paracell.utils.sharding`, `slurm/paracell_gpu_array.sbatch`, `slurm/merge_shards.py`).
- **Inductive batch correction** (`paracell.batch_correction`): control-fitted ZCA-cor sphering, empirical-Bayes plate centering, per-plate robust MAD scaling, ComBat/Harmony comparators, and historical drift auditing.
- **Zero-label multi-modal feature fusion** (`paracell.fusion`): `FastZCAWhitener`, orthogonal residual projection, soft-power joint ZCA-cor, Cosine-Z, and Reciprocal Rank Fusion (RRF).
- **Packaging and CI**: PEP 621 `pyproject.toml`, BSD-3-Clause `LICENSE`, `THIRD_PARTY_LICENSES.md`, `CITATION.cff`, `conda/recipe.yaml`, `.readthedocs.yaml`, `.codecov.yml`, and GitHub Actions CI + PyPI Trusted Publishing workflows.

### Changed
- Vectorized classical feature extraction (`paracell.feature_extraction.vision`) using sparse GLCM Haralick matrices, recurrence-basis degree-8 Zernike polynomials, and vectorized Manders/Pearson colocalization (`<1e-11` maximum error vs. legacy outputs).
- Upgraded `DINOv2` and `RGBDINOv2` extractors (`paracell.feature_extraction.dfe`) with PyTorch 2.x SDPA, single-pass `find_objects` cropping, and distinct 5-channel optical color mapping.
- Separated heavy optional dependencies (`v3`, `illumcor`, `train`, `harmony`, `analysis`) into `pyproject.toml` extras.

## [0.1.0] - 2025-12-30

- Initial Paracell release with Cellpose 3 segmentation, classical microscopy features, TorchHub DINOv2 extraction, Cell Painting adapters, and Sphinx documentation.
