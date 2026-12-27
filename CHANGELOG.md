# Changelog

All notable changes to Paracell are documented in this file.

## [Unreleased]

### Added
- **Label-free brightfield preprocessing & TIE-DPC** (`paracell.improcess.brightfield`): robust percentile scaling (`robust_scale_01`), 3-plane `BF-RGB` composition (`compose_bf_rgb`), physics-informed Transport-of-Intensity differential phase contrast (`compute_tie_dpc`, `compose_bf_dpc_stack`), and brightfield focus/yield quality control (`assess_brightfield_qc`).
- **Virtual Cell Painting package & CLI** (`paracell.virtual_staining`, `paracell virtual-stain train|predict`): self-contained ResNet-UNet with full-resolution edge skip (`VirtualCPUNet`), combined L1 + 3-scale MS-SSIM + Sobel loss (`VirtualCPLoss`), out-of-fold / ensemble inference (`VirtualCPTranslator` supporting `quadrant`, seam-free Hann-windowed `tiled_blend`, and `full` modes plus Hugging Face / local `.pt`/`.safetensors` loading), EMA trainer (`train_virtual_cp`), and optional `VirtualStainingConfig` pipeline hook (disabled by default).
- **Joint 3-plane RGB-triplet & channel-subset vision modes** (`paracell.feature_extraction.backbones`, `fov_backbones`): `channel_mode="rgb_triplet"`, `rgb_channels`, `rgb_label`, `channel_subset`, `FOVDINOv3ViTHFeatureExtractor`, `FOVDINOv2RegViTLFeatureExtractor`, and channelwise `FOVOpenPhenomFeatureExtractor` with `intensity_scaling="direct_01"`.
- **8-channel Cell Painting plate loading & nuclear-safe compartments** (`paracell.cell_painting`, `paracell.feature_extraction.vision`): arbitrary multi-channel plate discovery (`3` to `8+` wavelengths while preserving legacy 5-channel behavior when an extra `w6` file is present), `Virt_DNA` nuclear recognition, and opt-in `CompartmentAnalysis(skip_missing_nuclear=True)`.
- **Analytical OAS shrinkage, microscope-grouped whitening & cell-density audit** (`paracell.batch_correction`, `paracell.fusion`): Chen et al. (2010) OAS shrinkage (`reg="oas"`), convex correlation shrinkage (`shrinkage_mode="convex"`), per-group whitening (`groups=`), `preserve_columns` on `per_plate_mad_correct`, `zca_cor_whiten_pre_normalized`, `compute_cell_density_r2`, and `fuse_orth_plus_soft_zca`.
- **Opt-in `timm<=1.0.23` OpenPhenom parity fix & low-overhead FOV deallocation** (`paracell.feature_extraction.backbones`, `paracell.paradata`): `OpenPhenomFeatureExtractor(fix_timm_parallel_bias=..., pure_bf16=...)` addressing `timm` Issue #2653 (`ParallelScalingBlock` bias ordering) while preserving exact legacy defaults, and `FOV.deallocate(run_gc=True)` allowing tight FOV loops to skip per-FOV `gc.collect()` pauses.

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
