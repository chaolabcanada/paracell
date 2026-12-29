import copy
import datetime
import glob
import logging
import os
import warnings
import zipfile
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from multiprocessing import set_start_method
from typing import Collection, List, Optional, Sequence, Tuple, Union
from uuid import UUID

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from paracell.cell_painting import create_cell_painting_plate, map_to_existing_plate
from paracell.config import (
    AnalysisPipelineConfig,
    IlluminationCorrectionConfig,
    PlateType,
    SegmentationConfig,
    VirtualStainingConfig,
)
from paracell.discovery import create_generic_plate, inspect_image_dir
from paracell.feature_extraction import backbones, dfe, fov_backbones, vision
from paracell.feature_extraction.analysis import CellAnalysisMixin, get_cell_analysis_classes
from paracell.improcess.illumination import BaSiCPyWrapper
from paracell.manager import FOVManager, PlateFactory
from paracell.paracell_io import FOVDeserializer, PlateDeserializer
from paracell.paradata import FOV, Plate, Well
from paracell.paralog import add_default_paralog_handlers, get_paralogger
from paracell.segmentation.config import save_config
from paracell.segmentation.segmentors import (
    CellposeLoadSegmentor,
    CellposeSAMSegmentor,
    DefaultCellposeSegmentor,
    SegmentationOutputGeneric,
    ThreeChannelCellposeSegmentor,
)
from paracell.utils.io import (
    atomic_write_parquet,
    read_json_safe,
    read_parquet_meta_safe,
)
from paracell.utils.sharding import aggregate_fov_cells, shard_indices, shard_tag, validate_shard


def create_plate(
    plate_name: str,
    image_dir: str,
    output_dir: str,
    plate_type: PlateType,
    channels: Optional[List[str]] = None,
    overwrite_analysis: Optional[bool] = True,
):
    """Creates a plate based on config options.

    Warning:
        This immediately saves the plate.json to the disk. If\
        overwrite_analysis is enabled, this will clear the\
        old plate.json.

    Args:
        plate_name (str): Name of the plate.
        image_dir (str): Directory containing the raw microscopy images.
        output_dir (str): Directory to save analyses and segs.
        plate_type ("chao_lab" | "cell_painting"): Type of plate.
        channels (List[str], optional): Channels to be loaded for\
            the images. This is used only for cell_painting plate\
            formats, to map w1, w2, ..., w5 to their channels.
        overwrite_analysis (bool, optional): If we redo the analysis\
            and want to overwrite the previous plate data.
    """

    plate_json_path = os.path.join(output_dir, "plate.json")
    is_new_plate = overwrite_analysis or not os.path.exists(plate_json_path)

    resolved_type = plate_type
    detected_ds = None
    if plate_type == "auto":
        detected_ds = inspect_image_dir(image_dir, channels=channels)
        resolved_type = detected_ds.plate_type
        if channels is None:
            channels = detected_ds.channels

    # Channels is for cell painting and generic plates.
    if resolved_type == "chao_lab":
        # Load plate, either from scratch (dir) or from specified JSON file
        if is_new_plate:
            plate = PlateFactory.from_dir(
                plate_name, image_dir, divider="--", pattern="*3D Decon*.tif"
            )
        else:
            try:
                plate = PlateDeserializer.from_json(plate_json_path)
            except Exception as exc:
                get_paralogger().warning(
                    "Failed to load existing plate.json (%s); rebuilding plate metadata from %s.",
                    exc,
                    image_dir,
                )
                plate = PlateFactory.from_dir(
                    plate_name, image_dir, divider="--", pattern="*3D Decon*.tif"
                )
    elif resolved_type == "cell_painting":
        # The cell painting project dir is actually the batch's dir.
        plate = create_cell_painting_plate(image_dir, plate_name, channels)

        # If it's an existing plate, remap the uuids on the wells/fovs.
        if not is_new_plate:
            try:
                map_to_existing_plate(plate, plate_json_path)
            except Exception as exc:
                get_paralogger().warning(
                    "Failed to remap existing plate.json (%s); continuing with freshly scanned UUIDs.",
                    exc,
                )
    elif resolved_type == "generic":
        plate = create_generic_plate(image_dir, plate_name, channels=channels, detected=detected_ds)
        if not is_new_plate:
            try:
                map_to_existing_plate(plate, plate_json_path)
            except Exception as exc:
                get_paralogger().warning(
                    "Failed to remap existing plate.json (%s); continuing with freshly scanned UUIDs.",
                    exc,
                )
    else:
        raise ValueError(f"Invalid plate type: {plate_type}")

    # Add FOV metadata to wells for plate.json save.
    for well in plate.wells:
        for fov in well.fovs:
            well.add_fov_metadata(fov)

    plate.set_output_dir(output_dir)
    plate.to_json(plate_json_path)

    # Clear all the FOV metadata, since they will be
    # added back during analysis.
    # There should only be two saves, this initial one
    # and the one after the analysis ends.
    # The analysis pipeline checks for the existence of
    # files.
    for well in plate.wells:
        well._fov_dicts = []

    return plate


def create_segmentor(
    config: SegmentationConfig, output_dir: Optional[str] = None
) -> Union[DefaultCellposeSegmentor, ThreeChannelCellposeSegmentor, CellposeSAMSegmentor]:
    # `config` may be a SegmentationConfig or a raw OmegaConf node from older YAMLs,
    # so the newer optional keys are read defensively.
    seg_backend = getattr(config, "seg_backend", None) or "cellpose3"
    if seg_backend == "cellpose_sam":
        return CellposeSAMSegmentor(
            channels=list(config.channels)[:3],
            output_path=output_dir,
            save_compressed=config.save_compressed,
            batch_size=int(getattr(config, "batch_size", 8)),
            external_python=getattr(config, "external_python", None),
        )
    if seg_backend != "cellpose3":
        raise ValueError(
            f"Unknown seg_backend {seg_backend!r}; expected 'cellpose3' or 'cellpose_sam'."
        )

    # The 3ch model doesn't support n chans and the 2ch model only supports cyto3.
    # 3ch model if there is a model path provided.
    n_chans = 2 if config.seg_model_path is None else 3
    channels = config.channels[:n_chans]

    if n_chans == 3:
        return ThreeChannelCellposeSegmentor(
            config.seg_model_path,
            *channels,
            image_diam=config.image_cell_diam,
            output_path=output_dir,
            save_compressed=config.save_compressed,
        )
    else:
        return DefaultCellposeSegmentor(
            {},
            *channels,
            image_diam=config.image_cell_diam,
            output_path=output_dir,
            save_compressed=config.save_compressed,
        )


class _MockWell:
    """Mock well to simulate parent plate/well.
    Used by FOVTorchDataset to prevent the need
    to pickle the entire plate/well, as they may
    contain references to other FOVs.
    FOV.get_metadata_dict uses this to get the
    parent plate/well metadata.
    """

    def __init__(self, plate_uuid: UUID, well_uuid: UUID):
        self.uuid = well_uuid
        self.plate_uuid = plate_uuid

    def get_parent(self):
        class MockPlate:
            def __init__(self, plate_uuid: UUID):
                self.uuid = plate_uuid

        return MockPlate(self.plate_uuid)


class FOVTorchDataset(Dataset):
    """Dataset to facilitate loading FOVs with pytorch.'

    Attributes:
        well_start_ids: Mapping of FOV start index to\
            well ordering(as in fov_container).

    Important:
        FOVs have parent wells removed to prevent unnecessary pickling.
    """

    def __init__(
        self,
        fov_container: Union[Plate, Well, List[Well]],
        channels: Optional[List[str]] = None,
        shard_idx: int = 0,
        num_shards: int = 1,
        skip_prefixes: Optional[Collection[str]] = None,
    ):
        validate_shard(shard_idx, num_shards)
        self._channels = channels
        self._fovs = []
        self._wells = []
        self.well_start_ids: List[int] = []

        if isinstance(fov_container, Plate):
            for well in fov_container.wells:
                self._add_well(well, len(self._fovs))
        elif isinstance(fov_container, Well):
            self._add_well(fov_container, len(self._fovs))
        elif isinstance(fov_container, list):
            for well in fov_container:
                self._add_well(well, len(self._fovs))
        else:
            raise ValueError(f"Invalid fov container type: {type(fov_container)}")

        # Deterministic modulo sharding of the global FOV order. ``None`` keeps the
        # original (unsharded) indexing path untouched.
        self._shard_indices: Optional[List[int]] = None
        if num_shards > 1:
            self._shard_indices = shard_indices(len(self._fovs), shard_idx, num_shards)

        # Optional checkpoint-resume filter: omit already-completed FOVs from iteration
        # so zero TIFFs are loaded for them, while keeping shard_fov_prefixes complete.
        self._active_indices: Optional[List[int]] = None
        if skip_prefixes:
            skip_set = set(skip_prefixes)
            base_idx = (
                self._shard_indices
                if self._shard_indices is not None
                else list(range(len(self._fovs)))
            )
            self._active_indices = [i for i in base_idx if self._fovs[i].prefix not in skip_set]

    @property
    def shard_fov_prefixes(self) -> List[str]:
        """Prefixes of all FOVs assigned to this shard (including skipped/resumed FOVs)."""
        if self._shard_indices is None:
            return [f.prefix for f in self._fovs]
        return [self._fovs[i].prefix for i in self._shard_indices]

    def _add_well(self, well: Well, start_id: int):
        self.well_start_ids.append(start_id)

        for fov in well.fovs:
            fov: FOV
            # Prevent unnecessary picking.
            try:
                fov._parent = _MockWell(fov.get_parent().get_parent().uuid, fov.get_parent().uuid)
            except Exception as e:
                get_paralogger().warning("Error getting parent for FOV %s: %s", fov.prefix, e)
                fov._parent = None

        self._wells.append(well)
        self._fovs.extend(well.fovs)

    def __getitem__(self, idx: int) -> FOV:
        if self._active_indices is not None:
            idx = self._active_indices[idx]
        elif self._shard_indices is not None:
            idx = self._shard_indices[idx]
        # Make a deep copy so the loaded channels
        # aren't cached on workers.
        fov: FOV = copy.deepcopy(self._fovs[idx])

        if self._channels is None:
            fov.load_channels()
        else:
            fov.load_channels(suffixes=self._channels)
        return fov, {"well_idx": self.get_well_idx(idx)}

    def get_well_idx(self, fov_idx: int) -> int:
        well_idx = 0
        while well_idx < len(self.well_start_ids) and fov_idx >= self.well_start_ids[well_idx]:
            well_idx += 1
        return well_idx - 1

    def __len__(self) -> int:
        if self._active_indices is not None:
            return len(self._active_indices)
        if self._shard_indices is not None:
            return len(self._shard_indices)
        return len(self._fovs)


def collate_fovs(batch) -> List[Tuple[FOV, dict]]:
    """Collate a list of FOVs into a batch."""
    return batch


def _column_prefixes(col_names: Sequence[str]) -> set:
    """Return non-METADATA feature prefixes present in a table's column names."""
    return {c.split("__", 1)[0] for c in col_names if "__" in c and not c.startswith("METADATA__")}


def _is_deep_checkpoint_valid(
    fov_prefix: str,
    output_dir: str,
    gpu_prefixes: Sequence[str],
    expected_cells: Optional[int] = None,
) -> bool:
    """Return True if `{fov_prefix}_deep.parquet` exists, has a valid Parquet footer,
    matches `expected_cells` (when given), and covers all requested `gpu_prefixes`."""
    deep_path = os.path.join(output_dir, f"{fov_prefix}_deep.parquet")
    meta = read_parquet_meta_safe(deep_path)
    if meta is None:
        return False
    n_rows, col_names = meta
    if expected_cells is not None and n_rows != expected_cells:
        return False
    if n_rows > 0 and gpu_prefixes:
        if not set(gpu_prefixes).issubset(_column_prefixes(col_names)):
            return False
    return True


def _is_fov_checkpoint_complete(
    fov_prefix: str,
    output_dir: str,
    cpu_prefixes: Sequence[str],
    gpu_prefixes: Sequence[str],
) -> Optional[dict]:
    """Check whether all per-FOV outputs for `fov_prefix` are intact on disk.

    Returns the parsed `{fov_prefix}_imdata.json` metadata dict if the FOV is complete
    and covers all requested CPU/GPU analysis prefixes; returns None if missing,
    incomplete, or corrupt (so the FOV will be safely recomputed).
    """
    imdata = read_json_safe(os.path.join(output_dir, f"{fov_prefix}_imdata.json"))
    if imdata is None or imdata.get("METADATA__Prefix") != fov_prefix:
        return None

    pq_path = os.path.join(output_dir, f"{fov_prefix}_cells.parquet")
    csv_path = os.path.join(output_dir, f"{fov_prefix}_cells.csv")
    exact_rows: Optional[int] = None
    if os.path.isfile(pq_path):
        cell_meta = read_parquet_meta_safe(pq_path)
        if cell_meta is None:
            return None
        n_rows, cell_cols = cell_meta
        exact_rows = n_rows
    elif os.path.isfile(csv_path):
        try:
            peek = pd.read_csv(csv_path, nrows=1)
            n_rows = len(peek)
            cell_cols = list(peek.columns)
        except pd.errors.EmptyDataError:
            n_rows = 0
            cell_cols = []
        except Exception:
            return None
    else:
        return None

    hybrid = bool(cpu_prefixes) and bool(gpu_prefixes)
    deep_cols: List[str] = []
    if hybrid:
        deep_meta = read_parquet_meta_safe(os.path.join(output_dir, f"{fov_prefix}_deep.parquet"))
        if deep_meta is None:
            return None
        deep_rows, deep_cols = deep_meta
        if exact_rows is not None and deep_rows != exact_rows:
            return None

    req_all = set(cpu_prefixes) | set(gpu_prefixes)
    completed_meta = imdata.get("METADATA__CompletedAnalyses")
    if isinstance(completed_meta, list):
        return imdata if req_all.issubset(set(completed_meta)) else None

    # Backward-compatible check for checkpoints created before METADATA__CompletedAnalyses
    if n_rows == 0:
        return imdata
    if hybrid:
        if not set(gpu_prefixes).issubset(_column_prefixes(deep_cols)):
            return None
        if not set(cpu_prefixes).issubset(_column_prefixes(cell_cols)):
            return None
        return imdata
    if not req_all.issubset(_column_prefixes(cell_cols)):
        return None
    return imdata


def _is_qc_output_complete(
    output_dir: str,
    output_tag: Optional[str],
    required_prefixes: Sequence[str],
    shard_prefixes: Collection[str],
) -> bool:
    """Return True if final QC outputs already exist intact and cover `required_prefixes`
    with no pending per-FOV cell tables left to merge for this shard."""
    name_prefix = f"{output_tag}_" if output_tag else ""
    all_meta = read_parquet_meta_safe(os.path.join(output_dir, f"{name_prefix}all_cells.parquet"))
    plate_meta = read_parquet_meta_safe(
        os.path.join(output_dir, f"{name_prefix}plate_cells.parquet")
    )
    if all_meta is None or plate_meta is None:
        return False

    # If any per-FOV cell table for this shard still sits unmerged, do not short-circuit.
    for pref in shard_prefixes:
        if os.path.exists(os.path.join(output_dir, f"{pref}_cells.parquet")) or os.path.exists(
            os.path.join(output_dir, f"{pref}_cells.csv")
        ):
            return False

    all_rows, all_cols = all_meta
    if all_rows > 0 and required_prefixes:
        if not set(required_prefixes).issubset(_column_prefixes(all_cols)):
            return False
    return True


def analyze_fov(
    fov: FOV,
    analyses: List[CellAnalysisMixin],
    cell_probabilities: np.ndarray,
    well_idx: int,
    output_dir: Optional[str] = None,
    deallocate_when_done: bool = True,
    overwrite_analyses: bool = True,
    completed_analyses: Optional[List[str]] = None,
):
    """For analyzing a single FOV, as a multiprocess task.

    It's assumed the FOVs has been segmented, but this will call create cells on FOVs.

    Args:
        fov (FOV): The FOV to analyze.
        analyses (List[CellAnalysisMixin]): The analyses to run.
        cell_probabilities (np.ndarray): List of segmentation probabilities for each cell.
        well_idx (int): Index of the well. Exists for multiprocessed setups.
        output_dir (str, optional): The directory to save the output files. None if not saving.
        deallocate_when_done (bool): Whether to deallocate the FOV when done. Defaults to True.
        overwrite_analyses (bool): If cell analyses should be overwritten. Defaults to True.
        completed_analyses (List[str], optional): Full list of completed analysis prefixes
            (CPU + GPU) recorded in `{prefix}_imdata.json` for fast crash-resume.

    Returns:
        Tuple[int, dict]: well_idx and the FOV metadata
    """
    orig_prefixes = [a.prefix for a in analyses]
    cell_save_path = fov.csv_path
    # Default to compact direct Parquet per FOV (eliminates slow 7k-column ASCII CSV round-trip).
    if cell_save_path is None:
        if output_dir is not None:
            pq_candidate = os.path.join(output_dir, f"{fov.prefix}_cells.parquet")
            csv_candidate = os.path.join(output_dir, f"{fov.prefix}_cells.csv")
            if (
                (not overwrite_analyses)
                and (not os.path.exists(pq_candidate))
                and os.path.exists(csv_candidate)
            ):
                cell_save_path = csv_candidate
            else:
                cell_save_path = pq_candidate
            fov.set_csv_path(cell_save_path)

    # If cells need to be constructed from scratch.
    from_scratch = True

    # Only load if it's append mode and the file exists.
    # If it's unsuccessful, warn and load from scratch.
    if (not overwrite_analyses) and cell_save_path is not None and os.path.exists(cell_save_path):
        if not FOVDeserializer.cells_from_csv(fov):
            get_paralogger().warning(
                "Failed to load FOV cells from file %s. Recreating cells. Old data will be lost.",
                fov.csv_path,
            )
        elif len(fov.cells) != fov.masks.max():
            get_paralogger().warning(
                "Loaded cell count doesn't match FOV mask cell count. Path: %s", fov.csv_path
            )
        else:
            from_scratch = False

    if from_scratch:
        FOVManager.construct_cells(fov, cell_probabilities)

    # Only do analyses not done already when not overwriting.
    completed_analysis_prefixes = set()
    if not overwrite_analyses and len(fov.cells) > 0:
        cell = fov.cells[0]

        unique_prefixes = np.unique(
            [
                k[: k.index("__")]
                for k in cell.to_dict().keys()
                if "__" in k and not k.startswith("METADATA__")
            ]
        )
        completed_analysis_prefixes = set(unique_prefixes.tolist())

    analyses = [
        analysis for analysis in analyses if analysis.prefix not in completed_analysis_prefixes
    ]

    for cell in fov.cells:
        for analysis in analyses:
            analysis.analyze_cell(cell, fov)

    if output_dir is not None:
        # Only save if stuff has been updated or cell file doesn't exist yet.
        if analyses or overwrite_analyses or not os.path.exists(cell_save_path):
            if cell_save_path.endswith(".csv"):
                fov.to_csv(cell_save_path)
            else:
                fov.to_parquet(cell_save_path)
        all_done = sorted(
            completed_analysis_prefixes | set(orig_prefixes) | set(completed_analyses or [])
        )
        fov.to_json(
            os.path.join(output_dir, f"{fov.prefix}_imdata.json"),
            extra_metadata={"METADATA__CompletedAnalyses": all_done},
        )

    fov_metadata_dict = fov.get_metadata_dict()

    if deallocate_when_done:
        fov.deallocate()

    return well_idx, fov_metadata_dict


def _save_seg_during_analysis(
    segmentor: Union[DefaultCellposeSegmentor, ThreeChannelCellposeSegmentor],
    seg_output: SegmentationOutputGeneric,
    fov: FOV,
):
    """Save the segmentation output and returns the FOV prefix for deallocation."""
    segmentor.save_seg_output(seg_output, segmentor.get_seg_path(fov))
    return fov.prefix


def _save_deep_parquet(df: pd.DataFrame, out_path: str, fov_prefix: str) -> str:
    """Persist batched GPU deep features for one FOV atomically on io_pool."""
    atomic_write_parquet(df, out_path, compression="snappy")
    return fov_prefix


def _run_gpu_analyses_on_fov(
    fov: FOV,
    gpu_analyses: List[CellAnalysisMixin],
    cell_probabilities: np.ndarray,
) -> pd.DataFrame:
    """Run all FOV-batched GPU feature extractors on a single FOV in the main process
    (single shared CUDA model, zero worker duplication, zero Torch Hub race)."""
    FOVManager.construct_cells(fov, cell_probabilities)
    if len(fov.cells) == 0:
        return pd.DataFrame(columns=["METADATA__OutlineIdx"])

    dfs = []
    for analysis in gpu_analyses:
        part = analysis.extract_fov_dataframe(fov)
        if part is not None and len(part.columns) > 1:
            dfs.append(part)

    if not dfs:
        return pd.DataFrame({"METADATA__OutlineIdx": [int(c.outline_idx) for c in fov.cells]})

    merged = dfs[0]
    for extra in dfs[1:]:
        merged = merged.merge(extra, on="METADATA__OutlineIdx", how="outer", validate="1:1")
    return merged


def _init_cpu_analysis_worker() -> None:
    """Pin BLAS/OpenMP/OpenCV thread pools to 1 thread inside each CPU worker
    process to prevent N_workers x N_cores thread oversubscription."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass


def _read_completed_fov_embedding_prefixes(fov_output_path: str) -> set:
    """Return FOV prefixes already stored in an existing ``fov_embeddings.parquet`` table."""
    if not os.path.exists(fov_output_path):
        return set()
    try:
        df = pd.read_parquet(fov_output_path, columns=["METADATA__FOV_Prefix"])
        return set(df["METADATA__FOV_Prefix"].dropna().astype(str).tolist())
    except Exception:
        return set()


def _save_fov_embeddings_table(
    new_rows: List[dict],
    fov_output_path: str,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Merge newly extracted FOV embeddings with any prior resume checkpoint and write atomically."""
    new_df = pd.DataFrame(new_rows) if new_rows else pd.DataFrame(columns=["METADATA__FOV_Prefix"])
    if (not overwrite) and os.path.exists(fov_output_path):
        try:
            old_df = pd.read_parquet(fov_output_path)
            if len(old_df) > 0:
                if len(new_df) > 0:
                    new_prefixes = set(new_df["METADATA__FOV_Prefix"].astype(str))
                    old_df = old_df[~old_df["METADATA__FOV_Prefix"].astype(str).isin(new_prefixes)]
                    out_df = pd.concat([old_df, new_df], ignore_index=True)
                else:
                    out_df = old_df
            else:
                out_df = new_df
        except Exception:
            out_df = new_df
    else:
        out_df = new_df

    if len(out_df) > 0 and "METADATA__FOV_Prefix" in out_df.columns:
        out_df = out_df.sort_values("METADATA__FOV_Prefix").reset_index(drop=True)
    atomic_write_parquet(out_df, fov_output_path, compression="snappy")
    return out_df


def _create_virtual_staining_translator(
    vs_cfg: Optional[VirtualStainingConfig],
):
    """Instantiate a ``VirtualCPTranslator`` only when virtual staining is explicitly enabled."""
    if vs_cfg is None or not getattr(vs_cfg, "enabled", False):
        return None
    from paracell.virtual_staining.inference import VirtualCPTranslator

    return VirtualCPTranslator(
        checkpoint_path=vs_cfg.checkpoint_path,
        hf_repo_id=vs_cfg.hf_repo_id,
        hf_filename=vs_cfg.hf_filename,
        encoder_name=vs_cfg.encoder_name,
        use_tie_dpc=vs_cfg.use_tie_dpc,
        out_chans=len(vs_cfg.output_channels),
        tile_mode=vs_cfg.tile_mode,
        tile_size=vs_cfg.tile_size,
        tile_overlap=vs_cfg.tile_overlap,
        batch_size=vs_cfg.batch_size,
        work_size=vs_cfg.work_size,
    )


def _apply_virtual_staining_to_fov(
    fov: FOV,
    translator,
    vs_cfg: VirtualStainingConfig,
    output_dir: str,
) -> None:
    save_dir = None
    if vs_cfg.save_virtual_tiffs:
        save_dir = vs_cfg.virtual_tiff_dir or os.path.join(output_dir, "virtual_stains")
    translator.translate_fov(
        fov,
        input_channels=vs_cfg.input_channels,
        output_channels=vs_cfg.output_channels,
        channel_strategy=vs_cfg.channel_strategy,
        output_prefix=vs_cfg.output_prefix,
        restore_orig_shape=vs_cfg.restore_orig_shape,
        save_dir=save_dir,
    )


def run_fov_embeddings_batch(
    fov_extractors: Sequence[object],
    dataloader: DataLoader[FOVTorchDataset],
    output_dir: str,
    output_tag: Optional[str] = None,
    overwrite: bool = False,
    virtual_staining_translator=None,
    virtual_staining_config: Optional[VirtualStainingConfig] = None,
) -> pd.DataFrame:
    """Run segmentation-free FOV-level foundation extraction over ``dataloader``.

    Skips instance segmentation completely and writes an atomic, resumable
    ``{output_tag}_fov_embeddings.parquet`` (or ``fov_embeddings.parquet``) table.
    """
    file_prefix = f"{output_tag}_" if output_tag else ""
    fov_output_path = os.path.join(output_dir, f"{file_prefix}fov_embeddings.parquet")
    existing_prefixes = (
        set() if overwrite else _read_completed_fov_embedding_prefixes(fov_output_path)
    )
    new_rows: List[dict] = []

    total_fovs = len(dataloader.dataset)
    progress_bar = tqdm(total=total_fovs, desc="FOV embeddings")
    for batch in iter(dataloader):
        for fov, data in batch:
            try:
                if fov.prefix not in existing_prefixes:
                    if (
                        virtual_staining_translator is not None
                        and virtual_staining_config is not None
                    ):
                        _apply_virtual_staining_to_fov(
                            fov, virtual_staining_translator, virtual_staining_config, output_dir
                        )
                    rec: dict = {"METADATA__FOV_Prefix": fov.prefix}
                    for ext in fov_extractors:
                        rec.update(ext.extract_fov_embedding(fov))
                    new_rows.append(rec)
                dataloader.dataset._wells[data["well_idx"]].add_fov_metadata_dict(
                    fov.get_metadata_dict()
                )
            finally:
                fov.deallocate()
                progress_bar.update(1)
    progress_bar.close()

    return _save_fov_embeddings_table(new_rows, fov_output_path, overwrite=overwrite)


def segment_and_analyze_batch(
    segmentor: Union[DefaultCellposeSegmentor, ThreeChannelCellposeSegmentor],
    analyses: List[CellAnalysisMixin],
    dataloader: DataLoader[FOVTorchDataset],
    output_dir: str,
    analysis_workers: int = 8,
    seg_override: bool = False,
    analysis_override: bool = True,
    fov_extractors: Optional[Sequence[object]] = None,
    fov_output_path: Optional[str] = None,
    virtual_staining_translator=None,
    virtual_staining_config: Optional[VirtualStainingConfig] = None,
):
    # Partition analyses into centralized batched GPU extractors vs CPU multiprocessing workers.
    gpu_analyses = [a for a in analyses if getattr(a, "supports_fov_batch", False)]
    cpu_analyses = [a for a in analyses if not getattr(a, "supports_fov_batch", False)]
    cpu_prefixes = [a.prefix for a in cpu_analyses]
    gpu_prefixes = [a.prefix for a in gpu_analyses]
    all_completed_prefixes = sorted(set(cpu_prefixes) | set(gpu_prefixes))

    total_fovs = len(dataloader.dataset)
    if total_fovs == 0:
        return

    # For compatibility with cuda and spawn multiprocessing.
    set_start_method("spawn", force=True)
    load_segmentor = CellposeLoadSegmentor(segmentor.save_compressed)
    load_segmentor.set_seg_dir(output_dir)
    io_pool_futures = set()
    deep_io_futures = set()
    analysis_pool_futures = set()

    to_deallocate = {}
    fov_emb_rows: List[dict] = []
    existing_fov_prefixes = (
        set()
        if (analysis_override or not fov_output_path)
        else _read_completed_fov_embedding_prefixes(fov_output_path)
    )

    with ThreadPoolExecutor(max_workers=10) as io_pool:
        with ProcessPoolExecutor(
            max_workers=max(1, analysis_workers),
            initializer=_init_cpu_analysis_worker,
        ) as analysis_pool:
            progress_bar = tqdm(total=total_fovs, desc="FOVs")

            def deallocate_when_done(fov_prefix: str):
                if fov_prefix not in to_deallocate:
                    return
                to_deallocate[fov_prefix]["count"] -= 1
                if to_deallocate[fov_prefix]["count"] <= 0:
                    to_deallocate[fov_prefix]["fov"].deallocate()
                    del to_deallocate[fov_prefix]

            def analysis_completed(future):
                well_idx, fov_metadata_dict = future.result()
                dataloader.dataset._wells[well_idx].add_fov_metadata_dict(fov_metadata_dict)
                progress_bar.update(1)
                fov_prefix = fov_metadata_dict["METADATA__Prefix"]
                deallocate_when_done(fov_prefix)

            for batch in iter(dataloader):
                active_batch = []
                for fov, data in batch:
                    if (not seg_override) and (not analysis_override):
                        imdata = _is_fov_checkpoint_complete(
                            fov.prefix, output_dir, cpu_prefixes, gpu_prefixes
                        )
                        if imdata is not None:
                            dataloader.dataset._wells[data["well_idx"]].add_fov_metadata_dict(
                                imdata
                            )
                            progress_bar.update(1)
                            fov.deallocate()
                            continue
                    active_batch.append((fov, data))

                if not active_batch:
                    continue

                if virtual_staining_translator is not None and virtual_staining_config is not None:
                    for fov, _ in active_batch:
                        _apply_virtual_staining_to_fov(
                            fov, virtual_staining_translator, virtual_staining_config, output_dir
                        )

                newly_segmented = []
                seg_outputs: List[Optional[SegmentationOutputGeneric]] = [None] * len(active_batch)
                loaded_flags = [False] * len(active_batch)
                uncached_indices: List[int] = []
                uncached_fovs: List[FOV] = []

                for b_idx, (fov, _) in enumerate(active_batch):
                    seg_path = load_segmentor.get_seg_path(fov, update_fov=True)
                    if not seg_override and os.path.exists(seg_path):
                        try:
                            seg_outputs[b_idx] = load_segmentor.segment_fov(fov)
                            loaded_flags[b_idx] = True
                            continue
                        except (zipfile.BadZipFile, ValueError, OSError) as _:
                            get_paralogger().warning(
                                "Failed to load FOV segmentation. Possible corrupted file? %s",
                                seg_path,
                            )
                    uncached_indices.append(b_idx)
                    uncached_fovs.append(fov)

                if uncached_fovs:
                    if hasattr(segmentor, "bulk_segment_fovs"):
                        fresh_outputs = segmentor.bulk_segment_fovs(uncached_fovs, update_fovs=True)
                    else:
                        fresh_outputs = [segmentor.segment_fov(f) for f in uncached_fovs]
                    for b_idx, fov, seg_out in zip(uncached_indices, uncached_fovs, fresh_outputs):
                        seg_outputs[b_idx] = seg_out
                        newly_segmented.append((fov, seg_out))

                for b_idx, (fov, _) in enumerate(active_batch):
                    # Refcount = 1 (analysis step) + 1 (if newly segmented mask needs saving)
                    to_deallocate[fov.prefix] = {
                        "count": 1 + (0 if loaded_flags[b_idx] else 1),
                        "fov": fov,
                    }

                # 0. Optional multiscale FOV-level embeddings (embedding_mode="both"), sharing the exact
                #    same GPU _ModelCache weights and already-loaded FOV TIFF arrays in RAM.
                if fov_extractors:
                    for fov, _ in active_batch:
                        if fov.prefix not in existing_fov_prefixes:
                            rec: dict = {"METADATA__FOV_Prefix": fov.prefix}
                            for ext in fov_extractors:
                                rec.update(ext.extract_fov_embedding(fov))
                            fov_emb_rows.append(rec)
                        if not gpu_analyses:
                            fov.processed_channels.clear()

                # 1. Run batched GPU deep feature extractors on the single main-process GPU model
                #    while CPU workers chew on prior FOVs concurrently.
                if gpu_analyses:
                    for (fov, data), seg_outs in zip(active_batch, seg_outputs):
                        if cpu_analyses:
                            expected_cells = int(fov.masks.max()) if fov.masks is not None else None
                            if (not analysis_override) and _is_deep_checkpoint_valid(
                                fov.prefix, output_dir, gpu_prefixes, expected_cells=expected_cells
                            ):
                                continue
                            deep_df = _run_gpu_analyses_on_fov(
                                fov, gpu_analyses, seg_outs.mask_probabilities
                            )
                            deep_path = os.path.join(output_dir, f"{fov.prefix}_deep.parquet")
                            deep_io_futures.add(
                                io_pool.submit(_save_deep_parquet, deep_df, deep_path, fov.prefix)
                            )
                            # Clear transient float32 channels & cell objects before pickling FOV to CPU workers
                            fov.processed_channels.clear()
                            for c in fov.cells:
                                c.deallocate()
                            fov._cells = []
                        else:
                            # GPU-only mode: combine cell metadata with deep_df directly and skip CPU pool
                            deep_df = _run_gpu_analyses_on_fov(
                                fov, gpu_analyses, seg_outs.mask_probabilities
                            )
                            meta_df = fov.cells_to_df()
                            if len(meta_df) > 0 and len(deep_df.columns) > 1:
                                out_df = meta_df.merge(
                                    deep_df, on="METADATA__OutlineIdx", how="left", validate="1:1"
                                )
                            else:
                                out_df = meta_df
                            pq_path = os.path.join(output_dir, f"{fov.prefix}_cells.parquet")
                            fov.set_csv_path(pq_path)
                            atomic_write_parquet(out_df, pq_path, compression="snappy")
                            fov.to_json(
                                os.path.join(output_dir, f"{fov.prefix}_imdata.json"),
                                extra_metadata={
                                    "METADATA__CompletedAnalyses": all_completed_prefixes
                                },
                            )
                            dataloader.dataset._wells[data["well_idx"]].add_fov_metadata_dict(
                                fov.get_metadata_dict()
                            )
                            progress_bar.update(1)
                            deallocate_when_done(fov.prefix)

                # Drain finished async I/O futures continuously to keep memory bounded.
                if io_pool_futures:
                    done_io, io_pool_futures = wait(
                        io_pool_futures, timeout=0, return_when=FIRST_COMPLETED
                    )
                    for future in done_io:
                        deallocate_when_done(future.result())
                if deep_io_futures:
                    done_deep, deep_io_futures = wait(
                        deep_io_futures, timeout=0, return_when=FIRST_COMPLETED
                    )
                    for future in done_deep:
                        future.result()

                # 2. Submit CPU-only engineered analyses to ProcessPoolExecutor (no CUDA in child workers!)
                if cpu_analyses:
                    while len(analysis_pool_futures) >= analysis_workers:
                        done, analysis_pool_futures = wait(
                            analysis_pool_futures, return_when=FIRST_COMPLETED
                        )
                        for future in done:
                            analysis_completed(future)

                    for (fov, data), seg_outs in zip(active_batch, seg_outputs):
                        well_idx = data["well_idx"]
                        future = analysis_pool.submit(
                            analyze_fov,
                            fov,
                            cpu_analyses,
                            seg_outs.mask_probabilities,
                            well_idx,
                            output_dir,
                            True,
                            analysis_override,
                            all_completed_prefixes,
                        )
                        analysis_pool_futures.add(future)

                # 3. Save newly segmented masks asynchronously.
                for fov, seg_output in newly_segmented:
                    future = io_pool.submit(_save_seg_during_analysis, segmentor, seg_output, fov)
                    io_pool_futures.add(future)

            for future in as_completed(io_pool_futures):
                deallocate_when_done(future.result())
            for future in as_completed(deep_io_futures):
                future.result()
            for future in as_completed(analysis_pool_futures):
                analysis_completed(future)

    if fov_extractors and fov_output_path and (fov_emb_rows or not os.path.exists(fov_output_path)):
        _save_fov_embeddings_table(fov_emb_rows, fov_output_path, overwrite=analysis_override)


def run_illumcor(
    config: IlluminationCorrectionConfig,
    image_dir: str,
    output_dir: str,
    channels: Optional[List[str]],
    n_workers: int = 8,
) -> str:
    """Run illumination correction on the images in the given directory.

    Note: illumcor won't run if the config has it disabled.

    Args:
        config: The configuration for the illumination correction.
        image_dir: The directory containing the images to be corrected.
        channels: The channels to be corrected.
        n_workers: The number of workers to use for the illumination correction.

    Returns:
        Path containing the images(corrected if illumcor runs).
    """
    illumcor_path = config.illumcor_path
    illumcor_model_path = config.illumcor_model_path
    if config.illumcor_path is None or config.illumcor_path == "default":
        illumcor_path = os.path.join(output_dir, "illumcor")
    os.makedirs(illumcor_path, exist_ok=True)

    if config.illumcor_model_path is None or config.illumcor_model_path == "default":
        illumcor_model_path = os.path.join(illumcor_path, "illumcor_funcs.npy")

    # Fit and save illumination correction
    illumcor = BaSiCPyWrapper(
        model_path=illumcor_model_path,
        input_path=image_dir,
        output_path=illumcor_path,
        channels=channels,
        n_workers=n_workers,
    )

    if not config.use_illumcor:
        return image_dir

    logger = get_paralogger()

    # Fit to all channels; save corrected images to INTERMEDIATE_DIR; save illumcor functions to INTERMEDIATE_DIR
    if illumcor.is_loaded():
        logger.info("illumcor model loaded. Transforming all channels...")
        illumcor.transform_all()
    else:
        logger.info("illumcor model not loaded. Fitting to all channels...")
        illumcor.fit_transform_all()

    illumcor.save(os.path.join(illumcor_path, "illumcor_funcs.npy"))

    return illumcor_path


def _unify_arrow_type(t1, t2):
    """Promote two PyArrow column types to a common lossless type across per-FOV tables."""
    import pyarrow as pa

    if t1 == t2:
        return t1
    if pa.types.is_null(t1):
        return t2
    if pa.types.is_null(t2):
        return t1
    if pa.types.is_floating(t1) and pa.types.is_floating(t2):
        return (
            pa.float64() if (pa.types.is_float64(t1) or pa.types.is_float64(t2)) else pa.float32()
        )
    if (pa.types.is_integer(t1) and pa.types.is_floating(t2)) or (
        pa.types.is_floating(t1) and pa.types.is_integer(t2)
    ):
        return pa.float64()
    if pa.types.is_integer(t1) and pa.types.is_integer(t2):
        return pa.int64()
    if pa.types.is_boolean(t1) and pa.types.is_boolean(t2):
        return pa.bool_()
    return pa.string()


def _merge_fov_deep(df: pd.DataFrame, deep_path: str) -> pd.DataFrame:
    if os.path.exists(deep_path) and len(df) > 0:
        deep_df = pd.read_parquet(deep_path)
        if len(deep_df) > 0 and len(deep_df.columns) > 1:
            new_cols = [
                c for c in deep_df.columns if c == "METADATA__OutlineIdx" or c not in df.columns
            ]
            df = df.merge(deep_df[new_cols], on="METADATA__OutlineIdx", how="left", validate="1:1")
    return df


def run_quality_control(
    output_dir: str,
    fov_prefixes: Optional[Collection[str]] = None,
    output_tag: Optional[str] = None,
    backend: str = "auto",
    row_group_fovs: int = 64,
):
    """Stream-aggregate per-FOV Parquet (or legacy CSV) tables and companion batched GPU
    `*_deep.parquet` tables into `all_cells.parquet` and `plate_cells.parquet` in O(1) RAM.

    Uses a two-pass PyArrow ParquetWriter pipeline so full multi-thousand-FOV plates
    (e.g., 3,456 FOVs / ~750k cells × 6,400 features) aggregate in <1 GB peak RAM instead
    of materializing all DataFrames simultaneously with `pd.concat`. When ``polars`` is
    installed (and ``backend="auto"`` or ``"polars"``), per-FOV joins, type alignment, and
    FOV aggregation run multi-threaded in Rust with zero-copy Arrow handoff.

    Args:
        output_dir (str): Directory holding the per-FOV tables.
        fov_prefixes (Collection[str], optional): Restrict aggregation to these FOV
            prefixes (used by sharded runs so a shard never touches other shards' files).
            None aggregates every FOV in the directory (original behaviour).
        output_tag (str, optional): When given, outputs are written as
            `<tag>_all_cells.parquet` / `<tag>_plate_cells.parquet` (e.g. `shard_0_of_4`)
            instead of the unsharded names.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    def _keep(path: str, suffix: str) -> bool:
        if fov_prefixes is None:
            return True
        return os.path.basename(path)[: -len(suffix)] in fov_prefixes

    cell_pq_paths = sorted(
        p
        for p in glob.glob(os.path.join(output_dir, "*_cells.parquet"))
        if not p.endswith(("all_cells.parquet", "plate_cells.parquet"))
        and _keep(p, "_cells.parquet")
    )
    cell_csv_paths = sorted(
        p
        for p in glob.glob(os.path.join(output_dir, "*_cells.csv"))
        if not p.endswith(("all_cells.csv", "plate_cells.csv")) and _keep(p, "_cells.csv")
    )
    deep_pq_paths = sorted(
        p
        for p in glob.glob(os.path.join(output_dir, "*_deep.parquet"))
        if _keep(p, "_deep.parquet")
    )
    name_prefix = f"{output_tag}_" if output_tag else ""

    fov_items: List[Tuple[str, str, str]] = []
    seen_prefixes = set()
    for path in cell_pq_paths:
        prefix = os.path.basename(path)[: -len("_cells.parquet")]
        seen_prefixes.add(prefix)
        fov_items.append((prefix, path, "parquet"))
    for path in cell_csv_paths:
        prefix = os.path.basename(path)[: -len("_cells.csv")]
        if prefix not in seen_prefixes:
            seen_prefixes.add(prefix)
            fov_items.append((prefix, path, "csv"))

    if len(fov_items) == 0:
        logger = get_paralogger()
        existing_all = os.path.join(output_dir, f"{name_prefix}all_cells.parquet")
        if read_parquet_meta_safe(existing_all) is not None:
            logger.info(
                "Quality control output %s already exists; skipping re-aggregation.", existing_all
            )
        else:
            logger.warning("No per-FOV cell tables found during quality control.")
        return

    # Pass 1: Discover unified Arrow schema from file footers (zero cell data loaded for Parquets).
    col_order: List[str] = []
    col_types: dict = {}

    def _register_schema(schema: pa.Schema, skip_existing: bool = False):
        for field in schema:
            name = field.name
            if name.startswith("__index_level_"):
                continue
            if name not in col_types:
                col_order.append(name)
                col_types[name] = field.type
            elif not skip_existing:
                col_types[name] = _unify_arrow_type(col_types[name], field.type)

    for prefix, path, kind in fov_items:
        if kind == "parquet":
            _register_schema(pq.read_schema(path), skip_existing=False)
        else:
            try:
                tmp_df = pd.read_csv(path, low_memory=False)
            except pd.errors.EmptyDataError:
                tmp_df = pd.DataFrame()
            if len(tmp_df.columns) > 0:
                _register_schema(
                    pa.Schema.from_pandas(tmp_df, preserve_index=False), skip_existing=False
                )
        deep_path = os.path.join(output_dir, f"{prefix}_deep.parquet")
        if os.path.exists(deep_path):
            d_schema = pq.read_schema(deep_path)
            if len(d_schema) > 1:
                _register_schema(d_schema, skip_existing=True)

    unified_fields = [
        pa.field(c, pa.float64() if pa.types.is_null(col_types[c]) else col_types[c])
        for c in col_order
    ]
    unified_schema = pa.schema(unified_fields)

    from paracell.utils.tabular import read_and_align_fov_polars, resolve_table_backend

    resolved_backend = resolve_table_backend(backend)
    all_cells_path = os.path.join(output_dir, f"{name_prefix}all_cells.parquet")
    plate_cells_path = os.path.join(output_dir, f"{name_prefix}plate_cells.parquet")
    all_cells_tmp = f"{all_cells_path}.tmp.{os.getpid()}"

    # Pass 2: Stream FOVs in buffered RowGroups (~64 FOVs per RowGroup instead of 1/FOV)
    # with dictionary/statistics disabled so wide 6,460-column plates stay <1.5 GB RAM instead of
    # pinning 22M+ ColumnChunk metadata/dictionary buffers in C++ heap until writer.close().
    # Accumulate compact 1D float64 FOV summary rows (~178 MB total for 3,456 FOVs vs ~5 GB of DataFrames).
    summary_feat_cols: Optional[List[str]] = None
    summary_prefixes: List[str] = []
    summary_counts: List[int] = []
    summary_counts_filt: List[float] = []
    summary_feat_rows: List[np.ndarray] = []

    def _record_fov_summary(fov_part: pd.DataFrame) -> None:
        nonlocal summary_feat_cols
        if len(fov_part) == 0:
            return
        meta_keys = (
            "METADATA__FOV_Prefix",
            "METADATA__Cell_Count",
            "METADATA__Cell_Count_Filtered",
        )
        part_feat_cols = [c for c in fov_part.columns if c not in meta_keys]
        if summary_feat_cols is None:
            summary_feat_cols = part_feat_cols
        elif part_feat_cols != summary_feat_cols:
            fov_part = fov_part.reindex(columns=[*meta_keys, *summary_feat_cols])
        vals = (
            fov_part[summary_feat_cols].to_numpy(dtype=np.float64, copy=True)
            if summary_feat_cols
            else np.empty((len(fov_part), 0), dtype=np.float64)
        )
        prefs = fov_part["METADATA__FOV_Prefix"].tolist()
        cnts = fov_part["METADATA__Cell_Count"].to_numpy(dtype=np.int64).tolist()
        cnts_f = fov_part["METADATA__Cell_Count_Filtered"].to_numpy(dtype=np.float64).tolist()
        for r_i in range(len(prefs)):
            summary_prefixes.append(str(prefs[r_i]))
            summary_counts.append(int(cnts[r_i]))
            summary_counts_filt.append(float(cnts_f[r_i]))
            summary_feat_rows.append(vals[r_i])

    total_rows = 0
    rg_tables: List[pa.Table] = []
    rg_rows = 0
    rg_flush_fovs = max(1, int(row_group_fovs))
    rg_flush_max_rows = 20000

    writer = pq.ParquetWriter(
        all_cells_tmp,
        unified_schema,
        compression="snappy",
        use_dictionary=False,
        write_statistics=False,
    )

    def _flush_rg_buffer() -> None:
        nonlocal rg_rows
        if not rg_tables:
            return
        combined = (
            rg_tables[0]
            if len(rg_tables) == 1
            else pa.concat_tables(rg_tables, promote_options="none")
        )
        writer.write_table(combined)
        rg_tables.clear()
        rg_rows = 0
        del combined
        try:
            pa.default_memory_pool().release_unused()
        except Exception:
            pass

    try:
        for prefix, path, kind in fov_items:
            deep_path = os.path.join(output_dir, f"{prefix}_deep.parquet")
            if resolved_backend == "polars":
                table = read_and_align_fov_polars(path, kind, deep_path, unified_schema)
                if table is None:
                    continue
                fov_part = aggregate_fov_cells(table, backend="polars")
                _record_fov_summary(fov_part)
                del fov_part
                total_rows += table.num_rows
                rg_tables.append(table)
                rg_rows += table.num_rows
                if len(rg_tables) >= rg_flush_fovs or rg_rows >= rg_flush_max_rows:
                    _flush_rg_buffer()
                continue

            if kind == "parquet":
                df = pd.read_parquet(path)
            else:
                try:
                    df = pd.read_csv(path, low_memory=False)
                except pd.errors.EmptyDataError:
                    df = pd.DataFrame()
            df = _merge_fov_deep(df, deep_path)
            if len(df) == 0:
                continue

            # Align columns to unified_schema cleanly without DataFrame fragmentation
            missing = {}
            for field in unified_fields:
                if field.name not in df.columns:
                    if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                        missing[field.name] = pd.Series(
                            [None] * len(df), index=df.index, dtype="object"
                        )
                    elif pa.types.is_boolean(field.type):
                        missing[field.name] = pd.Series(
                            [pd.NA] * len(df), index=df.index, dtype="boolean"
                        )
                    elif pa.types.is_integer(field.type):
                        missing[field.name] = pd.Series(
                            [pd.NA] * len(df), index=df.index, dtype="Int64"
                        )
                    elif pa.types.is_float32(field.type):
                        missing[field.name] = np.full(len(df), np.nan, dtype=np.float32)
                    else:
                        missing[field.name] = np.full(len(df), np.nan, dtype=np.float64)
            if missing:
                df = pd.concat([df, pd.DataFrame(missing, index=df.index)], axis=1)
            df = df[col_order]

            table = pa.Table.from_pandas(
                df, schema=unified_schema, preserve_index=False, safe=False
            )
            fov_part = aggregate_fov_cells(df, backend="pandas")
            _record_fov_summary(fov_part)
            del df, fov_part
            total_rows += table.num_rows
            rg_tables.append(table)
            rg_rows += table.num_rows
            if len(rg_tables) >= rg_flush_fovs or rg_rows >= rg_flush_max_rows:
                _flush_rg_buffer()

        _flush_rg_buffer()
        if total_rows == 0:
            empty_arrays = [pa.array([], type=f.type) for f in unified_fields]
            writer.write_table(pa.Table.from_arrays(empty_arrays, schema=unified_schema))
    except BaseException:
        rg_tables.clear()
        writer.close()
        if os.path.exists(all_cells_tmp):
            try:
                os.remove(all_cells_tmp)
            except OSError:
                pass
        raise
    else:
        writer.close()

    if summary_prefixes:
        feat_cols = summary_feat_cols or []
        feat_mat = (
            np.vstack(summary_feat_rows)
            if feat_cols
            else np.empty((len(summary_prefixes), 0), dtype=np.float64)
        )
        summary_feat_rows.clear()
        cf_np = np.asarray(summary_counts_filt, dtype=np.float64)
        cf_col = cf_np if np.isnan(cf_np).any() else cf_np.astype(np.int64)
        meta_df = pd.DataFrame(
            {
                "METADATA__FOV_Prefix": summary_prefixes,
                "METADATA__Cell_Count": np.asarray(summary_counts, dtype=np.int64),
                "METADATA__Cell_Count_Filtered": cf_col,
            }
        )
        # Re-aggregate cleanly in the rare event two input files share the same FOV prefix
        if meta_df["METADATA__FOV_Prefix"].duplicated().any():
            uniq_prefs = sorted(meta_df["METADATA__FOV_Prefix"].unique().tolist())
            agg_cnt = np.zeros(len(uniq_prefs), dtype=np.int64)
            agg_cnt_f = np.zeros(len(uniq_prefs), dtype=np.float64)
            agg_mat = np.full((len(uniq_prefs), len(feat_cols)), np.nan, dtype=np.float64)
            pref_arr = meta_df["METADATA__FOV_Prefix"].to_numpy()
            c_arr = meta_df["METADATA__Cell_Count"].to_numpy(dtype=np.int64)
            cf_arr = np.nan_to_num(cf_np, nan=0.0)
            for u_i, pv in enumerate(uniq_prefs):
                m_idx = np.flatnonzero(pref_arr == pv)
                agg_cnt[u_i] = int(c_arr[m_idx].sum())
                gw = cf_arr[m_idx].astype(np.float64)
                wsum = float(gw.sum())
                agg_cnt_f[u_i] = wsum
                if wsum > 0 and len(feat_cols) > 0:
                    valid_m = gw > 0
                    agg_mat[u_i] = (feat_mat[m_idx[valid_m]] * gw[valid_m, None]).sum(axis=0) / wsum
            agg_cf_col = agg_cnt_f if np.isnan(cf_np).any() else agg_cnt_f.astype(np.int64)
            meta_df = pd.DataFrame(
                {
                    "METADATA__FOV_Prefix": uniq_prefs,
                    "METADATA__Cell_Count": agg_cnt,
                    "METADATA__Cell_Count_Filtered": agg_cf_col,
                }
            )
            feat_mat = agg_mat
        else:
            order = np.argsort(meta_df["METADATA__FOV_Prefix"].to_numpy(dtype=str))
            meta_df = meta_df.iloc[order].reset_index(drop=True)
            if len(feat_cols) > 0:
                feat_mat = feat_mat[order]
        fov_cells = (
            pd.concat([meta_df, pd.DataFrame(feat_mat, columns=feat_cols)], axis=1)
            if feat_cols
            else meta_df
        )
    else:
        fov_cells = pd.DataFrame(
            columns=[
                "METADATA__FOV_Prefix",
                "METADATA__Cell_Count",
                "METADATA__Cell_Count_Filtered",
            ]
        )
    atomic_write_parquet(fov_cells, plate_cells_path, compression="snappy")
    os.replace(all_cells_tmp, all_cells_path)

    for path in cell_pq_paths + cell_csv_paths + deep_pq_paths:
        if os.path.exists(path):
            os.remove(path)


def run_analysis(config: AnalysisPipelineConfig):
    """Main entry point for the analysis pipeline.
    Segments cells, and then preforms feature extraction.
    """

    warnings.filterwarnings("ignore", message=".*xFormers is available.*")
    logging.getLogger("torch.hub").setLevel(logging.ERROR)

    os.makedirs(config.output_dir, exist_ok=True)

    # Sharded runs (num_shards > 1) share an output dir, so every file that is
    # written once per run gets a shard tag. Unsharded runs keep the original names.
    shard_idx = int(getattr(config, "shard_idx", 0))
    num_shards = int(getattr(config, "num_shards", 1))
    validate_shard(shard_idx, num_shards)
    is_sharded = num_shards > 1
    tag = shard_tag(shard_idx, num_shards) if is_sharded else None
    file_prefix = f"{tag}_" if is_sharded else ""

    t_start = datetime.datetime.now()
    logger = get_paralogger()
    logger.handlers.clear()
    add_default_paralog_handlers(
        logger, save_path=os.path.join(config.output_dir, f"{file_prefix}pipeline.log")
    )

    if config.channels is None:
        config.channels = ["DAPI", "Cyan", "Cy3", "Cy5", "FITC"]
    channels = config.channels

    # Save a copy of the config.
    save_config(config, os.path.join(config.output_dir, f"{file_prefix}config.yaml"))

    image_path = run_illumcor(
        config.illumination_correction_config,
        config.image_dir,
        config.output_dir,
        channels,
        config.n_workers,
    )

    plate = create_plate(
        config.plate_name,
        image_path,
        config.output_dir,
        config.plate_type,
        channels,
        config.save_analysis_mode == "overwrite",
    )

    logger.info(
        "Plate name %s, number of wells: %d, number of FOVs: %d",
        plate.name,
        len(plate.wells),
        sum([len(well.fovs) for well in plate.wells]),
    )

    # This is for pseudolabelling which passes in the
    # constructed analyses classes.
    analyses = config.analyses or []
    if analyses and isinstance(analyses[0], str):
        analyses = [
            feature_extractor()
            for feature_extractor in get_cell_analysis_classes(
                [vision, dfe, backbones], config.analyses
            )
        ]

    if logger.isEnabledFor(logging.INFO):
        analysis_names = [analysis.name for analysis in analyses]
        logger.info("Analyses: %s", ", ".join(analysis_names))

    embedding_mode = getattr(config, "embedding_mode", "single_cell") or "single_cell"
    fov_tile_grid = int(getattr(config, "fov_tile_grid", 2))
    fov_channel_mode = getattr(config, "fov_channel_mode", "bag_of_channels") or "bag_of_channels"
    fov_rgb_channels = getattr(config, "fov_rgb_channels", None)
    fov_include_global = bool(getattr(config, "fov_include_global", True))
    vs_cfg = getattr(config, "virtual_staining_config", None)
    vs_enabled = bool(vs_cfg is not None and getattr(vs_cfg, "enabled", False))
    fov_output_path = os.path.join(config.output_dir, f"{file_prefix}fov_embeddings.parquet")
    logger.info(
        "Embedding mode: %s (fov_tile_grid=%d, virtual_staining=%s)",
        embedding_mode,
        fov_tile_grid,
        vs_enabled,
    )

    wells = plate.wells[slice(*config.well_range)]
    gpu_prefixes = [a.prefix for a in analyses if getattr(a, "supports_fov_batch", False)]
    cpu_prefixes = [a.prefix for a in analyses if not getattr(a, "supports_fov_batch", False)]
    req_all_prefixes = sorted(set(cpu_prefixes) | set(gpu_prefixes))

    # Build shard FOV list without mutating parent pointers so resume pre-scan is O(N) metadata-only.
    flat_fov_wells = [(w, f) for w in wells for f in w.fovs]
    if is_sharded:
        shard_idx_list = shard_indices(len(flat_fov_wells), shard_idx, num_shards)
        shard_fov_wells = [flat_fov_wells[i] for i in shard_idx_list]
    else:
        shard_fov_wells = flat_fov_wells
    shard_prefix_list = [f.prefix for _, f in shard_fov_wells]

    skip_prefixes: set = set()
    can_resume = (not config.seg_override) and (config.save_analysis_mode != "overwrite")
    existing_fov_prefixes = (
        _read_completed_fov_embedding_prefixes(fov_output_path)
        if (can_resume and embedding_mode in ("fov", "both"))
        else set()
    )

    fov_ext_kwargs = {
        "tile_grid": fov_tile_grid,
        "include_global": fov_include_global,
    }
    if fov_channel_mode != "bag_of_channels":
        fov_ext_kwargs["channel_mode"] = fov_channel_mode
    if fov_rgb_channels is not None:
        fov_ext_kwargs["rgb_channels"] = fov_rgb_channels

    if embedding_mode == "fov":
        fov_extractors = fov_backbones.build_fov_extractors(analyses, **fov_ext_kwargs)
        if can_resume and existing_fov_prefixes:
            for w, f in shard_fov_wells:
                if f.prefix in existing_fov_prefixes:
                    w.add_fov_metadata_dict(f.get_metadata_dict())
                    skip_prefixes.add(f.prefix)
            if skip_prefixes:
                logger.info(
                    "Resume (FOV mode): skipping %d/%d already-embedded FOVs; %d remaining.",
                    len(skip_prefixes),
                    len(shard_fov_wells),
                    len(shard_fov_wells) - len(skip_prefixes),
                )

        dataset = FOVTorchDataset(
            wells,
            shard_idx=shard_idx,
            num_shards=num_shards,
            skip_prefixes=skip_prefixes or None,
        )
        if config.plate_type in ("chao_lab", "auto", "generic") and config.channels is not None:
            dataset._channels = list(config.channels)

        if len(dataset) > 0:
            dataloader = DataLoader(
                dataset,
                batch_size=config.segmentation_config.batch_size,
                num_workers=config.segmentation_config.load_workers,
                shuffle=False,
                collate_fn=collate_fovs,
            )
            vs_translator = _create_virtual_staining_translator(vs_cfg)
            try:
                run_fov_embeddings_batch(
                    fov_extractors,
                    dataloader,
                    config.output_dir,
                    output_tag=tag,
                    overwrite=(config.save_analysis_mode == "overwrite"),
                    virtual_staining_translator=vs_translator,
                    virtual_staining_config=vs_cfg if vs_enabled else None,
                )
            finally:
                if vs_translator is not None:
                    vs_translator.deallocate_model()
        else:
            logger.info(
                "All %d FOV embeddings already completed on disk; skipping extraction.",
                len(shard_fov_wells),
            )

        plate.to_json(
            os.path.join(
                config.output_dir, f"{file_prefix}plate.json" if is_sharded else "plate.json"
            )
        )
        t_end = datetime.datetime.now()
        logger.info(
            "Total time elapsed: %s. Started at %s and ended at %s.",
            t_end - t_start,
            t_start,
            t_end,
        )
        return

    fov_extractors = (
        fov_backbones.build_fov_extractors(analyses, **fov_ext_kwargs)
        if embedding_mode == "both"
        else None
    )

    if can_resume:
        fov_done_ok = (embedding_mode != "both") or set(shard_prefix_list).issubset(
            existing_fov_prefixes
        )
        if (
            config.quality_control
            and fov_done_ok
            and _is_qc_output_complete(config.output_dir, tag, req_all_prefixes, shard_prefix_list)
        ):
            logger.info(
                "Resume: shard already aggregated at %s; skipping extraction and QC.",
                os.path.join(config.output_dir, f"{file_prefix}all_cells.parquet"),
            )
            return

        for w, f in shard_fov_wells:
            if embedding_mode == "both" and f.prefix not in existing_fov_prefixes:
                continue
            imdata = _is_fov_checkpoint_complete(
                f.prefix, config.output_dir, cpu_prefixes, gpu_prefixes
            )
            if imdata is not None:
                w.add_fov_metadata_dict(imdata)
                skip_prefixes.add(f.prefix)

        if skip_prefixes:
            logger.info(
                "Resume: skipping %d/%d already-completed FOVs; %d remaining.",
                len(skip_prefixes),
                len(shard_fov_wells),
                len(shard_fov_wells) - len(skip_prefixes),
            )

    # Autoload all channels for remaining FOVs only (zero TIFF reads for resumed FOVs).
    dataset = FOVTorchDataset(
        wells,
        shard_idx=shard_idx,
        num_shards=num_shards,
        skip_prefixes=skip_prefixes or None,
    )
    if is_sharded:
        logger.info(
            "Shard %d of %d: processing %d of %d FOVs (total assigned=%d, resumed=%d)",
            shard_idx,
            num_shards,
            len(dataset),
            len(flat_fov_wells),
            len(shard_fov_wells),
            len(skip_prefixes),
        )
    # TODO: we need better FOV abstraction in the future.
    if config.plate_type in ("chao_lab", "auto", "generic") and config.channels is not None:
        dataset._channels = list(config.channels)

    if len(dataset) > 0:
        segmentor = create_segmentor(
            config.segmentation_config,
            config.output_dir,
        )
        vs_translator = _create_virtual_staining_translator(vs_cfg)
        dataloader = DataLoader(
            dataset,
            batch_size=config.segmentation_config.batch_size,
            num_workers=config.segmentation_config.load_workers,
            shuffle=False,
            collate_fn=collate_fovs,
        )

        # Segment and analyze wells (always deallocate segmentor so subprocess bridges release GPU VRAM).
        try:
            segment_and_analyze_batch(
                segmentor,
                analyses,
                dataloader,
                config.output_dir,
                config.n_workers,
                config.seg_override,
                config.save_analysis_mode == "overwrite",
                fov_extractors=fov_extractors,
                fov_output_path=fov_output_path if fov_extractors else None,
                virtual_staining_translator=vs_translator,
                virtual_staining_config=vs_cfg if vs_enabled else None,
            )
        finally:
            segmentor.deallocate()
            if vs_translator is not None:
                vs_translator.deallocate_model()
    else:
        logger.info(
            "All %d FOVs already completed on disk; skipping model load & extraction.",
            len(shard_fov_wells),
        )

    # A sharded plate only holds this shard's FOV metadata, so it must not overwrite
    # the (shared) full plate.json written at startup.
    plate.to_json(
        os.path.join(config.output_dir, f"{file_prefix}plate.json" if is_sharded else "plate.json")
    )

    t_end = datetime.datetime.now()
    logger.info(
        "Total time elapsed: %s. Started at %s and ended at %s.", t_end - t_start, t_start, t_end
    )

    if config.quality_control:
        logger.info("Quality control enabled. Aggregating cell statistics...")
        if is_sharded:
            run_quality_control(
                config.output_dir, fov_prefixes=set(dataset.shard_fov_prefixes), output_tag=tag
            )
        else:
            run_quality_control(config.output_dir)
