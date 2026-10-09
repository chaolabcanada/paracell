"""Unit tests for atomic Parquet/JSON/segmentation I/O and typed YAML config export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paracell.config import (
    AnalysisPipelineConfig,
    IlluminationCorrectionConfig,
    SegmentationConfig,
    clean_dataclass_export,
    load_analysis_config,
)
from paracell.utils.io import (
    atomic_save_seg,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_parquet,
    load_seg,
    read_json_safe,
    read_parquet_meta_safe,
)


def test_atomic_json_parquet_csv_and_seg_roundtrip(tmp_path: Path):
    # JSON roundtrip + corrupt-file fallback
    jpath = tmp_path / "meta.json"
    atomic_write_json(str(jpath), {"plate": "demo", "n_fovs": 4})
    assert read_json_safe(str(jpath)) == {"plate": "demo", "n_fovs": 4}
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{corrupt")
    assert read_json_safe(str(bad_json)) is None
    assert read_json_safe(str(tmp_path / "missing.json")) is None

    # Parquet roundtrip + metadata reader + corrupt-file fallback
    df = pd.DataFrame({"METADATA__OutlineIdx": [1, 2], "FEAT__A": [0.5, 1.5]})
    ppath = tmp_path / "cells.parquet"
    atomic_write_parquet(df, str(ppath))
    meta = read_parquet_meta_safe(str(ppath))
    assert meta is not None and meta[0] == 2 and "FEAT__A" in meta[1]
    bad_pq = tmp_path / "bad.parquet"
    bad_pq.write_bytes(b"not-a-parquet")
    assert read_parquet_meta_safe(str(bad_pq)) is None

    # CSV roundtrip
    cpath = tmp_path / "cells.csv"
    atomic_write_csv(df, str(cpath))
    pd.testing.assert_frame_equal(pd.read_csv(cpath), df)

    # Compressed (.npz) and uncompressed (.npy) seg roundtrip
    seg_dat = {
        "masks": np.array([[0, 1], [1, 2]], dtype=np.int32),
        "outlines": np.array([[0, 1], [1, 0]], dtype=np.int32),
        "flows": np.zeros((2, 2), dtype=np.float32),
    }
    npz_path = tmp_path / "fov_seg.npz"
    atomic_save_seg(str(npz_path), seg_dat, compressed=True)
    loaded_npz = load_seg(str(npz_path))
    np.testing.assert_array_equal(loaded_npz["masks"], seg_dat["masks"])

    npy_path = tmp_path / "fov_seg.npy"
    atomic_save_seg(str(npy_path), seg_dat, compressed=False)
    loaded_npy = load_seg(str(npy_path))
    np.testing.assert_array_equal(loaded_npy["masks"], seg_dat["masks"])


def test_clean_dataclass_export_and_load_analysis_config(tmp_path: Path):
    cfg = AnalysisPipelineConfig(
        plate_name="demo",
        plate_type="cell_painting",
        image_dir="/tmp/in",
        output_dir="/tmp/out",
        channels=["DNA", "ER"],
        save_analysis_mode="resume",
        seg_override=False,
        quality_control=True,
        well_range=(0, None),
        n_workers=4,
        analyses=["Intensity Analysis"],
        illumination_correction_config=IlluminationCorrectionConfig(False, None, "default"),
        segmentation_config=SegmentationConfig(["ER", "DNA"], None, True, 4, 2, 100),
    )
    exported = clean_dataclass_export(cfg)
    assert exported["plate_name"] == "demo"
    assert exported["embedding_mode"] == "single_cell"
    assert exported["segmentation_config"]["seg_backend"] == "cellpose3"

    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text(
        "plate_name: demo\n"
        "plate_type: cell_painting\n"
        "image_dir: /tmp/in\n"
        "output_dir: /tmp/out\n"
        "channels: [DNA, ER]\n"
        "save_analysis_mode: resume\n"
        "seg_override: false\n"
        "quality_control: true\n"
        "well_range: [0, null]\n"
        "n_workers: 4\n"
        "analyses: [Intensity Analysis]\n"
        "illumination_correction_config:\n"
        "  use_illumcor: false\n"
        "  illumcor_model_path: default\n"
        "  illumcor_path: default\n"
        "segmentation_config:\n"
        "  channels: [ER, DNA]\n"
        "  seg_model_path: null\n"
        "  save_compressed: true\n"
        "  batch_size: 4\n"
        "  load_workers: 2\n"
        "  image_cell_diam: 100\n"
    )
    loaded = load_analysis_config(str(yaml_path))
    assert loaded.plate_name == "demo" and loaded.save_analysis_mode == "resume"
