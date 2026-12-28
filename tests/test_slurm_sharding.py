"""Tests for deterministic FOV sharding, shard merging, and sharded QC.

Needs only numpy / pandas / pyarrow / scikit-learn / pyyaml (+ pytest); torch-dependent
checks are skipped when torch is unavailable.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd
import pytest

from paracell.utils.sharding import (
    aggregate_fov_cells,
    shard_indices,
    shard_items,
    shard_tag,
    validate_shard,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, relpath))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


merge_mod = _load("merge_shards", "slurm/merge_shards.py")


# ---------------------------------------------------------------------------
# 1. Sharding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_shards", [1, 3, 4, 8])
@pytest.mark.parametrize("n_items", [0, 1, 7, 100, 101])
def test_shards_are_disjoint_and_exhaustive(num_shards, n_items):
    shards = [shard_indices(n_items, i, num_shards) for i in range(num_shards)]
    flat = [x for s in shards for x in s]
    assert sorted(flat) == list(range(n_items))  # exhaustive
    assert len(flat) == len(set(flat))  # disjoint
    for i, s in enumerate(shards):
        assert all(x % num_shards == i for x in s)  # modulo rule
        assert s == shard_indices(n_items, i, num_shards)  # deterministic
    sizes = [len(s) for s in shards]
    assert max(sizes) - min(sizes) <= 1  # balanced


def test_unsharded_is_identity_and_items_follow_order():
    assert shard_indices(10) == list(range(10))
    items = [f"fov{i}" for i in range(9)]
    assert shard_items(items, 1, 3) == ["fov1", "fov4", "fov7"]


def test_shard_validation_and_tag():
    for bad in [(0, 0), (-1, 4), (4, 4), (0, -2)]:
        with pytest.raises(ValueError):
            validate_shard(*bad)
    with pytest.raises(ValueError):
        validate_shard(True, 4)
    assert shard_tag(2, 8) == "shard_2_of_8"


def _import_pipeline_or_skip():
    """paracell.pipeline needs the full GPU stack (torch, cellpose, ...); skip where absent."""
    try:
        import paracell.pipeline as pipeline
    except ImportError as e:  # pragma: no cover - depends on the environment
        pytest.skip(f"full paracell stack not installed: {e}")
    return pipeline


def test_dataset_sharding_and_config_defaults_if_torch_available():
    _import_pipeline_or_skip()
    from paracell.config import (
        AnalysisPipelineConfig,
        IlluminationCorrectionConfig,
        SegmentationConfig,
    )
    from paracell.paradata import FOV, Well
    from paracell.pipeline import FOVTorchDataset

    well = Well(name="A01", loc=0, parent_plate=None)
    for i in range(10):
        fov = FOV(f"p_A01_s{i}")
        fov.set_parent(well)
        well.add_fov(fov)
    full = FOVTorchDataset([well])
    assert len(full) == 10 and full.shard_fov_prefixes == [f"p_A01_s{i}" for i in range(10)]

    seen = []
    for k in range(3):
        ds = FOVTorchDataset([well], shard_idx=k, num_shards=3)
        seen += ds.shard_fov_prefixes
        assert len(ds) == len(ds.shard_fov_prefixes)
    assert sorted(seen) == sorted(f"p_A01_s{i}" for i in range(10))

    cfg = AnalysisPipelineConfig(
        plate_name="p",
        plate_type="cell_painting",
        image_dir="i",
        output_dir="o",
        channels=None,
        save_analysis_mode="overwrite",
        seg_override=False,
        quality_control=False,
        well_range=(0, None),
        n_workers=1,
        analyses=None,
        illumination_correction_config=IlluminationCorrectionConfig(False, None, "x"),
        segmentation_config=SegmentationConfig(["a", "b"], None, True, 1, 1, 100),
    )
    assert (cfg.shard_idx, cfg.num_shards) == (0, 1)
    with pytest.raises(ValueError):
        AnalysisPipelineConfig(**{**cfg.__dict__, "shard_idx": 3, "num_shards": 3})


# ---------------------------------------------------------------------------
# 2. merge_shards round trip
# ---------------------------------------------------------------------------


def _fake_cells(n_fovs=11, cells_per_fov=(3, 6), seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    uid = 0
    for f in range(n_fovs):
        prefix = f"plate_A{f // 4 + 1:02d}_s{f % 4 + 1}"
        for c in range(int(rng.integers(*cells_per_fov))):
            rows.append(
                {
                    "METADATA__UUID": f"u{uid}",
                    "METADATA__FOV_Prefix": prefix,
                    "METADATA__OutlineIdx": c + 1,
                    "INTENSITY__mean": rng.normal(),
                    "TEXTURE__x": rng.normal(),
                    "DINO__0": rng.normal(),
                }
            )
            uid += 1
    return pd.DataFrame(rows)


def _write_shards(df: pd.DataFrame, root, num_shards: int, per_dir: bool = True):
    prefixes = sorted(df["METADATA__FOV_Prefix"].unique())
    for k in range(num_shards):
        mine = set(shard_items(prefixes, k, num_shards))
        sub = df[df["METADATA__FOV_Prefix"].isin(mine)].reset_index(drop=True)
        d = root / (f"shard_{k}" if per_dir else ".")
        d.mkdir(parents=True, exist_ok=True)
        sub.to_parquet(d / f"shard_{k}_of_{num_shards}_all_cells.parquet", index=False)
        # shards also write their own plate_cells; merge must not depend on it
        aggregate_fov_cells(sub).to_parquet(
            d / f"shard_{k}_of_{num_shards}_plate_cells.parquet", index=False
        )


@pytest.mark.parametrize("num_shards", [1, 3, 4])
def test_merge_round_trip(tmp_path, num_shards):
    df = _fake_cells()
    _write_shards(df, tmp_path / "shards", num_shards)
    manifest = merge_mod.merge_shards(
        [str(tmp_path / "shards")], str(tmp_path / "merged"), num_shards
    )

    all_cells = pd.read_parquet(tmp_path / "merged" / "all_cells.parquet")
    plate_cells = pd.read_parquet(tmp_path / "merged" / "plate_cells.parquet")
    assert manifest["total_cells"] == len(df) == len(all_cells)
    assert manifest["total_fovs"] == df["METADATA__FOV_Prefix"].nunique()
    key = ["METADATA__FOV_Prefix", "METADATA__OutlineIdx"]
    pd.testing.assert_frame_equal(
        all_cells.sort_values(key).reset_index(drop=True),
        df.sort_values(key).reset_index(drop=True),
    )

    expected = aggregate_fov_cells(df).sort_values("METADATA__FOV_Prefix").reset_index(drop=True)
    pd.testing.assert_frame_equal(plate_cells, expected)
    assert (plate_cells["METADATA__Cell_Count"] > 0).all()
    assert (tmp_path / "merged" / "merge_manifest.json").exists()


def test_merge_cli_main_and_flat_directory(tmp_path):
    df = _fake_cells()
    _write_shards(df, tmp_path / "flat", 3, per_dir=False)
    rc = merge_mod.main(
        [
            "--shard-dir",
            str(tmp_path / "flat"),
            "--out-dir",
            str(tmp_path / "o"),
            "--num-shards",
            "3",
        ]
    )
    assert rc == 0 and len(pd.read_parquet(tmp_path / "o" / "all_cells.parquet")) == len(df)


def test_merge_detects_missing_shard(tmp_path):
    _write_shards(_fake_cells(), tmp_path / "s", 4)
    os.remove(tmp_path / "s" / "shard_2" / "shard_2_of_4_all_cells.parquet")
    with pytest.raises(merge_mod.ShardMergeError, match="missing=\\[2\\]"):
        merge_mod.merge_shards([str(tmp_path / "s")], str(tmp_path / "o"))
    assert (
        merge_mod.main(["--shard-dir", str(tmp_path / "s"), "--out-dir", str(tmp_path / "o")]) == 1
    )


def test_merge_detects_overlapping_fovs_and_duplicate_uuids(tmp_path):
    df = _fake_cells()
    d = tmp_path / "s"
    for k in range(2):  # both shards contain every FOV
        (d / f"shard_{k}").mkdir(parents=True)
        df.to_parquet(d / f"shard_{k}" / f"shard_{k}_of_2_all_cells.parquet", index=False)
    with pytest.raises(merge_mod.ShardMergeError, match="appears in shards"):
        merge_mod.merge_shards([str(d)], str(tmp_path / "o"))
    assert not (
        tmp_path / "o" / "all_cells.parquet"
    ).exists()  # nothing half-written is left as final

    d2 = tmp_path / "t"
    prefixes = sorted(df.METADATA__FOV_Prefix.unique())
    for k in range(2):
        sub = df[df.METADATA__FOV_Prefix.isin(shard_items(prefixes, k, 2))].copy()
        sub["METADATA__UUID"] = "same"
        (d2 / f"shard_{k}").mkdir(parents=True)
        sub.to_parquet(d2 / f"shard_{k}" / f"shard_{k}_of_2_all_cells.parquet", index=False)
    with pytest.raises(merge_mod.ShardMergeError, match="duplicated"):
        merge_mod.merge_shards([str(d2)], str(tmp_path / "o2"))


def test_merge_detects_schema_and_count_mismatch(tmp_path):
    df = _fake_cells()
    _write_shards(df, tmp_path / "s", 2)
    p = tmp_path / "s" / "shard_1" / "shard_1_of_2_all_cells.parquet"
    pd.read_parquet(p).drop(columns=["DINO__0"]).to_parquet(p, index=False)
    with pytest.raises(merge_mod.ShardMergeError, match="column set differs"):
        merge_mod.merge_shards([str(tmp_path / "s")], str(tmp_path / "o"))
    with pytest.raises(merge_mod.ShardMergeError, match="--num-shards=5"):
        merge_mod.merge_shards([str(tmp_path / "s")], str(tmp_path / "o"), num_shards=5)


def test_run_quality_control_tagged_output_if_torch_available(tmp_path):
    """Sharded QC only aggregates its own FOVs and writes shard-tagged names."""
    run_quality_control = _import_pipeline_or_skip().run_quality_control

    df = _fake_cells(n_fovs=6)
    for prefix, g in df.groupby("METADATA__FOV_Prefix"):
        g.to_parquet(tmp_path / f"{prefix}_cells.parquet", index=False)
    mine = set(shard_items(sorted(df.METADATA__FOV_Prefix.unique()), 1, 3))
    run_quality_control(str(tmp_path), fov_prefixes=mine, output_tag="shard_1_of_3")
    out = pd.read_parquet(tmp_path / "shard_1_of_3_all_cells.parquet")
    assert set(out.METADATA__FOV_Prefix) == mine
    assert not (tmp_path / "all_cells.parquet").exists()
    # other shards' per-FOV files are untouched
    assert len(list(tmp_path.glob("plate_A*_cells.parquet"))) == 6 - len(mine)
    run_quality_control(str(tmp_path))  # unsharded behaviour unchanged
    assert (tmp_path / "all_cells.parquet").exists() and (tmp_path / "plate_cells.parquet").exists()
