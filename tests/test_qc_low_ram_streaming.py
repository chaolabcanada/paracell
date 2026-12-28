"""Unit tests verifying O(1)-RAM buffered Parquet QC and direct per-FOV well aggregation parity."""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from paracell.pipeline import run_quality_control


def _make_synthetic_plate_dir(
    root: Path, n_wells: int = 3, sites_per_well: int = 3, n_eng: int = 40, n_deep: int = 64
) -> Path:
    rng = np.random.default_rng(123)
    root.mkdir(parents=True, exist_ok=True)
    wells = [f"a{i + 1:02d}" for i in range(n_wells)]
    eng_cols = [f"INTENSITY__Ch0_Feat_{j}" for j in range(n_eng)]
    deep_cols = [f"DINOV3__Feat_{j}" for j in range(n_deep)]

    for wi, w in enumerate(wells):
        for s in range(1, sites_per_well + 1):
            prefix = f"52651_{w}_s{s}"
            # Make one FOV empty (0 cells) and one FOV all-NaN in one column (0 filtered cells)
            if wi == 2 and s == 3:
                n_cells = 0
            else:
                n_cells = 12 + wi * 3 + s
            if n_cells == 0:
                df_c = pd.DataFrame(
                    {
                        "METADATA__FOV_Prefix": pd.Series([], dtype="object"),
                        "METADATA__OutlineIdx": pd.Series([], dtype="int64"),
                        **{c: pd.Series([], dtype="float64") for c in eng_cols},
                    }
                )
                df_d = pd.DataFrame(
                    {
                        "METADATA__OutlineIdx": pd.Series([], dtype="int64"),
                        **{c: pd.Series([], dtype="float32") for c in deep_cols},
                    }
                )
            else:
                eng_mat = rng.normal(loc=float(wi + 1), scale=0.5, size=(n_cells, n_eng))
                if wi == 1 and s == 2:
                    # All cells have NaN in col 0 -> tests zero-filtered-cell FOV path!
                    eng_mat[:, 0] = np.nan
                elif wi == 0 and s == 1:
                    eng_mat[0, 1] = np.nan
                df_c = pd.concat(
                    [
                        pd.DataFrame(
                            {
                                "METADATA__FOV_Prefix": [prefix] * n_cells,
                                "METADATA__OutlineIdx": np.arange(1, n_cells + 1, dtype=np.int64),
                            }
                        ),
                        pd.DataFrame(eng_mat, columns=eng_cols),
                    ],
                    axis=1,
                )
                deep_mat = rng.normal(loc=-float(wi), scale=0.25, size=(n_cells, n_deep)).astype(
                    np.float32
                )
                df_d = pd.concat(
                    [
                        pd.DataFrame(
                            {"METADATA__OutlineIdx": np.arange(1, n_cells + 1, dtype=np.int64)}
                        ),
                        pd.DataFrame(deep_mat, columns=deep_cols),
                    ],
                    axis=1,
                )
            df_c.to_parquet(root / f"{prefix}_cells.parquet", index=False)
            df_d.to_parquet(root / f"{prefix}_deep.parquet", index=False)
    return root


def test_buffered_qc_row_groups_and_backend_parity(tmp_path: Path):
    dir_pd = _make_synthetic_plate_dir(tmp_path / "plate_pandas", n_wells=3, sites_per_well=3)
    dir_pl = tmp_path / "plate_polars"
    shutil.copytree(dir_pd, dir_pl)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", pd.errors.PerformanceWarning)
        run_quality_control(str(dir_pd), backend="pandas", row_group_fovs=4)
        run_quality_control(str(dir_pl), backend="polars", row_group_fovs=4)

    perf_warns = [w for w in caught if issubclass(w.category, pd.errors.PerformanceWarning)]
    assert len(perf_warns) == 0, f"Unexpected PerformanceWarning: {perf_warns}"

    # 8 non-empty FOVs buffered at 4/RowGroup -> exactly 2 RowGroups (not 8!)
    pf_pl = pq.ParquetFile(dir_pl / "all_cells.parquet")
    pf_pd = pq.ParquetFile(dir_pd / "all_cells.parquet")
    assert pf_pl.num_row_groups == 2
    assert pf_pd.num_row_groups == 2

    plate_pl = pd.read_parquet(dir_pl / "plate_cells.parquet")
    plate_pd = pd.read_parquet(dir_pd / "plate_cells.parquet")
    assert list(plate_pl.columns) == list(plate_pd.columns)
    assert list(plate_pl["METADATA__FOV_Prefix"]) == list(plate_pd["METADATA__FOV_Prefix"])
    for col in plate_pl.columns:
        if col == "METADATA__FOV_Prefix":
            continue
        np.testing.assert_allclose(
            plate_pl[col].to_numpy(dtype=np.float64),
            plate_pd[col].to_numpy(dtype=np.float64),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=True,
        )
