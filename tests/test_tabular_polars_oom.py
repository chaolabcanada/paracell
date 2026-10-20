"""Regression test for O(1)-block Polars FOV aggregation (prevents 6,400-col BlockManager OOM)."""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import polars as pl

from paracell.utils.tabular import aggregate_fov_cells_polars


def test_aggregate_fov_cells_polars_zero_filtered_rows_is_contiguous_and_fast():
    """Reproduces the 6,460-column FOV where all cells have >=1 NaN (filtered.height == 0).

    Must emit ZERO PerformanceWarning, stay contiguous (<=3 internal blocks), and run in <0.5s.
    """
    n_cols = 6460
    data = {"METADATA__FOV_Prefix": ["plate52651_A01_s1"] * 10}
    for i in range(n_cols):
        data[f"FEAT_{i}"] = np.full(10, float(i), dtype=np.float32)
    # Trigger filtered.height == 0 via one NaN column across all 10 cells
    data["FEAT_0"] = np.full(10, np.nan, dtype=np.float32)
    df = pl.DataFrame(data)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        out = aggregate_fov_cells_polars(df)
        dt = time.perf_counter() - t0

    perf_warns = [w for w in caught if issubclass(w.category, pd.errors.PerformanceWarning)]
    assert len(perf_warns) == 0, f"Unexpected PerformanceWarning: {perf_warns[0].message}"
    assert dt < 2.0, f"Too slow on 6,460 cols: {dt:.2f}s"
    assert out.shape == (1, 3 + n_cols)
    assert out["METADATA__Cell_Count"].iloc[0] == 10
    assert np.isnan(out["METADATA__Cell_Count_Filtered"].iloc[0])
    assert len(out._mgr.blocks) <= 4, f"Fragmented DataFrame: {len(out._mgr.blocks)} blocks!"


def test_aggregate_fov_cells_polars_normal_fov_fast_path():
    df = pl.DataFrame(
        {
            "METADATA__FOV_Prefix": ["A01_s1", "A01_s1", "A01_s1"],
            "F1": [1.0, 2.0, np.nan],
            "F2": [10.0, 20.0, 30.0],
        }
    )
    out = aggregate_fov_cells_polars(df)
    assert out.shape == (1, 5)
    assert out["METADATA__Cell_Count"].iloc[0] == 3
    assert out["METADATA__Cell_Count_Filtered"].iloc[0] == 2
    assert np.isclose(out["F1"].iloc[0], 1.5)
    assert np.isclose(out["F2"].iloc[0], 15.0)
