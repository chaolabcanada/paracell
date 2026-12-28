"""Lightweight (numpy/pandas only) helpers for multi-process / multi-GPU sharding.

Kept free of torch / cellpose imports so Slurm merge scripts and unit tests can use
them on login nodes and CI machines.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd


def validate_shard(shard_idx: int, num_shards: int) -> None:
    """Raises ValueError unless 0 <= shard_idx < num_shards and num_shards >= 1."""
    if not isinstance(num_shards, int) or isinstance(num_shards, bool) or num_shards < 1:
        raise ValueError(f"num_shards must be an integer >= 1, got {num_shards!r}")
    if (
        not isinstance(shard_idx, int)
        or isinstance(shard_idx, bool)
        or not (0 <= shard_idx < num_shards)
    ):
        raise ValueError(f"shard_idx must be an integer in [0, {num_shards}), got {shard_idx!r}")


def shard_indices(n_items: int, shard_idx: int = 0, num_shards: int = 1) -> List[int]:
    """Deterministic modulo sharding: item ``i`` belongs to shard ``i % num_shards``.

    Shards are disjoint and their union is exhaustive. With ``num_shards == 1`` every
    index is returned (the unsharded behaviour).
    """
    validate_shard(shard_idx, num_shards)
    return list(range(shard_idx, int(n_items), num_shards))


def shard_items(items: Sequence, shard_idx: int = 0, num_shards: int = 1) -> list:
    """Modulo-shards an ordered sequence (see :func:`shard_indices`)."""
    return [items[i] for i in shard_indices(len(items), shard_idx, num_shards)]


def shard_tag(shard_idx: int, num_shards: int) -> str:
    """File-name tag for a shard, e.g. ``shard_2_of_4``."""
    validate_shard(shard_idx, num_shards)
    return f"shard_{shard_idx}_of_{num_shards}"


def aggregate_fov_cells(all_cells_df, backend: str = "auto") -> pd.DataFrame:
    """Per-FOV mean of numeric cell features plus cell counts (the ``plate_cells`` table).

    Identical to the aggregation historically done inside ``run_quality_control``.
    Accepts a ``pandas.DataFrame``, ``pyarrow.Table``, or ``polars.DataFrame``; when
    ``polars`` is installed and ``backend="auto"`` (or ``"polars"``), runs multi-threaded
    in Rust with zero-copy Arrow handoff.
    """
    from paracell.utils.tabular import aggregate_fov_cells_polars, resolve_table_backend

    resolved = resolve_table_backend(backend)
    if resolved == "polars":
        return aggregate_fov_cells_polars(all_cells_df)

    if not isinstance(all_cells_df, pd.DataFrame):
        if hasattr(all_cells_df, "to_pandas"):
            all_cells_df = all_cells_df.to_pandas()
        else:
            raise TypeError(
                f"Expected pandas.DataFrame or Arrow/Polars table, got {type(all_cells_df)!r}"
            )

    num_df = all_cells_df.select_dtypes(include=[np.number]).copy()
    obj_cols = [
        c
        for c in all_cells_df.columns
        if c not in num_df.columns and not c.startswith("METADATA__")
    ]
    for col in obj_cols:
        converted = pd.to_numeric(all_cells_df[col], errors="coerce")
        if converted.notna().any():
            num_df[col] = converted

    num_df["METADATA__FOV_Prefix"] = all_cells_df["METADATA__FOV_Prefix"].values
    numeric_only = num_df.dropna()

    fov_cells = numeric_only.groupby("METADATA__FOV_Prefix").mean(numeric_only=True)
    column_ordering = [
        "METADATA__FOV_Prefix",
        "METADATA__Cell_Count",
        "METADATA__Cell_Count_Filtered",
        *fov_cells.columns,
    ]
    fov_cells["METADATA__Cell_Count"] = all_cells_df.groupby("METADATA__FOV_Prefix").size()
    fov_cells["METADATA__Cell_Count_Filtered"] = numeric_only.groupby("METADATA__FOV_Prefix").size()
    fov_cells = fov_cells.reset_index()
    return fov_cells[column_ordering]
