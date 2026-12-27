"""Optional Polars acceleration backend for Paracell QC, shard merging, and profiling.

Automatically uses ``polars`` (multi-threaded Rust + zero-copy Arrow handoff) when
installed and ``backend="auto"`` (or ``PARACELL_TABLE_BACKEND=polars``), while
falling back transparently to ``pandas`` + ``pyarrow`` when Polars is absent or
``PARACELL_TABLE_BACKEND=pandas`` is requested.

Both backends enforce identical NaN/null semantics (Polars float NaNs are normalized
to null via ``fill_nan(None)`` before row filtering and reductions) so ``plate_cells``
and well-level aggregations match pandas to numerical precision.
"""

from __future__ import annotations

import os
from typing import Any, List, Literal, Optional

import numpy as np
import pandas as pd
import pyarrow as pa

TableBackend = Literal["polars", "pandas"]


def polars_available() -> bool:
    """Return True if the optional ``polars`` package can be imported."""
    try:
        import polars  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_table_backend(backend: str = "auto") -> TableBackend:
    """Resolve the active tabular backend (``"polars"`` or ``"pandas"``).

    Args:
        backend: ``"auto"`` (honors ``PARACELL_TABLE_BACKEND``, preferring Polars if
            installed), ``"polars"`` (requires Polars), or ``"pandas"``.
    """
    choice = (backend or "auto").strip().lower()
    if choice == "auto":
        env_choice = os.environ.get("PARACELL_TABLE_BACKEND", "auto").strip().lower()
        if env_choice in ("polars", "pandas"):
            choice = env_choice

    if choice == "pandas":
        return "pandas"
    if choice == "polars":
        if not polars_available():
            raise ImportError(
                "Table backend 'polars' was requested, but 'polars' is not installed "
                "(install with `pip install polars` or use backend='pandas')."
            )
        return "polars"
    if choice == "auto":
        return "polars" if polars_available() else "pandas"
    raise ValueError(f"Unknown table backend {backend!r}; expected 'auto', 'polars', or 'pandas'.")


def _arrow_type_to_polars(dtype: pa.DataType):
    import polars as pl

    if pa.types.is_float32(dtype):
        return pl.Float32
    if pa.types.is_float64(dtype) or pa.types.is_floating(dtype):
        return pl.Float64
    if pa.types.is_int64(dtype):
        return pl.Int64
    if pa.types.is_int32(dtype):
        return pl.Int32
    if pa.types.is_integer(dtype):
        return pl.Int64
    if pa.types.is_boolean(dtype):
        return pl.Boolean
    return pl.String


def aggregate_fov_cells_polars(data: Any) -> pd.DataFrame:
    """Compute per-FOV cell counts and numeric feature means using Polars.

    Accepts a ``polars.DataFrame``, ``pyarrow.Table``, or ``pandas.DataFrame`` and
    returns a ``pandas.DataFrame`` matching ``paracell.utils.sharding.aggregate_fov_cells``
    in column order, row filtering (dropping any cell with NaN/null in any numeric column),
    and values. Uses O(1) bulk Polars selectors so wide tables (6,400+ columns) incur
    zero per-column query-planner overhead.
    """
    import polars as pl
    import polars.selectors as cs

    if isinstance(data, pl.DataFrame):
        df = data
    elif isinstance(data, pa.Table):
        df = pl.from_arrow(data)
    elif isinstance(data, pd.DataFrame):
        df = pl.from_pandas(data)
    else:
        raise TypeError(f"Unsupported input type for aggregate_fov_cells_polars: {type(data)!r}")

    fov_col = "METADATA__FOV_Prefix"
    if df.height == 0 or fov_col not in df.columns:
        return pd.DataFrame(
            columns=[fov_col, "METADATA__Cell_Count", "METADATA__Cell_Count_Filtered"]
        )

    num_cols: List[str] = []
    str_num_cols: List[str] = []
    bool_cols: List[str] = []
    for name, dtype in zip(df.columns, df.dtypes):
        if dtype.is_numeric():
            num_cols.append(name)
        elif not name.startswith("METADATA__") and dtype == pl.Boolean:
            num_cols.append(name)
            bool_cols.append(name)
        elif not name.startswith("METADATA__") and (dtype == pl.String or dtype == pl.Utf8):
            converted = df.select(
                pl.col(name).cast(pl.Float64, strict=False).fill_nan(None)
            ).to_series()
            if converted.null_count() < df.height:
                num_cols.append(name)
                str_num_cols.append(name)

    total_counts = df.group_by(fov_col).agg(pl.len().cast(pl.Int64).alias("METADATA__Cell_Count"))

    # Select only needed columns and normalize with O(1) bulk expressions (not O(D) per-col exprs).
    work = df.select([fov_col, *num_cols])
    norm_exprs = [cs.float().fill_nan(None)]
    if bool_cols:
        norm_exprs.append(pl.col(bool_cols).cast(pl.Float64))
    if str_num_cols:
        norm_exprs.append(pl.col(str_num_cols).cast(pl.Float64, strict=False).fill_nan(None))
    work = work.with_columns(norm_exprs)

    filtered = work.drop_nulls()

    if filtered.height == 0:
        base = total_counts.sort(fov_col).to_pandas().reset_index(drop=True)
        # Single contiguous NumPy allocation (avoids O(D^2) pandas BlockManager fragmentation
        # across 6,400+ columns that previously caused PerformanceWarning spam & host OOM!).
        nan_block = pd.DataFrame(
            np.full((len(base), 1 + len(num_cols)), np.nan, dtype=np.float64),
            columns=["METADATA__Cell_Count_Filtered", *num_cols],
        )
        return pd.concat([base, nan_block], axis=1)

    # Fast path for the common 1-FOV-per-call case in run_quality_control: avoid group_by overhead.
    if total_counts.height == 1:
        fov_name = total_counts.item(0, 0)
        n_total = int(total_counts.item(0, 1))
        means_df = filtered.select(pl.exclude(fov_col).cast(pl.Float64).mean())
        meta_df = pd.DataFrame(
            {
                fov_col: [fov_name],
                "METADATA__Cell_Count": [np.int64(n_total)],
                "METADATA__Cell_Count_Filtered": [np.int64(filtered.height)],
            }
        )
        return pd.concat([meta_df, means_df.to_pandas().reset_index(drop=True)], axis=1)[
            [fov_col, "METADATA__Cell_Count", "METADATA__Cell_Count_Filtered", *num_cols]
        ]

    grouped = (
        filtered.group_by(fov_col)
        .agg(
            pl.len().cast(pl.Int64).alias("METADATA__Cell_Count_Filtered"),
            pl.exclude(fov_col).cast(pl.Float64).mean(),
        )
        .join(total_counts, on=fov_col, how="left")
        .sort(fov_col)
        .select([fov_col, "METADATA__Cell_Count", "METADATA__Cell_Count_Filtered", *num_cols])
    )
    return grouped.to_pandas()


def read_and_align_fov_polars(
    cell_path: str,
    kind: str,
    deep_path: str,
    unified_schema: pa.Schema,
) -> Optional[pa.Table]:
    """Read one per-FOV cell table (+ optional `_deep.parquet`), left-join in Rust,
    align columns/types to `unified_schema`, and return a zero-copy ``pyarrow.Table``.

    Avoids O(D) per-column expression compilation on wide morphological tables.
    Returns ``None`` when the FOV has 0 cell rows.
    """
    import polars as pl

    if kind == "parquet":
        df = pl.read_parquet(cell_path)
    else:
        try:
            if os.path.getsize(cell_path) == 0:
                return None
            df = pl.read_csv(cell_path, infer_schema_length=10000)
        except Exception:
            return None

    if df.height == 0:
        return None

    if os.path.exists(deep_path):
        deep_df = pl.read_parquet(deep_path)
        if deep_df.height > 0 and deep_df.width > 1 and "METADATA__OutlineIdx" in df.columns:
            existing = set(df.columns)
            new_cols = [
                c for c in deep_df.columns if c == "METADATA__OutlineIdx" or c not in existing
            ]
            if len(new_cols) > 1:
                key_dtype = df.schema["METADATA__OutlineIdx"]
                deep_sel = deep_df.select(new_cols)
                if deep_sel.schema["METADATA__OutlineIdx"] != key_dtype:
                    deep_sel = deep_sel.with_columns(pl.col("METADATA__OutlineIdx").cast(key_dtype))
                df = df.join(deep_sel, on="METADATA__OutlineIdx", how="left", validate="1:1")

    # Add only genuinely missing columns (usually 0) and group casts by target dtype (<= 4 exprs total).
    schema_names = list(unified_schema.names)
    cur_schema = df.schema
    missing_exprs = []
    cast_by_dtype: dict = {}
    for field in unified_schema:
        pl_type = _arrow_type_to_polars(field.type)
        cur_type = cur_schema.get(field.name)
        if cur_type is None:
            missing_exprs.append(pl.lit(None, dtype=pl_type).alias(field.name))
        elif cur_type != pl_type:
            cast_by_dtype.setdefault(pl_type, []).append(field.name)

    if missing_exprs or cast_by_dtype:
        ops = list(missing_exprs)
        for pl_type, cols in cast_by_dtype.items():
            ops.append(pl.col(cols).cast(pl_type, strict=False))
        df = df.with_columns(ops)

    if df.columns != schema_names:
        df = df.select(schema_names)

    tbl = df.to_arrow()
    return tbl if tbl.schema == unified_schema else tbl.cast(unified_schema, safe=False)
