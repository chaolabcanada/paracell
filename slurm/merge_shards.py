#!/usr/bin/env python3
"""Merge per-shard Paracell outputs into unified ``all_cells.parquet`` + ``plate_cells.parquet``.

Sharded runs (``paracell analyze --shard-idx I --num-shards N``) write
``shard_{I}_of_{N}_all_cells.parquet`` (and ``..._plate_cells.parquet``). This script
collects them (recursively, so it works on a directory of per-shard sub-directories or on
one shared directory) and writes the same two tables an unsharded run produces.

Integrity checks (hard errors unless noted):
  * every shard 0..N-1 is present exactly once and all files agree on N
  * all shards have the same columns (names; dtypes are cast to the first shard's schema)
  * FOV prefixes are disjoint across shards (a FOV must be processed by exactly one shard)
  * no duplicated cell ``METADATA__UUID`` (when present)
  * merged row count == sum of shard row counts

Only numpy/pandas/pyarrow are needed (no torch), so it can run on a login node.

Usage:
    python slurm/merge_shards.py --shard-dir $SCRATCH/run/shards --out-dir $SCRATCH/run/merged
    python slurm/merge_shards.py --shard-dir d0 --shard-dir d1 --out-dir out --num-shards 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from paracell.utils.sharding import aggregate_fov_cells  # noqa: E402
from paracell.utils.tabular import resolve_table_backend  # noqa: E402

SHARD_RE = re.compile(r"^shard_(\d+)_of_(\d+)_all_cells\.parquet$")
FOV_COL = "METADATA__FOV_Prefix"
UUID_COL = "METADATA__UUID"


class ShardMergeError(RuntimeError):
    """Raised when shard outputs fail an integrity check."""


def discover_shards(shard_dirs: Sequence[str]) -> Dict[int, dict]:
    """Returns ``{shard_idx: {"path": ..., "num_shards": N}}`` for every shard file found."""
    found: Dict[int, dict] = {}
    for root in shard_dirs:
        for dirpath, _, files in os.walk(root):
            for name in sorted(files):
                m = SHARD_RE.match(name)
                if not m:
                    continue
                idx, n = int(m.group(1)), int(m.group(2))
                path = os.path.join(dirpath, name)
                if idx in found:
                    raise ShardMergeError(
                        f"shard {idx} found twice: {found[idx]['path']} and {path}"
                    )
                found[idx] = {"path": path, "num_shards": n}
    return found


def merge_shards(
    shard_dirs: Sequence[str],
    out_dir: str,
    num_shards: Optional[int] = None,
    backend: str = "auto",
) -> dict:
    """Merge shard parquets in ``shard_dirs`` into ``out_dir``; returns a manifest dict."""
    resolved_backend = resolve_table_backend(backend)
    found = discover_shards(shard_dirs)
    if not found:
        raise ShardMergeError(f"no shard_*_of_*_all_cells.parquet files under {list(shard_dirs)}")

    declared = {info["num_shards"] for info in found.values()}
    if len(declared) != 1:
        raise ShardMergeError(f"shard files disagree on num_shards: {sorted(declared)}")
    n = declared.pop()
    if num_shards is not None and num_shards != n:
        raise ShardMergeError(f"--num-shards={num_shards} but shard files declare {n}")
    missing = sorted(set(range(n)) - set(found))
    extra = sorted(set(found) - set(range(n)))
    if missing or extra:
        raise ShardMergeError(f"expected shards 0..{n - 1}; missing={missing} unexpected={extra}")

    os.makedirs(out_dir, exist_ok=True)
    all_path = os.path.join(out_dir, "all_cells.parquet")
    plate_path = os.path.join(out_dir, "plate_cells.parquet")
    tmp_all = all_path + ".tmp"

    schema: Optional[pa.Schema] = None
    writer: Optional[pq.ParquetWriter] = None
    seen_fovs: Dict[str, int] = {}
    seen_uuids: set = set()
    plate_parts: List[pd.DataFrame] = []
    per_shard: List[dict] = []
    total_rows = 0

    try:
        for idx in range(n):
            table = pq.read_table(found[idx]["path"])
            if FOV_COL not in table.column_names:
                raise ShardMergeError(f"shard {idx}: missing column {FOV_COL}")

            if schema is None:
                schema = table.schema
                writer = pq.ParquetWriter(tmp_all, schema, compression="snappy")
            elif set(table.column_names) != set(schema.names):
                diff = sorted(set(table.column_names) ^ set(schema.names))
                raise ShardMergeError(
                    f"shard {idx}: column set differs from shard 0 ({diff[:8]}...)"
                )
            else:
                try:
                    table = table.select(schema.names).cast(schema)
                except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as e:
                    raise ShardMergeError(f"shard {idx}: cannot cast to shard 0 schema: {e}") from e

            fovs = set(table.column(FOV_COL).to_pylist())
            for fov in fovs:
                if fov in seen_fovs:
                    raise ShardMergeError(
                        f"FOV {fov!r} appears in shards {seen_fovs[fov]} and {idx}"
                    )
                seen_fovs[fov] = idx

            if UUID_COL in table.column_names:
                uuids = table.column(UUID_COL).to_pylist()
                before = len(seen_uuids)
                seen_uuids.update(uuids)
                if len(seen_uuids) - before != len(uuids):
                    raise ShardMergeError(f"shard {idx}: duplicated {UUID_COL} values")

            assert writer is not None
            writer.write_table(table)
            if resolved_backend == "polars":
                plate_parts.append(aggregate_fov_cells(table, backend="polars"))
            else:
                plate_parts.append(aggregate_fov_cells(table.to_pandas(), backend="pandas"))
            per_shard.append({"shard": idx, "cells": table.num_rows, "fovs": len(fovs)})
            total_rows += table.num_rows
            del table
    except BaseException:
        if writer is not None:
            writer.close()
        if os.path.exists(tmp_all):
            os.remove(tmp_all)
        raise
    assert writer is not None
    writer.close()

    merged_rows = pq.ParquetFile(tmp_all).metadata.num_rows
    if merged_rows != total_rows:
        os.remove(tmp_all)
        raise ShardMergeError(
            f"row count mismatch: wrote {merged_rows}, shards sum to {total_rows}"
        )
    os.replace(tmp_all, all_path)

    plate = (
        pd.concat(plate_parts, ignore_index=True)
        .sort_values(FOV_COL, kind="stable")
        .reset_index(drop=True)
    )
    if plate[FOV_COL].duplicated().any():
        raise ShardMergeError("duplicate FOV rows in merged plate_cells")
    plate.to_parquet(plate_path, index=False)

    manifest = {
        "num_shards": n,
        "total_cells": int(total_rows),
        "total_fovs": len(seen_fovs),
        "n_columns": len(schema.names),
        "shards": per_shard,
        "all_cells": all_path,
        "plate_cells": plate_path,
    }
    with open(os.path.join(out_dir, "merge_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--shard-dir",
        action="append",
        required=True,
        help="Directory searched recursively for shard parquets (repeatable).",
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Where all_cells.parquet / plate_cells.parquet are written.",
    )
    ap.add_argument(
        "--num-shards", type=int, default=None, help="Expected shard count (optional extra check)."
    )
    args = ap.parse_args(argv)
    try:
        manifest = merge_shards(args.shard_dir, args.out_dir, args.num_shards)
    except ShardMergeError as e:
        print(f"MERGE FAILED: {e}", file=sys.stderr)
        return 1
    print(
        f"Merged {manifest['num_shards']} shards: {manifest['total_cells']:,} cells, "
        f"{manifest['total_fovs']:,} FOVs -> {manifest['all_cells']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
