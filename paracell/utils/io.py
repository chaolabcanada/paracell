import json
import os
import threading
from typing import List, Optional, Tuple

import numpy as np


def _atomic_tmp_path(path: str) -> str:
    """Create a sibling temporary path on the same filesystem for atomic os.replace."""
    return f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"


def atomic_write_json(path: str, payload: dict, indent: int = 4) -> None:
    """Write JSON atomically via temp file + os.replace so crashes never leave torn files."""
    tmp = _atomic_tmp_path(path)
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=indent)
            fh.flush()
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def atomic_write_parquet(df, path: str, compression: str = "snappy") -> None:
    """Write a pandas DataFrame to Parquet atomically via temp file + os.replace."""
    tmp = _atomic_tmp_path(path)
    try:
        df.to_parquet(tmp, index=False, compression=compression)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def atomic_write_csv(df, path: str) -> None:
    """Write a pandas DataFrame to CSV atomically via temp file + os.replace."""
    tmp = _atomic_tmp_path(path)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def atomic_save_seg(save_path: str, dat: dict, compressed: bool = True) -> None:
    """Save a Cellpose/Paracell segmentation payload (.npz or .npy) atomically."""
    tmp = _atomic_tmp_path(save_path)
    try:
        # Passing an open binary handle prevents numpy from auto-appending .npy/.npz.
        with open(tmp, "wb") as fh:
            if compressed:
                np.savez_compressed(fh, dat)
            else:
                np.save(fh, dat)
            fh.flush()
        os.replace(tmp, save_path)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def read_json_safe(path: str) -> Optional[dict]:
    """Read a JSON dict safely; returns None if missing, unreadable, or corrupt."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def read_parquet_meta_safe(path: str) -> Optional[Tuple[int, List[str]]]:
    """Read (num_rows, column_names) from a Parquet footer without loading data.

    Returns None if the file does not exist or has a missing/corrupt Parquet footer.
    """
    if not path or not os.path.isfile(path):
        return None
    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        return int(pf.metadata.num_rows), list(pf.schema_arrow.names)
    except Exception:
        return None


def load_seg(seg_path: str) -> dict:
    """Loads a Cellpose or Paracell modified seg file.

    This works on both compressed npz and not compressed npy.

    Args:
        seg_path (str): Path to the seg file.

    Returns:
        dict: Cellpose segmentation data.
    """

    dat = np.load(seg_path, allow_pickle=True)

    if isinstance(dat, np.lib.npyio.NpzFile):
        with dat:
            arr = dat["arr_0"]
        return arr.item()

    return dat.item()
