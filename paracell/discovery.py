"""Automatic dataset layout discovery, generic FOV loading, and preset config synthesis.

Enables Paracell's CLI (``paracell inspect``, ``paracell init``, ``paracell run``) and
``plate_type: "auto" | "generic"`` configs to operate on arbitrary microscopy folders
while preserving full backward compatibility with ``chao_lab`` and ``cell_painting`` plates.
"""

from __future__ import annotations

import importlib.util
import os
import re
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import yaml

from paracell.config import (
    AnalysisPipelineConfig,
    IlluminationCorrectionConfig,
    SegmentationConfig,
    VirtualStainingConfig,
    clean_dataclass_export,
)
from paracell.paradata import FOV, Plate, Well
from paracell.paralog import get_paralogger

DetectedFormat = Literal[
    "chao_lab",
    "cell_painting",
    "opera_phenix",
    "delimited_channels",
    "multichannel_stack",
    "single_channel_flat",
]

PresetName = Literal["classical", "v3", "fov", "virtual_cp"]

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# Standard Broad Cell Painting channel orderings for w1..w5 and 8-channel CP+BF plates.
DEFAULT_CP_5CH = ["DNA", "ER", "RNA", "AGP", "Mito"]
DEFAULT_CP_8CH = ["DNA", "ER", "RNA", "AGP", "Mito", "HighZBF", "Brightfield", "LowZBF"]

_CHAO_DECON_RE = re.compile(r"^(.+?)--3D Decon_([^.]+)\.tiff?$", re.IGNORECASE)
_OPERA_PHENIX_RE = re.compile(
    r"^r(\d{2})c(\d{2})f(\d{2,3})(?:p(\d{2}))?-ch(\d+).*\.tiff?$", re.IGNORECASE
)
_WELL_TOKEN_RE = re.compile(r"(?:^|[_\-/\\])([A-P]\d{1,2})(?:$|[_\-/\\])", re.IGNORECASE)

_NUCLEAR_HINTS = ("dapi", "dna", "hoechst", "nuc", "nuclei", "nucleus")
_CYTO_HINTS = ("agp", "actin", "phalloidin", "cyto", "wga", "gfp", "cyan", "er", "rna", "mito")
_BF_HINTS = ("brightfield", "highzbf", "lowzbf", "bf", "phase", "transmitted", "dpc")
_NON_CHANNEL_SUFFIX_RE = re.compile(
    r"^(?:fov|site|img|image|frame|tile|field|sample|s|f|p|z|t)\d+$", re.IGNORECASE
)

ImageSource = Union[str, Tuple[str, int]]


def _row_num_to_letter(row_num: int) -> str:
    if 1 <= row_num <= 26:
        return chr(ord("A") + row_num - 1)
    return f"R{row_num:02d}"


def _is_ignored_file(name: str) -> bool:
    low = name.lower()
    if name.startswith(".") or name.startswith("._"):
        return True
    if "thumb" in low:
        return True
    if low.endswith(("_seg.npy", "_seg.npz", "_cells.csv", "_imdata.json", "_overlay.png")):
        return True
    if "_cp_masks" in low or "_masks." in low:
        return True
    return False


def _natural_key(text: str) -> List[Union[int, str]]:
    parts = re.split(r"(\d+)", text)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _extract_well_name(prefix: str, rel_parent: str = "") -> str:
    m = _WELL_TOKEN_RE.search(prefix)
    if m:
        return m.group(1).upper()
    if rel_parent and rel_parent != ".":
        leaf = Path(rel_parent).name
        m2 = _WELL_TOKEN_RE.search(f"_{leaf}_")
        if m2:
            return m2.group(1).upper()
        if len(leaf) <= 24:
            return leaf
    return "W01"


def _probe_image_meta(path: str) -> Tuple[Optional[Tuple[int, ...]], Optional[str], int]:
    """Return (shape, dtype_str, n_pages) for an image file without loading full stacks if avoidable."""
    low = path.lower()
    if low.endswith((".tif", ".tiff")):
        try:
            ok, pages = cv2.imreadmulti(path, flags=cv2.IMREAD_UNCHANGED)
            if ok and pages:
                first = pages[0]
                if len(pages) > 1:
                    return (len(pages), *first.shape), str(first.dtype), len(pages)
                return tuple(first.shape), str(first.dtype), 1
        except Exception:
            pass
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None, None, 0
    return tuple(img.shape), str(img.dtype), 1


def _suggest_seg_channels(channels: Sequence[str]) -> List[str]:
    if not channels:
        return []
    if len(channels) == 1:
        return [channels[0], channels[0]]

    nuc = None
    for hint in _NUCLEAR_HINTS:
        for ch in channels:
            if hint in ch.lower():
                nuc = ch
                break
        if nuc is not None:
            break

    cyto = None
    for hint in _CYTO_HINTS:
        for ch in channels:
            if ch == nuc:
                continue
            if hint in ch.lower():
                cyto = ch
                break
        if cyto is not None:
            break

    if cyto and nuc:
        return [cyto, nuc]
    if nuc:
        other = next((c for c in channels if c != nuc), nuc)
        return [other, nuc]
    return [channels[0], channels[1]]


def _has_brightfield_triplet(channels: Sequence[str]) -> bool:
    lows = {c.lower() for c in channels}
    if {"highzbf", "brightfield", "lowzbf"}.issubset(lows):
        return True
    bf_hits = [c for c in channels if any(h in c.lower() for h in _BF_HINTS)]
    return len(bf_hits) >= 3


class DirectoryFOV(FOV):
    """Generic FOV adapter supporting arbitrary channel-to-file or stack-page mappings."""

    def __init__(
        self,
        prefix: str,
        project_dir: str,
        channel_to_source: Dict[str, ImageSource],
    ):
        super().__init__(prefix)
        self._project_dir = project_dir
        self._channel_to_source: Dict[str, ImageSource] = dict(channel_to_source)

    def load_channels(
        self,
        parent_path: str = "",
        divider: str = "_",
        suffixes: Optional[List[str]] = None,
        ext: str = ".tif",
        reload: bool = False,
    ) -> None:
        if self.is_channels_loaded() and not reload:
            return

        wanted = set(suffixes) if suffixes is not None else None
        stack_cache: Dict[str, List[np.ndarray]] = {}
        array_cache: Dict[str, np.ndarray] = {}

        for key, source in self._channel_to_source.items():
            if wanted is not None and key not in wanted:
                continue
            if source is None:
                continue

            if isinstance(source, tuple):
                fpath, chan_idx = source
                abs_path = fpath if os.path.isabs(fpath) else os.path.join(self._project_dir, fpath)
                img = self._read_stack_channel(abs_path, chan_idx, stack_cache, array_cache)
            else:
                abs_path = (
                    source if os.path.isabs(source) else os.path.join(self._project_dir, source)
                )
                img = cv2.imread(abs_path, cv2.IMREAD_UNCHANGED)
                if img is not None and img.ndim == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            if img is None:
                get_paralogger().warning(
                    "Failed to load channel %s for FOV %s from %r.", key, self.prefix, source
                )
                continue

            self.channels[key] = img

    @staticmethod
    def _read_stack_channel(
        abs_path: str,
        chan_idx: int,
        stack_cache: Dict[str, List[np.ndarray]],
        array_cache: Dict[str, np.ndarray],
    ) -> Optional[np.ndarray]:
        low = abs_path.lower()
        if low.endswith((".tif", ".tiff")):
            if abs_path not in stack_cache:
                ok, pages = cv2.imreadmulti(abs_path, flags=cv2.IMREAD_UNCHANGED)
                stack_cache[abs_path] = list(pages) if (ok and pages) else []
            pages = stack_cache[abs_path]
            if len(pages) > 1:
                if 0 <= chan_idx < len(pages):
                    return pages[chan_idx]
                return None

        if abs_path not in array_cache:
            arr = cv2.imread(abs_path, cv2.IMREAD_UNCHANGED)
            if arr is None:
                return None
            if arr.ndim == 3 and arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
            array_cache[abs_path] = arr

        arr = array_cache[abs_path]
        if arr.ndim == 2:
            return arr if chan_idx == 0 else None
        if arr.ndim == 3 and 0 <= chan_idx < arr.shape[2]:
            return arr[:, :, chan_idx]
        return None


@dataclass
class FOVRecord:
    well_name: str
    prefix: str
    channel_sources: Dict[str, ImageSource]


@dataclass
class DetectedDataset:
    root_dir: str
    format: DetectedFormat
    plate_type: Literal["chao_lab", "cell_painting", "generic"]
    plate_name: str
    n_wells: int
    n_fovs: int
    n_files: int
    channels: List[str]
    raw_channel_tokens: List[str] = field(default_factory=list)
    image_shape: Optional[Tuple[int, ...]] = None
    image_dtype: Optional[str] = None
    has_brightfield_triplet: bool = False
    suggested_seg_channels: List[str] = field(default_factory=list)
    sample_fovs: List[Tuple[str, str, Dict[str, str]]] = field(default_factory=list)
    fov_records: List[FOVRecord] = field(default_factory=list, repr=False)
    warnings: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, object]:
        return {
            "root_dir": self.root_dir,
            "format": self.format,
            "plate_type": self.plate_type,
            "plate_name": self.plate_name,
            "n_wells": self.n_wells,
            "n_fovs": self.n_fovs,
            "n_files": self.n_files,
            "channels": list(self.channels),
            "raw_channel_tokens": list(self.raw_channel_tokens),
            "image_shape": list(self.image_shape) if self.image_shape else None,
            "image_dtype": self.image_dtype,
            "has_brightfield_triplet": self.has_brightfield_triplet,
            "suggested_seg_channels": list(self.suggested_seg_channels),
            "sample_fovs": [
                {"well": w, "prefix": p, "channels": m} for w, p, m in self.sample_fovs
            ],
            "warnings": list(self.warnings),
        }


@dataclass
class EnvironmentInfo:
    cpu_count: int
    cuda_available: bool
    mps_available: bool
    gpu_names: List[str]
    extras: Dict[str, bool]
    cellpose_major: Optional[int]

    def to_dict(self) -> Dict[str, object]:
        return {
            "cpu_count": self.cpu_count,
            "cuda_available": self.cuda_available,
            "mps_available": self.mps_available,
            "gpu_names": list(self.gpu_names),
            "extras": dict(self.extras),
            "cellpose_major": self.cellpose_major,
        }


def probe_environment() -> EnvironmentInfo:
    """Inspect local compute hardware and installed optional Paracell dependencies."""
    cpu_count = os.cpu_count() or 1
    cuda_available = False
    mps_available = False
    gpu_names: List[str] = []

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        mps_backend = getattr(torch.backends, "mps", None)
        mps_available = bool(mps_backend is not None and mps_backend.is_available())
    except Exception:
        pass

    def _has_mod(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except Exception:
            return False

    extras = {
        "v3": all(_has_mod(m) for m in ("timm", "polars", "huggingface_hub", "safetensors")),
        "illumcor": _has_mod("basicpy"),
        "harmony": _has_mod("harmonypy"),
        "questionary": _has_mod("questionary"),
        "rich": _has_mod("rich"),
    }

    cellpose_major: Optional[int] = None
    try:
        cp_ver = importlib_metadata.version("cellpose")
        cellpose_major = int(cp_ver.split(".")[0])
    except Exception:
        pass

    return EnvironmentInfo(
        cpu_count=cpu_count,
        cuda_available=cuda_available,
        mps_available=mps_available,
        gpu_names=gpu_names,
        extras=extras,
        cellpose_major=cellpose_major,
    )


def _collect_image_files(root: Path, recursive: bool = True) -> List[Path]:
    files: List[Path] = []
    if recursive:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d != "__pycache__"
            )
            for fname in sorted(filenames):
                if _is_ignored_file(fname):
                    continue
                if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                    files.append(Path(dirpath) / fname)
    else:
        for entry in sorted(root.iterdir()):
            if not entry.is_file() or _is_ignored_file(entry.name):
                continue
            if entry.suffix.lower() in IMAGE_EXTENSIONS:
                files.append(entry)
    return files


def _try_parse_cell_painting(
    files: Sequence[Path], root: Path
) -> Optional[Tuple[List[FOVRecord], List[str]]]:
    """Match Broad/ImageXpress `<plate>_<well>_<site>_w<N><uuid>.tif` files."""
    grouped: Dict[Tuple[str, str], Dict[int, str]] = {}
    matched = 0
    for fpath in files:
        if fpath.suffix.lower() not in (".tif", ".tiff"):
            continue
        tokens = fpath.name.split("_")
        if len(tokens) < 4:
            continue
        chan_token = tokens[3]
        if not chan_token.startswith("w"):
            continue
        digits = []
        for ch in chan_token[1:]:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if not digits:
            continue
        w_idx = int("".join(digits))
        if w_idx < 1:
            continue
        well_name = tokens[1]
        site_name = tokens[2]
        grouped.setdefault((well_name, site_name), {})[w_idx] = str(fpath.relative_to(root))
        matched += 1

    if matched == 0 or matched < max(1, int(0.6 * len(files))):
        return None

    all_w = sorted({w for chs in grouped.values() for w in chs})
    raw_tokens = [f"w{i}" for i in all_w]
    plate_name = root.name
    records: List[FOVRecord] = []
    for well_name, site_name in sorted(
        grouped.keys(), key=lambda x: (_natural_key(x[0]), _natural_key(x[1]))
    ):
        ch_map = {
            f"w{idx}": grouped[(well_name, site_name)][idx]
            for idx in sorted(grouped[(well_name, site_name)])
        }
        records.append(
            FOVRecord(
                well_name=well_name,
                prefix=f"{plate_name}_{well_name}_{site_name}",
                channel_sources=ch_map,
            )
        )
    return records, raw_tokens


def _try_parse_chao_lab(
    files: Sequence[Path], root: Path
) -> Optional[Tuple[List[FOVRecord], List[str]]]:
    grouped: Dict[str, Dict[str, str]] = {}
    matched = 0
    for fpath in files:
        m = _CHAO_DECON_RE.match(fpath.name)
        if not m:
            continue
        prefix, chan = m.group(1), m.group(2)
        grouped.setdefault(prefix, {})[chan] = str(fpath.relative_to(root))
        matched += 1

    if matched == 0 or matched < max(1, int(0.6 * len(files))):
        return None

    channels = sorted({c for chs in grouped.values() for c in chs}, key=_natural_key)
    records: List[FOVRecord] = []
    for prefix in sorted(grouped.keys(), key=_natural_key):
        well_name = prefix.split("--")[0] if "--" in prefix else _extract_well_name(prefix)
        records.append(
            FOVRecord(well_name=well_name, prefix=prefix, channel_sources=grouped[prefix])
        )
    return records, channels


def _try_parse_opera_phenix(
    files: Sequence[Path], root: Path
) -> Optional[Tuple[List[FOVRecord], List[str]]]:
    grouped: Dict[Tuple[str, str], Dict[int, str]] = {}
    matched = 0
    for fpath in files:
        m = _OPERA_PHENIX_RE.match(fpath.name)
        if not m:
            continue
        row_num, col_num, fov_num, plane_num, ch_num = (
            int(m.group(1)),
            int(m.group(2)),
            int(m.group(3)),
            m.group(4),
            int(m.group(5)),
        )
        well_name = f"{_row_num_to_letter(row_num)}{col_num:02d}"
        site_tag = f"f{fov_num:02d}" + (f"p{plane_num}" if plane_num else "")
        grouped.setdefault((well_name, site_tag), {})[ch_num] = str(fpath.relative_to(root))
        matched += 1

    if matched == 0 or matched < max(1, int(0.6 * len(files))):
        return None

    all_ch = sorted({c for chs in grouped.values() for c in chs})
    raw_tokens = [f"ch{i}" for i in all_ch]
    records: List[FOVRecord] = []
    for well_name, site_tag in sorted(
        grouped.keys(), key=lambda x: (_natural_key(x[0]), _natural_key(x[1]))
    ):
        ch_map = {
            f"ch{idx}": grouped[(well_name, site_tag)][idx]
            for idx in sorted(grouped[(well_name, site_tag)])
        }
        records.append(
            FOVRecord(well_name=well_name, prefix=f"{well_name}_{site_tag}", channel_sources=ch_map)
        )
    return records, raw_tokens


def _try_parse_delimited_channels(
    files: Sequence[Path], root: Path
) -> Optional[Tuple[List[FOVRecord], List[str]]]:
    """Detect `<prefix>_<channel>.ext` or `<prefix>-<channel>.ext` layouts."""
    if len(files) < 2:
        return None

    best_candidate: Optional[Tuple[int, List[FOVRecord], List[str]]] = None

    for delim in ("_", "-"):
        grouped: Dict[Tuple[str, str], Dict[str, str]] = {}
        suffix_counts: Counter[str] = Counter()
        parsed_count = 0

        for fpath in files:
            stem = fpath.stem
            if delim not in stem:
                continue
            prefix, chan = stem.rsplit(delim, 1)
            if not prefix or not chan or len(chan) > 24:
                continue
            rel_parent = str(fpath.parent.relative_to(root))
            key = (rel_parent, prefix)
            grouped.setdefault(key, {})[chan] = str(fpath.relative_to(root))
            suffix_counts[chan] += 1
            parsed_count += 1

        if parsed_count < max(2, int(0.7 * len(files))):
            continue

        distinct_chans = list(suffix_counts.keys())
        if not (2 <= len(distinct_chans) <= 12):
            continue
        if all(_NON_CHANNEL_SUFFIX_RE.match(ch) for ch in distinct_chans):
            continue

        multi_chan_fovs = sum(1 for chs in grouped.values() if len(chs) >= 2)
        if multi_chan_fovs < max(1, int(0.6 * len(grouped))):
            continue

        channels = sorted(distinct_chans, key=_natural_key)
        records: List[FOVRecord] = []
        for rel_parent, prefix in sorted(
            grouped.keys(), key=lambda x: (_natural_key(x[0]), _natural_key(x[1]))
        ):
            well_name = _extract_well_name(prefix, rel_parent)
            full_prefix = (
                f"{Path(rel_parent).name}_{prefix}"
                if rel_parent not in ("", ".") and Path(rel_parent).name not in prefix
                else prefix
            )
            records.append(
                FOVRecord(
                    well_name=well_name,
                    prefix=full_prefix,
                    channel_sources=grouped[(rel_parent, prefix)],
                )
            )

        score = multi_chan_fovs * len(channels)
        if best_candidate is None or score > best_candidate[0]:
            best_candidate = (score, records, channels)

    if best_candidate is None:
        return None
    return best_candidate[1], best_candidate[2]


def _default_channel_names_for_tokens(
    fmt: DetectedFormat,
    raw_tokens: Sequence[str],
    user_channels: Optional[Sequence[str]] = None,
) -> List[str]:
    if user_channels:
        return list(user_channels)
    if fmt == "cell_painting":
        if len(raw_tokens) == 5:
            return list(DEFAULT_CP_5CH)
        if len(raw_tokens) == 8:
            return list(DEFAULT_CP_8CH)
    if fmt == "opera_phenix":
        if len(raw_tokens) == 5:
            return list(DEFAULT_CP_5CH)
        if len(raw_tokens) == 8:
            return list(DEFAULT_CP_8CH)
    return list(raw_tokens)


def _remap_record_channels(
    records: List[FOVRecord], raw_tokens: Sequence[str], final_channels: Sequence[str]
) -> List[FOVRecord]:
    if list(raw_tokens) == list(final_channels):
        return records
    token_to_name = {
        tok: final_channels[i] if i < len(final_channels) else tok
        for i, tok in enumerate(raw_tokens)
    }
    remapped: List[FOVRecord] = []
    for rec in records:
        new_map = {token_to_name.get(k, k): v for k, v in rec.channel_sources.items()}
        remapped.append(
            FOVRecord(well_name=rec.well_name, prefix=rec.prefix, channel_sources=new_map)
        )
    return remapped


def inspect_image_dir(
    image_dir: Union[str, Path],
    recursive: bool = True,
    channels: Optional[Sequence[str]] = None,
) -> DetectedDataset:
    """Auto-detect plate layout, FOV grouping, channel names, and image metadata."""
    root = Path(image_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")

    files = _collect_image_files(root, recursive=recursive)
    if not files:
        raise ValueError(f"No supported microscopy images found in {root}")

    warnings_list: List[str] = []
    fmt: DetectedFormat
    plate_type: Literal["chao_lab", "cell_painting", "generic"]
    raw_tokens: List[str]
    records: List[FOVRecord]

    chao = _try_parse_chao_lab(files, root)
    cp = None if chao else _try_parse_cell_painting(files, root)
    phenix = None if (chao or cp) else _try_parse_opera_phenix(files, root)

    first_shape, first_dtype, first_pages = _probe_image_meta(str(files[0]))
    is_multichannel_file = first_pages > 1 or (
        first_shape is not None and len(first_shape) == 3 and first_shape[2] in (3, 4)
    )
    delim = (
        None
        if (chao or cp or phenix or is_multichannel_file)
        else _try_parse_delimited_channels(files, root)
    )

    if chao is not None:
        records, raw_tokens = chao
        fmt = "chao_lab"
        plate_type = "chao_lab"
    elif cp is not None:
        records, raw_tokens = cp
        fmt = "cell_painting"
        plate_type = "cell_painting"
    elif phenix is not None:
        records, raw_tokens = phenix
        fmt = "opera_phenix"
        plate_type = "generic"
    elif delim is not None:
        records, raw_tokens = delim
        fmt = "delimited_channels"
        plate_type = "generic"
    elif is_multichannel_file:
        n_ch = first_pages if first_pages > 1 else int(first_shape[2])  # type: ignore[index]
        if first_pages > 1:
            raw_tokens = [f"ch{i + 1}" for i in range(n_ch)]
        else:
            raw_tokens = ["R", "G", "B", "A"][:n_ch]
        fmt = "multichannel_stack"
        plate_type = "generic"
        records = []
        for fpath in files:
            rel = str(fpath.relative_to(root))
            rel_parent = str(fpath.parent.relative_to(root))
            well_name = _extract_well_name(fpath.stem, rel_parent)
            prefix = (
                f"{Path(rel_parent).name}_{fpath.stem}"
                if rel_parent not in ("", ".") and Path(rel_parent).name not in fpath.stem
                else fpath.stem
            )
            ch_map: Dict[str, ImageSource] = {raw_tokens[i]: (rel, i) for i in range(n_ch)}
            records.append(FOVRecord(well_name=well_name, prefix=prefix, channel_sources=ch_map))
    else:
        fmt = "single_channel_flat"
        plate_type = "generic"
        raw_tokens = ["Gray"]
        records = []
        for fpath in files:
            rel = str(fpath.relative_to(root))
            rel_parent = str(fpath.parent.relative_to(root))
            well_name = _extract_well_name(fpath.stem, rel_parent)
            prefix = (
                f"{Path(rel_parent).name}_{fpath.stem}"
                if rel_parent not in ("", ".") and Path(rel_parent).name not in fpath.stem
                else fpath.stem
            )
            records.append(
                FOVRecord(well_name=well_name, prefix=prefix, channel_sources={"Gray": rel})
            )

    final_channels = _default_channel_names_for_tokens(fmt, raw_tokens, user_channels=channels)
    if channels and len(channels) != len(raw_tokens):
        warnings_list.append(
            f"Provided {len(channels)} channel name(s) for {len(raw_tokens)} detected channel(s)."
        )
    records = _remap_record_channels(records, raw_tokens, final_channels)

    wells = sorted({r.well_name for r in records}, key=_natural_key)
    incomplete = sum(1 for r in records if len(r.channel_sources) < len(final_channels))
    if incomplete > 0:
        warnings_list.append(
            f"{incomplete}/{len(records)} FOV(s) are missing one or more expected channels."
        )

    sample_fovs: List[Tuple[str, str, Dict[str, str]]] = []
    for rec in records[:3]:
        disp = {
            k: (f"{v[0]}[ch{v[1]}]" if isinstance(v, tuple) else str(v))
            for k, v in rec.channel_sources.items()
        }
        sample_fovs.append((rec.well_name, rec.prefix, disp))

    return DetectedDataset(
        root_dir=str(root),
        format=fmt,
        plate_type=plate_type,
        plate_name=root.name,
        n_wells=len(wells),
        n_fovs=len(records),
        n_files=len(files),
        channels=final_channels,
        raw_channel_tokens=raw_tokens,
        image_shape=first_shape,
        image_dtype=first_dtype,
        has_brightfield_triplet=_has_brightfield_triplet(final_channels),
        suggested_seg_channels=_suggest_seg_channels(final_channels),
        sample_fovs=sample_fovs,
        fov_records=records,
        warnings=warnings_list,
    )


def create_generic_plate(
    image_dir: str,
    plate_name: str,
    channels: Optional[Sequence[str]] = None,
    detected: Optional[DetectedDataset] = None,
) -> Plate:
    """Build a Paracell ``Plate`` of ``DirectoryFOV`` objects from any detected directory."""
    ds = detected if detected is not None else inspect_image_dir(image_dir, channels=channels)
    plate = Plate(name=plate_name, path=ds.root_dir)

    wells_map: Dict[str, List[FOVRecord]] = OrderedDict()
    for rec in ds.fov_records:
        wells_map.setdefault(rec.well_name, []).append(rec)

    for loc, (well_name, recs) in enumerate(wells_map.items()):
        well = Well(name=well_name, loc=loc, parent_plate=plate)
        plate.add_well(well)
        for rec in recs:
            fov = DirectoryFOV(
                prefix=rec.prefix,
                project_dir=ds.root_dir,
                channel_to_source=rec.channel_sources,
            )
            fov.set_parent_path(ds.root_dir)
            fov.set_parent(well)
            well.add_fov(fov)

    return plate


def build_preset_config(
    detected: DetectedDataset,
    output_dir: Union[str, Path],
    preset: PresetName = "classical",
    *,
    plate_name: Optional[str] = None,
    channels: Optional[Sequence[str]] = None,
    seg_channels: Optional[Sequence[str]] = None,
    seg_backend: Optional[str] = None,
    backbone: Optional[str] = None,
    embedding_mode: Optional[Literal["single_cell", "fov", "both"]] = None,
    save_analysis_mode: Literal["append", "overwrite", "resume"] = "resume",
    n_workers: Optional[int] = None,
    virtual_cp_repo: str = "nguyenldavid/paracell-virtual-cp",
    virtual_cp_checkpoint: Optional[str] = None,
    env: Optional[EnvironmentInfo] = None,
) -> AnalysisPipelineConfig:
    """Build a runnable ``AnalysisPipelineConfig`` from a ``DetectedDataset`` and workflow preset."""
    env_info = env if env is not None else probe_environment()
    final_channels = list(channels) if channels else list(detected.channels)
    final_seg_channels = (
        list(seg_channels) if seg_channels else _suggest_seg_channels(final_channels)
    )
    workers = n_workers if n_workers is not None else min(4, max(1, env_info.cpu_count // 2))
    out_str = str(Path(output_dir).expanduser().resolve())

    resolved_seg_backend = seg_backend or (
        "cellpose_sam" if env_info.cellpose_major and env_info.cellpose_major >= 4 else "cellpose3"
    )

    classical_analyses = [
        "Basic Shape Analysis",
        "Intensity Analysis",
        "Texture Analysis",
        "Colocalization Analysis",
        "Object Analysis",
        "Compartment Analysis",
    ]

    vs_cfg: Optional[VirtualStainingConfig] = None
    resolved_mode: Literal["single_cell", "fov", "both"] = embedding_mode or "single_cell"

    if preset == "classical":
        analyses: List[str] = list(classical_analyses)
        if backbone:
            analyses.append(backbone)
    elif preset == "v3":
        chosen_backbone = backbone or "OpenPhenom"
        analyses = [*classical_analyses, chosen_backbone]
    elif preset == "fov":
        chosen_backbone = backbone or "DINOv3-ViT-L"
        analyses = [chosen_backbone]
        resolved_mode = embedding_mode or "fov"
    elif preset == "virtual_cp":
        chosen_backbone = backbone or "OpenPhenom"
        analyses = [*classical_analyses, chosen_backbone]
        bf_in = [
            c
            for c in ("HighZBF", "Brightfield", "LowZBF")
            if any(ch.lower() == c.lower() for ch in final_channels)
        ]
        if len(bf_in) != 3:
            bf_in = final_channels[:3]
        vs_cfg = VirtualStainingConfig(
            enabled=True,
            checkpoint_path=virtual_cp_checkpoint,
            hf_repo_id=None if virtual_cp_checkpoint else virtual_cp_repo,
            hf_filename=None if virtual_cp_checkpoint else "virtual_cp_resnet34.safetensors",
            input_channels=bf_in,
            output_channels=["Mito", "AGP", "RNA", "ER", "DNA"],
            use_tie_dpc=True,
            tile_mode="tiled_blend",
            channel_strategy="replace",
        )
        final_seg_channels = ["AGP", "DNA"]
    else:
        raise ValueError(f"Unknown preset {preset!r}; expected classical, v3, fov, or virtual_cp.")

    return AnalysisPipelineConfig(
        plate_name=plate_name or detected.plate_name,
        plate_type=detected.plate_type,
        image_dir=detected.root_dir,
        output_dir=out_str,
        channels=final_channels,
        save_analysis_mode=save_analysis_mode,
        seg_override=False,
        quality_control=True,
        well_range=(0, None),
        n_workers=workers,
        analyses=analyses,
        illumination_correction_config=IlluminationCorrectionConfig(
            use_illumcor=False,
            illumcor_model_path=None,
            illumcor_path=os.path.join(out_str, "illumcor"),
        ),
        segmentation_config=SegmentationConfig(
            channels=final_seg_channels,
            seg_model_path=None,
            save_compressed=True,
            batch_size=8 if env_info.cuda_available else 2,
            load_workers=min(4, workers),
            image_cell_diam=0,
            seg_backend=resolved_seg_backend,
        ),
        embedding_mode=resolved_mode,
        virtual_staining_config=vs_cfg,
    )


def save_analysis_config_yaml(config: AnalysisPipelineConfig, path: Union[str, Path]) -> Path:
    """Serialize an ``AnalysisPipelineConfig`` to a clean, ``load_analysis_config``-compatible YAML."""
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = clean_dataclass_export(config)
    # Preserve explicit None keys expected by AnalysisPipelineConfig required dataclass fields.
    payload.setdefault("channels", config.channels)
    payload.setdefault("analyses", config.analyses)
    payload.setdefault("well_range", [0, None])
    payload["well_range"] = list(config.well_range)
    payload.setdefault("illumination_correction_config", {})
    payload["illumination_correction_config"].setdefault("illumcor_model_path", None)
    payload.setdefault("segmentation_config", {})
    payload["segmentation_config"].setdefault("seg_model_path", None)
    text = "# Generated by Paracell CLI\n" + yaml.safe_dump(payload, sort_keys=False)
    out.write_text(text, encoding="utf-8")
    return out


__all__ = [
    "DetectedDataset",
    "DetectedFormat",
    "DirectoryFOV",
    "EnvironmentInfo",
    "FOVRecord",
    "PresetName",
    "build_preset_config",
    "create_generic_plate",
    "inspect_image_dir",
    "probe_environment",
    "save_analysis_config_yaml",
]
