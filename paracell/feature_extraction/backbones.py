"""Modern foundation-model backbones for batched, GPU-accelerated deep feature extraction.

Everything here plugs into the existing FOV-batched interface
(``supports_fov_batch = True`` / ``extract_fov_dataframe``) used by
``paracell.pipeline`` and reuses the device/autocast/crop helpers from
``paracell.feature_extraction.dfe``.

Backbones
---------
* ``DINOv2RegViTLFeatureExtractor``  - DINOv2 ViT-L/14 with 4 register tokens (timm).
* ``DINOv3ViTLFeatureExtractor``     - DINOv3 ViT-L/16, LVD-1689M (timm).
* ``DINOv3ViTHFeatureExtractor``     - DINOv3 ViT-H+/16, LVD-1689M (timm).
* ``OpenPhenomFeatureExtractor``     - Recursion CA-MAE ViT-S/16 for fluorescent Cell Painting.
* ``TimmViTFeatureExtractor``        - generic base; pass any timm ``model_name``.

Optimisations shared with ``dfe.py``: ``torch.inference_mode()``, BF16/FP16 autocast on CUDA,
SDPA / FlashAttention (native in ``timm>=1.0``), GPU-side normalisation, single-channel PCIe
transfer with GPU 3-channel expansion, automatic OOM batch-size backoff and direct
numpy -> DataFrame construction.

Heavy dependencies (``timm``, ``transformers``, ``huggingface_hub``) are imported lazily, so
importing this module (and class discovery via ``get_cell_analysis_classes``) is cheap and works
in environments that lack them.

References
----------

* Kraus, O. Z., Kenyon-Dean, K., Saberian, S., et al. (2024). Masked autoencoders for
  microscopy are scalable learners of cellular biology. *Proc. IEEE/CVF CVPR*,
  11757-11768. https://doi.org/10.1109/cvpr52733.2024.01117
* Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: learning robust visual
  features without supervision. *Transactions on Machine Learning Research*.
  https://doi.org/10.48550/arXiv.2304.07193
* Darcet, T., Oquab, M., Mairal, J., & Bojanowski, P. (2024). Vision transformers need
  registers. *ICLR*, 2632-2652. https://doi.org/10.48550/arXiv.2309.16588
* Siméoni, O., Vo, H. V., Seitzer, M., et al. (2025). DINOv3. *arXiv:2508.10104*.
  https://doi.org/10.48550/arXiv.2508.10104
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Type

import numpy as np
import pandas as pd
import torch

from paracell.feature_extraction.analysis import CellAnalysisMixin
from paracell.feature_extraction.dfe import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    _autocast_ctx,
    _select_autocast_dtype,
    _select_device,
    _square_pad_224_gray,
    fcntl,
)
from paracell.paradata import FOV, Cell
from paracell.paralog import get_paralogger

POOL_MODES = ("cls", "cls_patch_mean")
CHANNEL_MODES = ("bag_of_channels", "rgb_triplet")

_CROP_POOL: Optional[ThreadPoolExecutor] = None
_CROP_POOL_WORKERS: int = 0


def _resolve_crop_workers(crop_workers: Optional[int] = None) -> int:
    """Resolve thread count for parallel OpenCV/NumPy cell cropping (GIL-releasing)."""
    if crop_workers is not None:
        return max(1, int(crop_workers))
    env_val = os.environ.get("PARACELL_CROP_WORKERS")
    if env_val:
        try:
            return max(1, int(env_val))
        except ValueError:
            pass
    return min(8, max(2, (os.cpu_count() or 4) // 2))


def _get_crop_pool(max_workers: int) -> ThreadPoolExecutor:
    """Process-wide reusable thread pool for GIL-releasing cell cropping."""
    global _CROP_POOL, _CROP_POOL_WORKERS
    if _CROP_POOL is None or _CROP_POOL_WORKERS < max_workers:
        if _CROP_POOL is not None:
            _CROP_POOL.shutdown(wait=False)
        _CROP_POOL = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="paracell_crop")
        _CROP_POOL_WORKERS = max_workers
    return _CROP_POOL


def _shutdown_crop_pool() -> None:
    global _CROP_POOL, _CROP_POOL_WORKERS
    if _CROP_POOL is not None:
        _CROP_POOL.shutdown(wait=False)
        _CROP_POOL = None
        _CROP_POOL_WORKERS = 0


atexit.register(_shutdown_crop_pool)


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
def _is_oom(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


@contextlib.contextmanager
def _file_lock(lock_dir: str, name: str) -> Iterator[None]:
    """Process-safe exclusive lock (no-op on platforms without ``fcntl``)."""
    if fcntl is None:
        yield
        return
    os.makedirs(lock_dir, exist_ok=True)
    fh = open(os.path.join(lock_dir, name), "w")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _lock_dir() -> str:
    """Directory for cache locks: the HF hub cache if resolvable, else the torch hub dir."""
    env = os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME")
    if env:
        return env
    try:
        return os.path.join(torch.hub.get_dir(), "locks")
    except Exception:  # pragma: no cover - extremely defensive
        return os.path.join(os.path.expanduser("~"), ".cache", "paracell")


def _run_chunked(
    batch_cpu: torch.Tensor,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    batch_size: int,
    name: str,
    to_dtype: Optional[torch.dtype] = torch.float32,
) -> np.ndarray:
    """Run ``forward_fn`` over ``batch_cpu`` in chunks with automatic OOM batch-size backoff.

    ``forward_fn`` receives a chunk already on ``device`` (cast to ``to_dtype`` unless None) and
    must return a ``(chunk, D)`` tensor. Returns a float32 ``(N, D)`` array.
    """
    n_total = batch_cpu.shape[0]
    if n_total == 0:
        return np.empty((0, 0), dtype=np.float32)

    non_blocking = device.type == "cuda"
    if non_blocking and not batch_cpu.is_pinned():
        try:
            batch_cpu = batch_cpu.pin_memory()
        except RuntimeError:
            pass

    cur_bs = max(1, min(int(batch_size), n_total))
    outputs: List[np.ndarray] = []
    idx = 0
    with torch.inference_mode():
        while idx < n_total:
            end = min(idx + cur_bs, n_total)
            try:
                chunk = batch_cpu[idx:end].to(device=device, non_blocking=non_blocking)
                if to_dtype is not None:
                    chunk = chunk.to(dtype=to_dtype)
                emb = forward_fn(chunk)
                outputs.append(emb.float().cpu().numpy())
                idx = end
            except RuntimeError as exc:
                if not _is_oom(exc) or cur_bs == 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                get_paralogger().warning("OOM in %s; retrying with batch_size=%d", name, cur_bs)
    return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)


def _ensure_float32_channels(fov: FOV) -> None:
    for chan_name, chan_image in fov.channels.items():
        if not fov.is_processed_channel(plabel="float32", channel=chan_name):
            if np.issubdtype(chan_image.dtype, np.floating):
                img = chan_image.astype(np.float32, copy=False)
            elif chan_image.dtype == np.uint8:
                img = (chan_image * np.float32(1.0 / 255.0)).astype(np.float32)
            else:
                img = (chan_image * np.float32(1.0 / 65535.0)).astype(np.float32)
            fov.add_processed_channel(plabel="float32", channel=chan_name, arr=img)


def _empty_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["METADATA__OutlineIdx"])


def _build_df(
    prefix: str,
    cells: Sequence[Cell],
    embs_2d: np.ndarray,
    chan_names: Optional[Sequence[str]],
    embed_dim: int,
) -> pd.DataFrame:
    """Direct numpy -> DataFrame. ``chan_names=None`` gives ``{prefix}__Feature_i`` columns."""
    if chan_names is None:
        cols = [f"{prefix}__Feature_{i + 1}" for i in range(embed_dim)]
    else:
        cols = [f"{prefix}__{c}_Feature_{i + 1}" for c in chan_names for i in range(embed_dim)]
    df = pd.DataFrame(embs_2d, columns=cols)
    df.insert(0, "METADATA__OutlineIdx", [int(c.outline_idx) for c in cells])
    return df


def _configure_cuda_inference(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def _should_use_pure_bf16(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and os.environ.get("PARACELL_PURE_BF16", "1") != "0"
        and torch.cuda.is_bf16_supported()
    )


def _should_torch_compile(device: torch.device) -> bool:
    if device.type != "cuda" or os.environ.get("PARACELL_TORCH_COMPILE", "1") == "0":
        return False
    if not hasattr(torch, "compile"):
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 8
    except Exception:
        return False


class _ModelCache:
    """Process-wide model store keyed by string, shared across extractor instances."""

    _models: Dict[str, Tuple[torch.nn.Module, torch.device]] = {}

    @classmethod
    def get(
        cls,
        key: str,
        loader: Callable[[], torch.nn.Module],
        post_load: Optional[Callable[[torch.nn.Module, torch.device], torch.nn.Module]] = None,
    ) -> Tuple[torch.nn.Module, torch.device]:
        if key not in cls._models:
            device = _select_device()
            _configure_cuda_inference(device)
            model = loader()
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            model = model.to(device)
            if _should_use_pure_bf16(device):
                model = model.to(dtype=torch.bfloat16)
            if post_load is not None:
                model = post_load(model, device)
            cls._models[key] = (model, device)
        return cls._models[key]

    @classmethod
    def set(cls, key: str, model: torch.nn.Module, device: Optional[torch.device]) -> None:
        device = device if device is not None else torch.device("cpu")
        cls._models[key] = (model.to(device).eval(), device)

    @classmethod
    def drop(cls, key: str) -> None:
        cls._models.pop(key, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# timm ViT backbones (DINOv2-reg / DINOv3)
# --------------------------------------------------------------------------------------
class TimmViTFeatureExtractor(CellAnalysisMixin):
    """Batched feature extractor for any ungated ``timm`` Vision Transformer.

    Each (cell, channel) masked crop is square-padded, resized to ``img_size`` and sent to the
    GPU as one channel; the 3-channel expansion and ImageNet normalisation happen on the GPU.

    Args:
        model_name: timm model id (required on the generic class, preset on subclasses).
        img_size: Square input resolution (default 224 for speed; DINO models also run at
            their native size, e.g. 518 for DINOv2).
        batch_size: Initial GPU batch size; halves automatically on OOM.
        pool_mode: ``"cls"`` -> D dims (CLS token after final norm);
            ``"cls_patch_mean"`` -> 2*D dims (CLS concatenated with mean of patch tokens).
        crop_generator: Unused; kept for signature parity with ``DINOV2FeatureExtractor``.
    """

    name = "TimmViT"
    prefix = "TIMMVIT"
    supports_fov_batch = True
    model_name: Optional[str] = None

    def __init__(
        self,
        model_name: Optional[str] = None,
        img_size: int = 224,
        batch_size: int = 256,
        pool_mode: str = "cls",
        crop_generator=None,
        crop_workers: Optional[int] = None,
        channel_mode: str = "bag_of_channels",
        rgb_channels: Optional[Sequence[str]] = None,
        rgb_label: str = "RGB",
        channel_subset: Optional[Sequence[str]] = None,
    ):
        if pool_mode not in POOL_MODES:
            raise ValueError(f"pool_mode must be one of {POOL_MODES}, got {pool_mode!r}")
        if channel_mode not in CHANNEL_MODES:
            raise ValueError(f"channel_mode must be one of {CHANNEL_MODES}, got {channel_mode!r}")
        if rgb_channels is not None and len(rgb_channels) != 3:
            raise ValueError(
                f"rgb_channels must have exactly 3 channel names; got {len(rgb_channels)}"
            )
        if model_name is not None:
            self.model_name = model_name
        if not self.model_name:
            raise ValueError(f"{type(self).__name__} requires a timm `model_name`.")
        self.img_size = int(img_size)
        self.batch_size = int(batch_size)
        self.pool_mode = pool_mode
        self.crop_generator = crop_generator
        self.crop_workers = crop_workers
        self.channel_mode = channel_mode
        self.rgb_channels = tuple(rgb_channels) if rgb_channels is not None else None
        self.rgb_label = str(rgb_label)
        self.channel_subset = tuple(channel_subset) if channel_subset is not None else None
        self._norm_cache: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}

    # -- model management ---------------------------------------------------------------
    @property
    def _cache_key(self) -> str:
        return f"timm::{self.model_name}@{self.img_size}"

    def _load_model(self) -> torch.nn.Module:
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "timm>=1.0 is required for ViT backbones (pip install 'timm>=1.0')."
            ) from exc
        with _file_lock(_lock_dir(), ".paracell_timm.lock"):
            model = timm.create_model(
                self.model_name, pretrained=True, num_classes=0, img_size=self.img_size
            )
        get_paralogger().info("Loaded timm model %s (img_size=%d)", self.model_name, self.img_size)
        return model

    @staticmethod
    def _optimize_loaded_model(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
        if _should_torch_compile(device):
            try:
                model = torch.compile(model, mode="default", dynamic=True)
                get_paralogger().info(
                    "Compiled TimmViT backbone with torch.compile(mode='default', dynamic=True)"
                )
            except Exception as exc:
                get_paralogger().warning(
                    "torch.compile failed for TimmViT (%s); falling back to eager", exc
                )
        return model

    def get_model(self) -> Tuple[torch.nn.Module, torch.device]:
        return _ModelCache.get(
            self._cache_key, self._load_model, post_load=self._optimize_loaded_model
        )

    def set_model_for_testing(
        self, model: torch.nn.Module, device: Optional[torch.device] = None
    ) -> None:
        """Inject a lightweight model (no network I/O). Mock must map ``(B,3,S,S) -> (B,D)``;
        for ``cls_patch_mean`` it must also expose ``forward_features`` returning
        ``(B, P + N, D)`` tokens and a ``num_prefix_tokens`` attribute (default 1)."""
        _ModelCache.set(self._cache_key, model, device)

    def deallocate_model(self) -> None:
        _ModelCache.drop(self._cache_key)

    # -- inference ---------------------------------------------------------------------
    def _embed(self, model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.pool_mode == "cls":
            out = model(x)
            return out[:, 0] if out.dim() == 3 else out
        tokens = model.forward_features(x)
        n_prefix = int(getattr(model, "num_prefix_tokens", 1))
        cls = tokens[:, 0]
        patch_mean = tokens[:, n_prefix:].mean(dim=1)
        return torch.cat([cls, patch_mean], dim=-1)

    def _run_batched_tensor(self, batch_cpu: torch.Tensor) -> np.ndarray:
        """``(N, 1 or 3, S, S)`` float32 in [0, 1] -> ``(N, D)`` embeddings."""
        if batch_cpu.shape[0] == 0:
            return np.empty((0, 0), dtype=np.float32)
        if batch_cpu.shape[1] not in (1, 3):
            raise ValueError(
                f"Expected 1-channel or 3-channel input tensor; got shape {tuple(batch_cpu.shape)}"
            )
        model, device = self.get_model()
        amp_dtype = _select_autocast_dtype(device)
        model_dtype = next((p.dtype for p in model.parameters()), torch.float32)
        use_pure_bf16 = device.type == "cuda" and model_dtype == torch.bfloat16
        cache_key = (device, model_dtype if use_pure_bf16 else torch.float32)
        if cache_key not in self._norm_cache:
            norm_dt = torch.bfloat16 if use_pure_bf16 else torch.float32
            self._norm_cache[cache_key] = (
                torch.tensor(_IMAGENET_MEAN, device=device, dtype=norm_dt).view(1, 3, 1, 1),
                torch.tensor(_IMAGENET_STD, device=device, dtype=norm_dt).view(1, 3, 1, 1),
            )
        mean, std = self._norm_cache[cache_key]

        def forward(chunk: torch.Tensor) -> torch.Tensor:
            if chunk.shape[1] == 1:
                chunk = chunk.expand(-1, 3, -1, -1)
            if use_pure_bf16:
                chunk = (chunk.to(dtype=torch.bfloat16) - mean) / std
                return self._embed(model, chunk)
            chunk = (chunk - mean) / std
            with _autocast_ctx(device, amp_dtype):
                return self._embed(model, chunk)

        return _run_chunked(batch_cpu, forward, device, self.batch_size, self.name)

    def _resolve_active_channels(self, fov: FOV) -> List[str]:
        if self.channel_mode == "rgb_triplet":
            if self.rgb_channels is not None:
                missing = [c for c in self.rgb_channels if c not in fov.channels]
                if missing:
                    raise KeyError(
                        f"rgb_channels {missing} not found in FOV {fov.prefix!r} "
                        f"(available: {list(fov.channels)})"
                    )
                return list(self.rgb_channels)
            if len(fov.channels) == 3:
                return list(fov.channels.keys())
            bf_default = ("LowZBF", "Brightfield", "HighZBF")
            if all(c in fov.channels for c in bf_default):
                return list(bf_default)
            raise ValueError(
                f"channel_mode='rgb_triplet' requires 3 channels or explicit rgb_channels; "
                f"FOV {fov.prefix!r} has {list(fov.channels)}"
            )
        if self.channel_subset is not None:
            return [c for c in self.channel_subset if c in fov.channels]
        return list(fov.channels.keys())

    def _fill_rgb_crop_range(
        self,
        buf: np.ndarray,
        cells: Sequence[Cell],
        f32_chans: List[np.ndarray],
        start: int,
        end: int,
    ) -> None:
        size = self.img_size
        for c_idx in range(start, end):
            cell = cells[c_idx]
            x1, y1, x2, y2 = cell.bbox
            mask = cell.mask
            for ch_idx in range(3):
                crop = f32_chans[ch_idx][y1 : y2 + 1, x1 : x2 + 1] * mask
                buf[c_idx, ch_idx] = _square_pad_224_gray(crop, size=size)

    def _build_fov_rgb_crop_buffer(
        self, cells: Sequence[Cell], f32_chans: List[np.ndarray]
    ) -> np.ndarray:
        """Build contiguous ``(N_cells, 3, S, S)`` joint 3-plane RGB crops."""
        n_cells = len(cells)
        buf = np.empty((n_cells, 3, self.img_size, self.img_size), dtype=np.float32)
        n_workers = _resolve_crop_workers(self.crop_workers)
        if n_workers <= 1 or n_cells < 16:
            self._fill_rgb_crop_range(buf, cells, f32_chans, 0, n_cells)
        else:
            chunk = max(8, (n_cells + n_workers - 1) // n_workers)
            pool = _get_crop_pool(n_workers)
            futs = [
                pool.submit(
                    self._fill_rgb_crop_range, buf, cells, f32_chans, s, min(s + chunk, n_cells)
                )
                for s in range(0, n_cells, chunk)
            ]
            for fut in futs:
                fut.result()
        return buf

    def _cell_crops(self, cell: Cell, f32_chans: List[np.ndarray]) -> np.ndarray:
        x1, y1, x2, y2 = cell.bbox
        mask = cell.mask
        out = np.empty((len(f32_chans), 1, self.img_size, self.img_size), dtype=np.float32)
        for i, img in enumerate(f32_chans):
            crop = img[y1 : y2 + 1, x1 : x2 + 1] * mask
            out[i, 0] = _square_pad_224_gray(crop, size=self.img_size)
        return out

    def _fill_crop_range(
        self,
        buf: np.ndarray,
        cells: Sequence[Cell],
        f32_chans: List[np.ndarray],
        start: int,
        end: int,
    ) -> None:
        size = self.img_size
        for c_idx in range(start, end):
            cell = cells[c_idx]
            x1, y1, x2, y2 = cell.bbox
            mask = cell.mask
            for ch_idx, img in enumerate(f32_chans):
                crop = img[y1 : y2 + 1, x1 : x2 + 1] * mask
                buf[c_idx, ch_idx, 0] = _square_pad_224_gray(crop, size=size)

    def _build_fov_crop_buffer(
        self, cells: Sequence[Cell], f32_chans: List[np.ndarray]
    ) -> np.ndarray:
        """Build contiguous ``(N_cells * N_chans, 1, S, S)`` crops using GIL-releasing threads."""
        n_cells = len(cells)
        n_chans = len(f32_chans)
        buf = np.empty((n_cells, n_chans, 1, self.img_size, self.img_size), dtype=np.float32)
        n_workers = _resolve_crop_workers(self.crop_workers)
        if n_workers <= 1 or n_cells < 16:
            self._fill_crop_range(buf, cells, f32_chans, 0, n_cells)
        else:
            chunk = max(8, (n_cells + n_workers - 1) // n_workers)
            pool = _get_crop_pool(n_workers)
            futs = [
                pool.submit(
                    self._fill_crop_range, buf, cells, f32_chans, s, min(s + chunk, n_cells)
                )
                for s in range(0, n_cells, chunk)
            ]
            for fut in futs:
                fut.result()
        return buf.reshape(n_cells * n_chans, 1, self.img_size, self.img_size)

    def extract_fov_dataframe(self, fov: FOV) -> pd.DataFrame:
        cells = fov.cells
        chan_names = self._resolve_active_channels(fov)
        if len(cells) == 0 or len(chan_names) == 0:
            return _empty_df()

        _ensure_float32_channels(fov)
        f32_chans = [fov.get_processed_channel(plabel="float32", channel=c) for c in chan_names]
        if self.channel_mode == "rgb_triplet":
            buf = self._build_fov_rgb_crop_buffer(cells, f32_chans)
            embs = self._run_batched_tensor(torch.from_numpy(buf))
            return _build_df(self.prefix, cells, embs, [self.rgb_label], embs.shape[1])

        buf = self._build_fov_crop_buffer(cells, f32_chans)

        embs = self._run_batched_tensor(torch.from_numpy(buf))
        embed_dim = embs.shape[1]
        embs_2d = embs.reshape(len(cells), len(chan_names) * embed_dim)
        return _build_df(self.prefix, cells, embs_2d, chan_names, embed_dim)

    def analyze_cell(self, cell: Cell, fov: FOV) -> bool:
        chan_names = self._resolve_active_channels(fov)
        if not chan_names:
            return False
        _ensure_float32_channels(fov)
        f32_chans = [fov.get_processed_channel(plabel="float32", channel=c) for c in chan_names]
        if self.channel_mode == "rgb_triplet":
            x1, y1, x2, y2 = cell.bbox
            mask = cell.mask
            rgb = np.empty((1, 3, self.img_size, self.img_size), dtype=np.float32)
            for i in range(3):
                crop = f32_chans[i][y1 : y2 + 1, x1 : x2 + 1] * mask
                rgb[0, i] = _square_pad_224_gray(crop, size=self.img_size)
            emb = self._run_batched_tensor(torch.from_numpy(rgb))[0]
            for i, val in enumerate(emb):
                cell.add_statistic(f"{self.prefix}__{self.rgb_label}_Feature_{i + 1}", float(val))
            return True

        embs = self._run_batched_tensor(torch.from_numpy(self._cell_crops(cell, f32_chans)))
        for chan_name, emb in zip(chan_names, embs):
            for i, val in enumerate(emb):
                cell.add_statistic(f"{self.prefix}__{chan_name}_Feature_{i + 1}", float(val))
        return True


class DINOv2RegViTLFeatureExtractor(TimmViTFeatureExtractor):
    """DINOv2 ViT-L/14 with 4 registers (``img_size=224`` default; 518 is native)."""

    name = "DINOv2-Reg4-ViT-L"
    prefix = "DINOV2_REG_VITL"
    model_name = "vit_large_patch14_reg4_dinov2.lvd142m"

    def __init__(
        self,
        img_size: int = 224,
        batch_size: int = 256,
        pool_mode: str = "cls",
        crop_generator=None,
        crop_workers: Optional[int] = None,
        channel_mode: str = "bag_of_channels",
        rgb_channels: Optional[Sequence[str]] = None,
        rgb_label: str = "RGB",
        channel_subset: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            img_size=img_size,
            batch_size=batch_size,
            pool_mode=pool_mode,
            crop_generator=crop_generator,
            crop_workers=crop_workers,
            channel_mode=channel_mode,
            rgb_channels=rgb_channels,
            rgb_label=rgb_label,
            channel_subset=channel_subset,
        )


class DINOv3ViTLFeatureExtractor(TimmViTFeatureExtractor):
    """DINOv3 ViT-L/16 pretrained on LVD-1689M."""

    name = "DINOv3-ViT-L"
    prefix = "DINOV3_VITL"
    model_name = "vit_large_patch16_dinov3.lvd1689m"

    def __init__(
        self,
        img_size: int = 224,
        batch_size: int = 256,
        pool_mode: str = "cls",
        crop_generator=None,
        crop_workers: Optional[int] = None,
        channel_mode: str = "bag_of_channels",
        rgb_channels: Optional[Sequence[str]] = None,
        rgb_label: str = "RGB",
        channel_subset: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            img_size=img_size,
            batch_size=batch_size,
            pool_mode=pool_mode,
            crop_generator=crop_generator,
            crop_workers=crop_workers,
            channel_mode=channel_mode,
            rgb_channels=rgb_channels,
            rgb_label=rgb_label,
            channel_subset=channel_subset,
        )


class DINOv3ViTHFeatureExtractor(TimmViTFeatureExtractor):
    """DINOv3 ViT-H+/16 pretrained on LVD-1689M."""

    name = "DINOv3-ViT-H"
    prefix = "DINOV3_VITH"
    model_name = "vit_huge_plus_patch16_dinov3.lvd1689m"

    def __init__(
        self,
        img_size: int = 224,
        batch_size: int = 64,
        pool_mode: str = "cls",
        crop_generator=None,
        crop_workers: Optional[int] = None,
        channel_mode: str = "bag_of_channels",
        rgb_channels: Optional[Sequence[str]] = None,
        rgb_label: str = "RGB",
        channel_subset: Optional[Sequence[str]] = None,
    ):
        super().__init__(
            img_size=img_size,
            batch_size=batch_size,
            pool_mode=pool_mode,
            crop_generator=crop_generator,
            crop_workers=crop_workers,
            channel_mode=channel_mode,
            rgb_channels=rgb_channels,
            rgb_label=rgb_label,
            channel_subset=channel_subset,
        )


# --------------------------------------------------------------------------------------
# OpenPhenom (Recursion CA-MAE)
# --------------------------------------------------------------------------------------
OPENPHENOM_REPO = "recursionpharma/OpenPhenom"
OPENPHENOM_EMBED_DIM = 384
OPENPHENOM_IMG_SIZE = 256
_INTENSITY_SCALING = ("fov_p99_9", "cell_minmax", "direct_01")


class _OpenPhenomEncoderWrapper(torch.nn.Module):
    """Lightweight inference wrapper around OpenPhenom's ``MAEEncoder`` that runs without
    requiring ``transformers`` (skips the unused training decoder while matching
    ``MAEModel.predict`` bit-for-bit)."""

    def __init__(self, encoder: torch.nn.Module, normalizer: torch.nn.Module):
        super().__init__()
        self.encoder = encoder
        self.normalizer = normalizer
        self.return_channelwise_embeddings = False
        self.tokens_per_channel = 256

    def predict(self, imgs: torch.Tensor) -> torch.Tensor:
        imgs = torch.nn.functional.instance_norm(self.normalizer(imgs))
        x = self.encoder.vit_backbone.forward_features(imgs)
        if self.return_channelwise_embeddings:
            n, _, d = x.shape
            num_channels = imgs.shape[1]
            x_reshaped = x[:, 1:, :].view(n, num_channels, self.tokens_per_channel, d)
            pooled = x_reshaped.mean(dim=2)
            return pooled.view(n, num_channels * d).contiguous()
        return x[:, 1:, :].mean(dim=1)


def _load_openphenom_model(repo_id: str = OPENPHENOM_REPO) -> torch.nn.Module:
    """Download the OpenPhenom snapshot and load its channel-agnostic MAE encoder.

    Tries ``huggingface_mae.MAEModel.from_pretrained`` first (standard path when
    ``transformers`` is installed). If ``huggingface_mae`` fails solely because
    ``transformers`` is absent, falls back to instantiating the snapshot's own
    ``MAEEncoder`` + ``Normalizer`` directly with ``strict=True`` encoder weight
    verification (requiring only ``torch`` + ``timm``).
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on env
        raise ImportError("huggingface_hub is required for OpenPhenom.") from exc

    with _file_lock(_lock_dir(), ".paracell_openphenom.lock"):
        snap_dir = snapshot_download(repo_id=repo_id)
        pkg = "_paracell_openphenom_" + hashlib.md5(snap_dir.encode()).hexdigest()[:8]
        before = set(sys.modules)
        pkg_mod = types.ModuleType(pkg)
        pkg_mod.__path__ = [snap_dir]  # type: ignore[attr-defined]
        pkg_mod.__package__ = pkg
        sys.modules[pkg] = pkg_mod
        try:
            try:
                mae_mod = importlib.import_module(f"{pkg}.huggingface_mae")
                model = mae_mod.MAEModel.from_pretrained(snap_dir)
            except ModuleNotFoundError as exc:
                if exc.name != "transformers":
                    raise
                mae_modules = importlib.import_module(f"{pkg}.mae_modules")
                normalizer_mod = importlib.import_module(f"{pkg}.normalizer")
                vit_mod = importlib.import_module(f"{pkg}.vit")
                encoder = mae_modules.MAEEncoder(
                    vit_backbone=vit_mod.sincos_positional_encoding_vit(
                        vit_backbone=vit_mod.vit_small_patch16_256(global_pool="avg")
                    ),
                    max_in_chans=11,
                    channel_agnostic=True,
                )
                model = _OpenPhenomEncoderWrapper(encoder, normalizer_mod.Normalizer())
                ckpt_path = os.path.join(snap_dir, "model.safetensors")
                # Recursion's HF repo stores a PyTorch checkpoint dict under model.safetensors.
                # PyTorch >= 2.6 intercepts paths ending in ".safetensors" and dispatches to
                # safetensors.torch.load_file, which fails on the PyTorch zip/pickle payload.
                # Try safetensors first; fall back to BytesIO so torch.load ignores the suffix.
                try:
                    from safetensors.torch import load_file as _st_load_file

                    ckpt = _st_load_file(ckpt_path, device="cpu")
                except Exception:
                    import io

                    with open(ckpt_path, "rb") as _fh:
                        raw_bytes = _fh.read()
                    ckpt = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
                    del raw_bytes
                raw_sd = (
                    ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
                )
                enc_sd = {
                    k[len("encoder.") :]: v for k, v in raw_sd.items() if k.startswith("encoder.")
                }
                if not enc_sd:
                    raise RuntimeError(
                        f"No 'encoder.*' keys found in OpenPhenom checkpoint {ckpt_path}"
                    )
                model.encoder.load_state_dict(enc_sd, strict=True)
        except Exception:
            for k in [k for k in sys.modules if k not in before]:
                if k == pkg or k.startswith(pkg + "."):
                    del sys.modules[k]
            raise
    get_paralogger().info("Loaded OpenPhenom from %s", snap_dir)
    return model


def _patch_timm_parallel_bias_bug(model: torch.nn.Module) -> int:
    """Fix ``timm<=1.0.23`` ``ParallelScalingBlock`` bias ordering (timm Issue #2653).

    In ``timm<=1.0.23``, ``ParallelScalingBlock.forward`` concatenated
    ``torch.cat((self.qkv_bias, self.mlp_bias))`` while ``self.in_split`` is
    ``[mlp_hidden_dim, dim, dim, dim]``, routing ``mlp_bias`` into ``q, k, v``.
    Fixed upstream in ``timm>=1.0.24`` (which also removed the ``qkv_bias`` buffer).
    Structurally detects affected blocks via ``qkv_bias is not None`` so this is a
    clean no-op on ``timm>=1.0.24``.
    """
    import torch.nn.functional as F

    patched = 0
    for blk in model.modules():
        if type(blk).__name__ != "ParallelScalingBlock":
            continue
        if getattr(blk, "qkv_bias", None) is None or getattr(blk, "mlp_bias", None) is None:
            continue

        def _fixed_forward(
            self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            B, N, C = x.shape
            y = self.in_norm(x)
            y = self.in_proj(y)
            x_mlp, q, k, v = torch.split(y, self.in_split, dim=-1)
            if self.mlp_bias is not None:
                x_mlp = x_mlp + self.mlp_bias
            q = self.q_norm(q.view(B, N, self.num_heads, self.head_dim)).transpose(1, 2)
            k = self.k_norm(k.view(B, N, self.num_heads, self.head_dim)).transpose(1, 2)
            v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            if self.fused_attn:
                x_attn = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                )
            else:
                q = q * self.scale
                attn = q @ k.transpose(-2, -1)
                if attn_mask is not None:
                    attn = attn + attn_mask
                attn = attn.softmax(dim=-1)
                attn = self.attn_drop(attn)
                x_attn = attn @ v
            x_attn = x_attn.transpose(1, 2).reshape(B, N, C)
            x_attn = self.attn_out_proj(x_attn)
            x_mlp = self.mlp_act(x_mlp)
            x_mlp = self.mlp_drop(x_mlp)
            x_mlp = self.mlp_out_proj(x_mlp)
            return x + self.drop_path(self.ls(x_attn + x_mlp))

        blk.forward = types.MethodType(_fixed_forward, blk)
        patched += 1
    return patched


def _has_timm_parallel_bias_bug(model: torch.nn.Module) -> bool:
    for blk in model.modules():
        if (
            type(blk).__name__ == "ParallelScalingBlock"
            and getattr(blk, "qkv_bias", None) is not None
            and getattr(blk, "mlp_bias", None) is not None
        ):
            return True
    return False


class OpenPhenomFeatureExtractor(CellAnalysisMixin):
    """Batched multi-channel embeddings from Recursion's OpenPhenom channel-agnostic MAE.

    All channels of a cell are fed jointly as one ``(C, 256, 256)`` image to
    ``MAEModel.predict`` (384-dim aggregate, or ``384*C`` with
    ``return_channelwise_embeddings=True``).

    .. note::
       Official ``recursionpharma/OpenPhenom`` is trained on **fluorescent Cell Painting**
       images and its model card explicitly lists **brightfield microscopy as out of scope**.
       Label-free brightfield -> Cell Painting therefore needs a dedicated virtual-staining
       model trained on paired brightfield + fluorescence data; do not expect these
       embeddings to be meaningful on brightfield-only inputs.

    Args:
        batch_size: Initial GPU batch size; halves automatically on OOM.
        return_channelwise_embeddings: Per-channel 384-dim embeddings instead of aggregate.
        input_dtype: ``"uint8"`` (what the model expects) or ``"float32"`` in [0, 255].
        intensity_scaling: ``"fov_p99_9"`` maps each FOV channel's 99.9th percentile to 255
            (keeps cross-cell intensity relationships); ``"cell_minmax"`` stretches every
            cell-channel crop independently.
    """

    name = "OpenPhenom"
    prefix = "OPENPHENOM"
    supports_fov_batch = True

    def __init__(
        self,
        batch_size: int = 128,
        return_channelwise_embeddings: bool = False,
        input_dtype: str = "uint8",
        intensity_scaling: str = "fov_p99_9",
        crop_generator=None,
        crop_workers: Optional[int] = None,
        channel_subset: Optional[Sequence[str]] = None,
        fix_timm_parallel_bias: bool = False,
        pure_bf16: Optional[bool] = None,
    ):
        if input_dtype not in ("uint8", "float32"):
            raise ValueError("input_dtype must be 'uint8' or 'float32'")
        if intensity_scaling not in _INTENSITY_SCALING:
            raise ValueError(f"intensity_scaling must be one of {_INTENSITY_SCALING}")
        self.batch_size = int(batch_size)
        self.return_channelwise_embeddings = bool(return_channelwise_embeddings)
        self.input_dtype = input_dtype
        self.intensity_scaling = intensity_scaling
        self.crop_generator = crop_generator
        self.crop_workers = crop_workers
        self.channel_subset = tuple(channel_subset) if channel_subset is not None else None
        self.fix_timm_parallel_bias = bool(fix_timm_parallel_bias)
        self.pure_bf16 = pure_bf16
        self.img_size = OPENPHENOM_IMG_SIZE

    _CACHE_KEY = f"openphenom::{OPENPHENOM_REPO}"

    @property
    def _cache_key(self) -> str:
        key = self._CACHE_KEY
        if self.fix_timm_parallel_bias:
            key += "::timm_bias_fix"
        if self.pure_bf16 is False:
            key += "::fp32w"
        elif self.pure_bf16 is True:
            key += "::bf16w"
        return key

    @staticmethod
    def _optimize_loaded_model(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
        if _should_torch_compile(device):
            try:
                vit = getattr(getattr(model, "encoder", None), "vit_backbone", None)
                if vit is not None and hasattr(vit, "forward_features"):
                    vit.forward_features = torch.compile(
                        vit.forward_features, mode="default", dynamic=True
                    )
                    get_paralogger().info(
                        "Compiled OpenPhenom vit_backbone.forward_features with torch.compile"
                    )
            except Exception as exc:
                get_paralogger().warning(
                    "torch.compile failed for OpenPhenom (%s); falling back to eager", exc
                )
        return model

    def _load_configured_model(self) -> torch.nn.Module:
        model = _load_openphenom_model()
        if self.fix_timm_parallel_bias:
            n_patched = _patch_timm_parallel_bias_bug(model)
            if n_patched:
                get_paralogger().info(
                    "Patched %d timm ParallelScalingBlock(s) for Issue #2653 bias-order parity with timm>=1.0.24",
                    n_patched,
                )
        elif _has_timm_parallel_bias_bug(model):
            get_paralogger().warning(
                "Detected timm<=1.0.23 ParallelScalingBlock reversed (qkv_bias, mlp_bias) ordering "
                "(timm Issue #2653). Keeping legacy environment behaviour; pass "
                "fix_timm_parallel_bias=True or upgrade to timm>=1.0.24 for timm>=1.0.24 parity."
            )
        return model

    def get_model(self) -> Tuple[torch.nn.Module, torch.device]:
        if self.pure_bf16 is None:
            return _ModelCache.get(
                self._cache_key,
                self._load_configured_model,
                post_load=self._optimize_loaded_model,
            )
        prev_env = os.environ.get("PARACELL_PURE_BF16")
        os.environ["PARACELL_PURE_BF16"] = "1" if self.pure_bf16 else "0"
        try:
            return _ModelCache.get(
                self._cache_key,
                self._load_configured_model,
                post_load=self._optimize_loaded_model,
            )
        finally:
            if prev_env is None:
                os.environ.pop("PARACELL_PURE_BF16", None)
            else:
                os.environ["PARACELL_PURE_BF16"] = prev_env

    def set_model_for_testing(
        self, model: torch.nn.Module, device: Optional[torch.device] = None
    ) -> None:
        """Inject a mock whose ``predict(x)`` maps ``(B, C, 256, 256) -> (B, 384)`` (or
        ``(B, C, 384)`` / ``(B, C*384)`` when channelwise)."""
        _ModelCache.set(self._cache_key, model, device)

    def deallocate_model(self) -> None:
        _ModelCache.drop(self._cache_key)

    def _predict(self, model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        flag = self.return_channelwise_embeddings
        predict = model.predict
        try:
            accepts_kwarg = "return_channelwise_embeddings" in inspect.signature(predict).parameters
        except (TypeError, ValueError):
            accepts_kwarg = False
        if accepts_kwarg:
            out = predict(x, return_channelwise_embeddings=flag)
        else:
            # The released MAEModel exposes the switch as an attribute.
            if hasattr(model, "return_channelwise_embeddings"):
                model.return_channelwise_embeddings = flag
            out = predict(x)
        return out.reshape(out.shape[0], -1)

    def _run_batched_tensor(self, batch_cpu: torch.Tensor) -> np.ndarray:
        """``(N, C, 256, 256)`` -> ``(N, 384)`` or ``(N, 384*C)``."""
        if batch_cpu.shape[0] == 0:
            return np.empty((0, 0), dtype=np.float32)
        model, device = self.get_model()
        amp_dtype = _select_autocast_dtype(device)

        def forward(chunk: torch.Tensor) -> torch.Tensor:
            with _autocast_ctx(device, amp_dtype):
                return self._predict(model, chunk)

        return _run_chunked(batch_cpu, forward, device, self.batch_size, self.name, to_dtype=None)

    def _fov_scales(self, f32_chans: List[np.ndarray]) -> List[float]:
        if self.intensity_scaling != "fov_p99_9":
            return [0.0] * len(f32_chans)
        n_workers = _resolve_crop_workers(self.crop_workers)
        if n_workers <= 1 or len(f32_chans) <= 1:
            return [float(np.percentile(img, 99.9)) for img in f32_chans]
        pool = _get_crop_pool(min(n_workers, len(f32_chans)))
        return list(pool.map(lambda img: float(np.percentile(img, 99.9)), f32_chans))

    def _to_input(self, crop_sq: np.ndarray, hi: float) -> np.ndarray:
        if self.intensity_scaling == "direct_01":
            scaled = crop_sq * 255.0
        elif self.intensity_scaling == "cell_minmax" or hi <= 0:
            lo, hi_c = float(crop_sq.min()), float(crop_sq.max())
            scaled = (crop_sq - lo) * (255.0 / (hi_c - lo)) if hi_c > lo else np.zeros_like(crop_sq)
        else:
            scaled = crop_sq * (255.0 / hi)
        return np.clip(scaled, 0.0, 255.0)

    def _resolve_active_channels(self, fov: FOV) -> List[str]:
        if self.channel_subset is not None:
            return [c for c in self.channel_subset if c in fov.channels]
        return list(fov.channels.keys())

    def _cell_stack(
        self, cell: Cell, f32_chans: List[np.ndarray], scales: List[float]
    ) -> np.ndarray:
        x1, y1, x2, y2 = cell.bbox
        mask = cell.mask
        out = np.empty((len(f32_chans), self.img_size, self.img_size), dtype=np.float32)
        for i, (img, hi) in enumerate(zip(f32_chans, scales)):
            crop = img[y1 : y2 + 1, x1 : x2 + 1] * mask
            out[i] = self._to_input(_square_pad_224_gray(crop, size=self.img_size), hi)
        return out

    def _fill_stack_range(
        self,
        stacks: np.ndarray,
        cells: Sequence[Cell],
        f32_chans: List[np.ndarray],
        scales: List[float],
        start: int,
        end: int,
    ) -> None:
        size = self.img_size
        as_u8 = self.input_dtype == "uint8"
        for c_idx in range(start, end):
            cell = cells[c_idx]
            x1, y1, x2, y2 = cell.bbox
            mask = cell.mask
            for ch_idx, (img, hi) in enumerate(zip(f32_chans, scales)):
                crop = img[y1 : y2 + 1, x1 : x2 + 1] * mask
                scaled = self._to_input(_square_pad_224_gray(crop, size=size), hi)
                if as_u8:
                    stacks[c_idx, ch_idx] = np.rint(scaled).astype(np.uint8)
                else:
                    stacks[c_idx, ch_idx] = scaled

    def _build_fov_stacks(
        self, cells: Sequence[Cell], f32_chans: List[np.ndarray], scales: List[float]
    ) -> torch.Tensor:
        """Build contiguous ``(N_cells, N_chans, 256, 256)`` tensor using GIL-releasing threads."""
        n_cells = len(cells)
        n_chans = len(f32_chans)
        out_dtype = np.uint8 if self.input_dtype == "uint8" else np.float32
        stacks = np.empty((n_cells, n_chans, self.img_size, self.img_size), dtype=out_dtype)
        n_workers = _resolve_crop_workers(self.crop_workers)
        if n_workers <= 1 or n_cells < 16:
            self._fill_stack_range(stacks, cells, f32_chans, scales, 0, n_cells)
        else:
            chunk = max(8, (n_cells + n_workers - 1) // n_workers)
            pool = _get_crop_pool(n_workers)
            futs = [
                pool.submit(
                    self._fill_stack_range,
                    stacks,
                    cells,
                    f32_chans,
                    scales,
                    s,
                    min(s + chunk, n_cells),
                )
                for s in range(0, n_cells, chunk)
            ]
            for fut in futs:
                fut.result()
        return torch.from_numpy(stacks)

    def _finalize(self, stacks: np.ndarray) -> torch.Tensor:
        if self.input_dtype == "uint8":
            return torch.from_numpy(np.rint(stacks).astype(np.uint8))
        return torch.from_numpy(stacks.astype(np.float32, copy=False))

    def extract_fov_dataframe(self, fov: FOV) -> pd.DataFrame:
        cells = fov.cells
        chan_names = self._resolve_active_channels(fov)
        if len(cells) == 0 or len(chan_names) == 0:
            return _empty_df()

        _ensure_float32_channels(fov)
        f32_chans = [fov.get_processed_channel(plabel="float32", channel=c) for c in chan_names]
        scales = self._fov_scales(f32_chans)
        tensor = self._build_fov_stacks(cells, f32_chans, scales)

        embs = self._run_batched_tensor(tensor)
        return self._embs_to_df(cells, chan_names, embs)

    def _embs_to_df(
        self, cells: Sequence[Cell], chan_names: Sequence[str], embs: np.ndarray
    ) -> pd.DataFrame:
        if self.return_channelwise_embeddings:
            if embs.shape[1] % len(chan_names) != 0:
                raise ValueError(
                    f"Channelwise embedding width {embs.shape[1]} not divisible by {len(chan_names)} channels"
                )
            per_chan = embs.shape[1] // len(chan_names)
            return _build_df(self.prefix, cells, embs, list(chan_names), per_chan)
        return _build_df(self.prefix, cells, embs, None, embs.shape[1])

    def analyze_cell(self, cell: Cell, fov: FOV) -> bool:
        chan_names = self._resolve_active_channels(fov)
        if not chan_names:
            return False
        _ensure_float32_channels(fov)
        f32_chans = [fov.get_processed_channel(plabel="float32", channel=c) for c in chan_names]
        scales = self._fov_scales(f32_chans)
        stack = self._cell_stack(cell, f32_chans, scales)[None]
        embs = self._run_batched_tensor(self._finalize(stack))
        df = self._embs_to_df([cell], chan_names, embs)
        for col in df.columns:
            if col != "METADATA__OutlineIdx":
                cell.add_statistic(col, float(df[col].iloc[0]))
        return True


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------
BACKBONE_REGISTRY: Dict[str, Type[CellAnalysisMixin]] = {
    cls.name: cls
    for cls in (
        DINOv2RegViTLFeatureExtractor,
        DINOv3ViTLFeatureExtractor,
        DINOv3ViTHFeatureExtractor,
        OpenPhenomFeatureExtractor,
    )
}


def list_available_backbones() -> List[str]:
    """Names usable in ``analyses:`` of the pipeline config."""
    return sorted(BACKBONE_REGISTRY)
