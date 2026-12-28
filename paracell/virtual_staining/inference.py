"""Batched GPU/CPU Virtual Cell Painting inference and Paracell FOV integration.

Supports:

* Exact 2x2 non-overlapping quadrant synthesis (``tile_mode="quadrant"``) for strict
  parity with 256x256-trained 512x512 virtual-staining checkpoints.
* Overlapping raised-cosine (Hann) windowed tiling (``tile_mode="tiled_blend"``) for
  seam-free full-resolution synthesis across arbitrary FOV sizes.
* Direct full-frame synthesis (``tile_mode="full"``) with reflect padding to multiples of 32.
* Local ``.pt``/``.pth``/``.safetensors`` checkpoints, multi-checkpoint ensemble averaging,
  and optional Hugging Face Hub download via ``huggingface_hub``.
* Shared process-wide ``_ModelCache``, mixed-precision autocast, and OOM batch-size backoff.

References
----------

* Cross-Zamirski, J. O., Mouchet, E., Williams, G., Schönlieb, C.-B., Turkki, R., &
  Wang, Y. (2022). Label-free prediction of cell painting from brightfield images.
  *Scientific Reports*, 12, 10001. https://doi.org/10.1038/s41598-022-12914-x
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn

from paracell.feature_extraction.backbones import _is_oom, _ModelCache
from paracell.feature_extraction.dfe import _autocast_ctx, _select_autocast_dtype
from paracell.improcess.brightfield import (
    DEFAULT_BF_Z_CHANNELS,
    compose_bf_dpc_stack,
    compose_bf_rgb,
    extract_bf_planes_from_fov,
)
from paracell.paradata import FOV
from paracell.paralog import get_paralogger
from paracell.virtual_staining.models import DEFAULT_VIRTUAL_CP_CHANNELS, VirtualCPUNet

TileMode = Literal["quadrant", "tiled_blend", "full"]
ChannelStrategy = Literal["replace", "append"]


def _extract_state_dict(payload: object) -> Dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("ema_state_dict", "model_state_dict", "model", "state_dict"):
            if key in payload and isinstance(payload[key], dict):
                sd = payload[key]
                break
        else:
            sd = payload
    else:
        raise TypeError(f"Unexpected checkpoint payload type: {type(payload)}")

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        name = k[len("module.") :] if k.startswith("module.") else k
        cleaned[name] = v
    if not cleaned:
        raise ValueError("Checkpoint contained no tensor weights.")
    return cleaned


def _load_weights_file(path: Union[str, Path]) -> Dict[str, torch.Tensor]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Virtual CP checkpoint not found: {p}")
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        return _extract_state_dict(load_file(str(p), device="cpu"))
    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    return _extract_state_dict(raw)


def _hann_window_2d(tile_size: int) -> np.ndarray:
    """Strictly positive 2D raised-cosine blending window for seam-free tile stitching."""
    w1d = 0.5 - 0.5 * np.cos(
        2.0 * np.pi * (np.arange(tile_size, dtype=np.float32) + 0.5) / tile_size
    )
    w1d = np.maximum(w1d, 1e-3)
    return (w1d[:, None] * w1d[None, :]).astype(np.float32)


def _tile_positions(length: int, tile_size: int, stride: int) -> List[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def _resize_chw(arr: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    c, h, w = arr.shape
    th, tw = int(out_hw[0]), int(out_hw[1])
    if (h, w) == (th, tw):
        return arr
    interp = cv2.INTER_AREA if (th < h or tw < w) else cv2.INTER_LINEAR
    out = np.empty((c, th, tw), dtype=np.float32)
    for ci in range(c):
        out[ci] = cv2.resize(arr[ci], (tw, th), interpolation=interp)
    return out


class _EnsembleVirtualCP(nn.Module):
    """Lightweight averaging wrapper when multiple fold checkpoints are supplied."""

    def __init__(self, models: Sequence[nn.Module]) -> None:
        super().__init__()
        self.models = nn.ModuleList(list(models))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc = self.models[0](x)
        for mdl in self.models[1:]:
            acc = acc + mdl(x)
        return acc / float(len(self.models))


class VirtualCPTranslator:
    """Translate label-free brightfield FOVs into virtual Cell Painting fluorescence channels.

    Args:
        checkpoint_path: Local path (or sequence of fold checkpoint paths to average).
        hf_repo_id: Optional Hugging Face Hub repository ID if downloading weights remotely
            (e.g. ``"nguyenldavid/paracell-virtual-cp"``).
        hf_filename: Filename inside ``hf_repo_id`` (default ``"virtual_cp_resnet34.safetensors"``).
        encoder_name: ``timm`` encoder backbone name (default ``"resnet34"``).
        use_tie_dpc: If ``True`` (default), feeds 5-ch ``[LowZBF, BF, HighZBF, DPC_phase,
            DPC_curv]``; if ``False``, feeds 3-ch ``[LowZBF, BF, HighZBF]``.
        out_chans: Number of output virtual fluorescence channels (default ``5``).
        tile_mode: ``"quadrant"`` (exact 2x2 non-overlapping quadrants), ``"tiled_blend"``
            (overlapping Hann-windowed seam-free tiles), or ``"full"`` (single padded pass).
        tile_size: Tile edge length for ``"tiled_blend"`` mode (default ``256``).
        tile_overlap: Overlap in pixels for ``"tiled_blend"`` mode (default ``64``).
        batch_size: Initial GPU tile batch size (halves automatically on CUDA OOM).
        work_size: Optional square working resolution (e.g. ``512``) for synthesis before
            resizing back to native FOV shape. ``None`` runs at native FOV resolution.
        amp_dtype: Optional explicit autocast dtype (e.g. ``torch.float16`` for exact parity
            with FP16-trained checkpoints; ``None`` uses Paracell's device default).
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
        hf_repo_id: Optional[str] = None,
        hf_filename: Optional[str] = None,
        encoder_name: str = "resnet34",
        use_tie_dpc: bool = True,
        in_chans: Optional[int] = None,
        out_chans: int = 5,
        tile_mode: TileMode = "quadrant",
        tile_size: int = 256,
        tile_overlap: int = 64,
        batch_size: int = 32,
        work_size: Optional[int] = None,
        amp_dtype: Optional[torch.dtype] = None,
        cache_key: Optional[str] = None,
    ) -> None:
        if tile_mode not in ("quadrant", "tiled_blend", "full"):
            raise ValueError(
                f"tile_mode must be 'quadrant', 'tiled_blend', or 'full'; got {tile_mode!r}"
            )
        if tile_overlap >= tile_size:
            raise ValueError(
                f"tile_overlap ({tile_overlap}) must be strictly less than tile_size ({tile_size})"
            )

        if checkpoint_path is None:
            self.checkpoint_paths: List[str] = []
        elif isinstance(checkpoint_path, (str, Path)):
            self.checkpoint_paths = [str(checkpoint_path)]
        else:
            self.checkpoint_paths = [str(p) for p in checkpoint_path]

        self.hf_repo_id = hf_repo_id
        self.hf_filename = hf_filename
        self.encoder_name = str(encoder_name)
        self.use_tie_dpc = bool(use_tie_dpc)
        self.in_chans = int(in_chans) if in_chans is not None else (5 if self.use_tie_dpc else 3)
        self.out_chans = int(out_chans)
        self.tile_mode: TileMode = tile_mode
        self.tile_size = int(tile_size)
        self.tile_overlap = int(tile_overlap)
        self.batch_size = max(1, int(batch_size))
        self.work_size = int(work_size) if work_size is not None else None
        self.amp_dtype = amp_dtype
        self._explicit_cache_key = cache_key

    @property
    def _cache_key(self) -> str:
        if self._explicit_cache_key:
            return self._explicit_cache_key
        if self.checkpoint_paths:
            src = "|".join(os.path.abspath(p) for p in self.checkpoint_paths)
        elif self.hf_repo_id:
            src = f"hf://{self.hf_repo_id}/{self.hf_filename or 'virtual_cp_resnet34.safetensors'}"
        else:
            src = f"uninitialized::{id(self)}"
        return f"virtual_cp::{self.encoder_name}::{self.in_chans}to{self.out_chans}::{src}"

    def _resolve_checkpoint_paths(self) -> List[str]:
        if self.checkpoint_paths:
            return list(self.checkpoint_paths)
        if self.hf_repo_id:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:  # pragma: no cover - depends on env
                raise ImportError(
                    "huggingface_hub is required to download Virtual CP weights from Hugging Face "
                    "(install via `pip install 'paracell[v3]'`)."
                ) from exc
            fname = self.hf_filename or "virtual_cp_resnet34.safetensors"
            local = hf_hub_download(repo_id=self.hf_repo_id, filename=fname)
            return [str(local)]
        raise ValueError(
            "VirtualCPTranslator requires `checkpoint_path` or `hf_repo_id` (or `set_model_for_testing`)."
        )

    def _load_model(self) -> nn.Module:
        paths = self._resolve_checkpoint_paths()
        models: List[nn.Module] = []
        for p in paths:
            mdl = VirtualCPUNet(
                encoder_name=self.encoder_name,
                in_chans=self.in_chans,
                out_chans=self.out_chans,
                pretrained_encoder=False,
            )
            sd = _load_weights_file(p)
            mdl.load_state_dict(sd, strict=True)
            mdl.eval()
            models.append(mdl)
        get_paralogger().info(
            "Loaded VirtualCPTranslator (%s, %d->%d ch, %d checkpoint(s))",
            self.encoder_name,
            self.in_chans,
            self.out_chans,
            len(models),
        )
        return models[0] if len(models) == 1 else _EnsembleVirtualCP(models)

    def get_model(self) -> Tuple[nn.Module, torch.device]:
        # Virtual CP keeps float32 weights with explicit autocast for GroupNorm/sigmoid stability
        prev_env = os.environ.get("PARACELL_PURE_BF16")
        os.environ["PARACELL_PURE_BF16"] = "0"
        try:
            return _ModelCache.get(self._cache_key, self._load_model)
        finally:
            if prev_env is None:
                os.environ.pop("PARACELL_PURE_BF16", None)
            else:
                os.environ["PARACELL_PURE_BF16"] = prev_env

    def set_model_for_testing(
        self, model: nn.Module, device: Optional[torch.device] = None
    ) -> None:
        """Inject a lightweight mock model ``(B, C_in, H, W) -> (B, C_out, H, W)`` for tests."""
        _ModelCache.set(self._cache_key, model, device)

    def deallocate_model(self) -> None:
        _ModelCache.drop(self._cache_key)

    def _run_tiles(self, tiles_f01: np.ndarray) -> np.ndarray:
        """Run forward pass on ``(N, C_in, H, W)`` float32 ``[0, 1]`` tiles with OOM backoff."""
        n_total = tiles_f01.shape[0]
        if n_total == 0:
            return np.empty(
                (0, self.out_chans, tiles_f01.shape[2], tiles_f01.shape[3]), dtype=np.float32
            )

        model, device = self.get_model()
        amp_dtype = self.amp_dtype if self.amp_dtype is not None else _select_autocast_dtype(device)
        cur_bs = max(1, min(self.batch_size, n_total))
        outputs: List[np.ndarray] = []
        idx = 0

        with torch.inference_mode():
            while idx < n_total:
                end = min(idx + cur_bs, n_total)
                try:
                    xb = torch.from_numpy(
                        np.ascontiguousarray(tiles_f01[idx:end], dtype=np.float32)
                    ).to(device=device, non_blocking=(device.type == "cuda"))
                    with _autocast_ctx(device, amp_dtype):
                        yb = model(xb)
                    outputs.append(yb.float().clamp(0.0, 1.0).cpu().numpy())
                    idx = end
                except RuntimeError as exc:
                    if not _is_oom(exc) or cur_bs == 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    get_paralogger().warning(
                        "OOM in VirtualCPTranslator; retrying with batch_size=%d", cur_bs
                    )

        return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)

    def _synthesize_quadrant(self, x_nchw: np.ndarray) -> np.ndarray:
        n, c, h, w = x_nchw.shape
        mh, mw = h // 2, w // 2
        if h < 2 or w < 2 or (h % 2 != 0) or (w % 2 != 0):
            return self._synthesize_tiled_blend(x_nchw)

        q_list = np.empty((n * 4, c, mh, mw), dtype=np.float32)
        q_list[0::4] = x_nchw[:, :, :mh, :mw]
        q_list[1::4] = x_nchw[:, :, :mh, mw : 2 * mw]
        q_list[2::4] = x_nchw[:, :, mh : 2 * mh, :mw]
        q_list[3::4] = x_nchw[:, :, mh : 2 * mh, mw : 2 * mw]

        out_q = self._run_tiles(q_list)
        out = np.empty((n, out_q.shape[1], h, w), dtype=np.float32)
        out[:, :, :mh, :mw] = out_q[0::4]
        out[:, :, :mh, mw : 2 * mw] = out_q[1::4]
        out[:, :, mh : 2 * mh, :mw] = out_q[2::4]
        out[:, :, mh : 2 * mh, mw : 2 * mw] = out_q[3::4]
        return out

    def _synthesize_tiled_blend(self, x_nchw: np.ndarray) -> np.ndarray:
        n, c, h, w = x_nchw.shape
        ts = self.tile_size
        stride = max(1, ts - self.tile_overlap)

        pad_h = max(0, ts - h)
        pad_w = max(0, ts - w)
        if pad_h > 0 or pad_w > 0:
            x_pad = np.pad(x_nchw, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        else:
            x_pad = x_nchw
        hp, wp = x_pad.shape[2], x_pad.shape[3]
        ys = _tile_positions(hp, ts, stride)
        xs = _tile_positions(wp, ts, stride)

        coords: List[Tuple[int, int, int]] = []
        tiles: List[np.ndarray] = []
        for ni in range(n):
            for y0 in ys:
                for x0 in xs:
                    coords.append((ni, y0, x0))
                    tiles.append(x_pad[ni, :, y0 : y0 + ts, x0 : x0 + ts])

        preds = self._run_tiles(np.stack(tiles, axis=0))
        c_out = preds.shape[1]
        win = _hann_window_2d(ts)[None, :, :]  # (1, ts, ts)

        acc = np.zeros((n, c_out, hp, wp), dtype=np.float32)
        wsum = np.zeros((n, 1, hp, wp), dtype=np.float32)
        for (ni, y0, x0), pred in zip(coords, preds):
            acc[ni, :, y0 : y0 + ts, x0 : x0 + ts] += pred * win
            wsum[ni, :, y0 : y0 + ts, x0 : x0 + ts] += win

        out = acc / np.maximum(wsum, 1e-6)
        return np.clip(out[:, :, :h, :w], 0.0, 1.0).astype(np.float32, copy=False)

    def _synthesize_full(self, x_nchw: np.ndarray) -> np.ndarray:
        _, _, h, w = x_nchw.shape
        pad_h = (32 - (h % 32)) % 32
        pad_w = (32 - (w % 32)) % 32
        if pad_h > 0 or pad_w > 0:
            x_pad = np.pad(x_nchw, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        else:
            x_pad = x_nchw
        out = self._run_tiles(x_pad)
        return out[:, :, :h, :w]

    def synthesize_batch(
        self,
        inp_nchw: np.ndarray,
        return_uint8: bool = False,
    ) -> np.ndarray:
        """Synthesize virtual fluorescence channels for a batch ``(N, C_in, H, W)``.

        Accepts ``uint8`` in ``[0, 255]`` or floating-point arrays in ``[0, 1]``.
        Returns ``float32`` in ``[0, 1]`` (or ``uint8`` in ``[0, 255]`` when ``return_uint8=True``).
        """
        arr = np.asarray(inp_nchw)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.ndim != 4:
            raise ValueError(f"Expected 3D or 4D array (N, C, H, W); got shape {arr.shape}")
        if arr.dtype == np.uint8:
            x_f01 = arr.astype(np.float32) * np.float32(1.0 / 255.0)
        else:
            x_f01 = arr.astype(np.float32, copy=False)

        if self.tile_mode == "quadrant":
            out_f01 = self._synthesize_quadrant(x_f01)
        elif self.tile_mode == "tiled_blend":
            out_f01 = self._synthesize_tiled_blend(x_f01)
        else:
            out_f01 = self._synthesize_full(x_f01)

        if return_uint8:
            return np.clip(np.rint(out_f01 * 255.0), 0, 255).astype(np.uint8)
        return out_f01

    def translate_fov(
        self,
        fov: FOV,
        input_channels: Sequence[str] = DEFAULT_BF_Z_CHANNELS,
        output_channels: Sequence[str] = DEFAULT_VIRTUAL_CP_CHANNELS,
        channel_strategy: ChannelStrategy = "replace",
        output_prefix: str = "Virt_",
        restore_orig_shape: bool = True,
        save_dir: Optional[Union[str, Path]] = None,
        eps: float = 1e-4,
    ) -> Dict[str, np.ndarray]:
        """Synthesize virtual Cell Painting channels in-memory and inject them into ``fov``.

        Args:
            fov: Paracell ``FOV`` with loaded brightfield channel(s).
            input_channels: Brightfield Z-channel names ``(high_z, brightfield, low_z)`` or
                a 1-element list for single-plane brightfield.
            output_channels: Output virtual stain names (default ``Mito, AGP, RNA, ER, DNA``).
            channel_strategy: ``"replace"`` swaps ``fov.channels`` to ``output_channels``;
                ``"append"`` keeps existing brightfield channels and adds ``{output_prefix}{ch}``.
            output_prefix: Prefix applied to virtual channel names when ``channel_strategy="append"``.
            restore_orig_shape: Resize synthesized channels back to original FOV ``(H, W)``
                when ``work_size`` differs from native resolution.
            save_dir: Optional directory to save synthesized virtual TIFFs.
            eps: Regularization epsilon for TIE-DPC axial phase gradient.

        Returns:
            Dict mapping each added virtual channel name to its array on ``fov.channels``.
        """
        if channel_strategy not in ("replace", "append"):
            raise ValueError(
                f"channel_strategy must be 'replace' or 'append'; got {channel_strategy!r}"
            )

        high_z, bf, low_z = extract_bf_planes_from_fov(fov, input_channels=input_channels)
        orig_hw = bf.shape[-2:]
        ref_dtype = next(iter(fov.channels.values())).dtype if fov.channels else np.uint16

        if self.use_tie_dpc:
            inp_chw = compose_bf_dpc_stack(high_z, bf, low_z, eps=eps)
        else:
            inp_chw = compose_bf_rgb(low_z, bf, high_z)

        if self.work_size is not None and orig_hw != (self.work_size, self.work_size):
            inp_chw = _resize_chw(inp_chw, (self.work_size, self.work_size))

        pred_chw = self.synthesize_batch(inp_chw[None, ...], return_uint8=False)[0]
        if restore_orig_shape and pred_chw.shape[-2:] != orig_hw:
            pred_chw = _resize_chw(pred_chw, orig_hw)

        if len(output_channels) != pred_chw.shape[0]:
            raise ValueError(
                f"output_channels length ({len(output_channels)}) != model output channels ({pred_chw.shape[0]})."
            )

        scale = 255.0 if ref_dtype == np.uint8 else 65535.0
        out_dtype = np.uint8 if ref_dtype == np.uint8 else np.uint16

        if channel_strategy == "replace":
            fov.channels.clear()
            fov.processed_channels.clear()
            fov._shape = pred_chw.shape[-2:]
            names = list(output_channels)
        else:
            fov.processed_channels.clear()
            names = [f"{output_prefix}{ch}" for ch in output_channels]

        written: Dict[str, np.ndarray] = {}
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)

        for name, plane in zip(names, pred_chw):
            arr = np.clip(np.rint(plane * scale), 0, scale).astype(out_dtype)
            fov.channels[name] = arr
            written[name] = arr
            if save_dir is not None:
                cv2.imwrite(os.path.join(str(save_dir), f"{fov.prefix}--{name}.tif"), arr)

        return written


__all__ = ["TileMode", "ChannelStrategy", "VirtualCPTranslator"]
