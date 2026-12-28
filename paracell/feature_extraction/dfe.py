"""CUDA-accelerated Deep Feature Extraction analysis module.

Optimizations over stock Paracell v2:
- Process-safe file-locked Torch Hub loading (eliminates multi-worker cold-cache race).
- Automatic PyTorch 2.x SDPA (FlashAttention / Memory-Efficient Attention) patching
  into DINOv2 blocks when xFormers is unavailable (works across CUDA, MPS, and CPU).
- Dynamic FOV-level batched inference with `torch.inference_mode()`, automatic
  BF16/FP16 autocast on CUDA, GPU-native ImageNet normalization, single-channel
  PCIe transfer + GPU 3-channel expansion, and automatic OOM batch-size backoff.
- Distinct 5-channel optical colour mapping in RGBDINOv2 (fixes the FITC/Cy3 and
  Mito/ER RED-channel collision bug; optional `legacy_colour_map=True` available).
- Direct numpy-to-DataFrame construction avoiding millions of per-float dict inserts.
"""

from __future__ import annotations

import logging
import os
import types
import warnings
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import transforms

from paracell.feature_extraction.analysis import CellAnalysisMixin, ImageAnalysisMixin
from paracell.feature_extraction.crop import CropGenerator
from paracell.improcess import debug, ops
from paracell.improcess.ops import RGBColor
from paracell.paradata import FOV, Cell
from paracell.paralog import get_paralogger

try:
    import fcntl
except ImportError:  # Windows fallback
    fcntl = None


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _patch_dinov2_sdpa(model: torch.nn.Module) -> int:
    """Patch DINOv2 Attention / MemEffAttention modules to use PyTorch 2.x
    `F.scaled_dot_product_attention` (FlashAttention / cuDNN SDPA) whenever
    `attn_bias is None`, avoiding slow unfused FP32 fallback without xFormers."""
    if not hasattr(F, "scaled_dot_product_attention"):
        return 0

    def _sdpa_forward(self, x: torch.Tensor, attn_bias=None) -> torch.Tensor:
        if attn_bias is not None:
            return self._orig_forward(x, attn_bias=attn_bias)
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    patched = 0
    for mod in model.modules():
        cls_name = mod.__class__.__name__
        if (
            cls_name in ("Attention", "MemEffAttention")
            and hasattr(mod, "qkv")
            and hasattr(mod, "proj")
        ):
            if not hasattr(mod, "_orig_forward"):
                mod._orig_forward = mod.forward
                mod.forward = types.MethodType(_sdpa_forward, mod)
                patched += 1
    return patched


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _select_autocast_dtype(device: torch.device) -> Optional[torch.dtype]:
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return None


def _autocast_ctx(device: torch.device, dtype: Optional[torch.dtype]):
    if dtype is not None and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def _square_pad_224_gray(crop_2d: np.ndarray, size: int = 224) -> np.ndarray:
    """Pad a 2D float32 masked cell crop to a square canvas (dim = max(h, w) + 1,
    matching ops.centre_paste(..., 'dynamic')) and resize to (size, size)."""
    h, w = crop_2d.shape[:2]
    dim = max(h, w) + 1
    canvas = np.zeros((dim, dim), dtype=np.float32)
    c = dim // 2
    y1 = c - h // 2
    x1 = c - w // 2
    canvas[y1 : y1 + h, x1 : x1 + w] = crop_2d
    if dim == size:
        return canvas
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR)


def _square_pad_224_rgb(crop_rgb: np.ndarray, size: int = 224) -> np.ndarray:
    """Pad an HxWx3 float32 composite crop to a square canvas, min-max normalize
    to uint8 [0, 255] (matching legacy RGBDINOv2), and resize to (size, size, 3)."""
    h, w = crop_rgb.shape[:2]
    dim = max(h, w) + 1
    canvas = np.zeros((dim, dim, 3), dtype=np.float32)
    c = dim // 2
    y1 = c - h // 2
    x1 = c - w // 2
    canvas[y1 : y1 + h, x1 : x1 + w, :] = crop_rgb
    cmax = float(canvas.max())
    cmin = float(canvas.min())
    if cmax > cmin:
        canvas = (canvas - cmin) * (255.0 / (cmax - cmin))
    canvas_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    if dim == size:
        return canvas_u8
    return cv2.resize(canvas_u8, (size, size), interpolation=cv2.INTER_LINEAR)


class DINOv2Singleton:
    _model: Optional[torch.nn.Module] = None
    _device: torch.device = _select_device()
    _autocast_dtype: Optional[torch.dtype] = _select_autocast_dtype(_device)
    _mean_gpu: Optional[torch.Tensor] = None
    _std_gpu: Optional[torch.Tensor] = None

    @classmethod
    def get_device(cls) -> torch.device:
        return cls._device

    @classmethod
    def get_autocast_dtype(cls) -> Optional[torch.dtype]:
        return cls._autocast_dtype

    @classmethod
    def get_norm_tensors(cls) -> Tuple[torch.Tensor, torch.Tensor]:
        if cls._mean_gpu is None or cls._mean_gpu.device != cls._device:
            cls._mean_gpu = torch.tensor(
                _IMAGENET_MEAN, device=cls._device, dtype=torch.float32
            ).view(1, 3, 1, 1)
            cls._std_gpu = torch.tensor(
                _IMAGENET_STD, device=cls._device, dtype=torch.float32
            ).view(1, 3, 1, 1)
        return cls._mean_gpu, cls._std_gpu

    @classmethod
    def set_model_for_testing(
        cls, model: torch.nn.Module, device: Optional[torch.device] = None
    ) -> None:
        """Inject a lightweight deterministic model for unit tests without network I/O."""
        cls._device = device if device is not None else torch.device("cpu")
        cls._autocast_dtype = _select_autocast_dtype(cls._device)
        cls._model = model.to(cls._device).eval()
        cls._mean_gpu = None
        cls._std_gpu = None

    @classmethod
    def get_model(cls) -> torch.nn.Module:
        if cls._model is None:
            hub_dir = torch.hub.get_dir()
            os.makedirs(hub_dir, exist_ok=True)
            lock_path = os.path.join(hub_dir, ".dinov2_hub.lock")
            lock_fh = open(lock_path, "w") if fcntl is not None else None
            try:
                if lock_fh is not None:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*xFormers.*")
                    model = torch.hub.load(
                        "facebookresearch/dinov2",
                        "dinov2_vitl14",
                        verbose=False,
                    )
            finally:
                if lock_fh is not None:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                    lock_fh.close()

            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            n_patched = _patch_dinov2_sdpa(model)
            get_paralogger().info(
                "Loaded dinov2_vitl14 on %s (autocast=%s, sdpa_blocks=%d)",
                cls._device,
                cls._autocast_dtype,
                n_patched,
            )
            cls._model = model.to(cls._device)
        return cls._model

    @classmethod
    def deallocate_model(cls) -> None:
        if cls._model is not None:
            del cls._model
            cls._model = None
        cls._mean_gpu = None
        cls._std_gpu = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class DINOV2FeatureExtractor(CellAnalysisMixin, ImageAnalysisMixin):
    """Batched CUDA-accelerated DINOv2 deep feature extractor."""

    name = "DINOv2"
    prefix = "DINO"
    supports_fov_batch = True

    def __init__(self, crop_generator: Optional[CropGenerator] = None, batch_size: int = 128):
        self.crop_generator = crop_generator
        self.batch_size = int(batch_size)

        # Retained for backward-compatible analyze_cell / get_transformed_batch callers
        self._batch_transforms = transforms.Compose(
            [transforms.Normalize(mean=list(_IMAGENET_MEAN), std=list(_IMAGENET_STD))]
        )
        self._resize_transforms = transforms.Compose(
            [transforms.ToTensor(), transforms.Resize(size=224)]
        )

    def get_transformed_batch(self, images: List[np.ndarray]) -> torch.Tensor:
        images = [self._resize_transforms(im) for im in images]
        return self._batch_transforms(torch.stack(images))

    def _run_batched_tensor(self, batch_cpu: torch.Tensor, expand_gray: bool = False) -> np.ndarray:
        """Run batched ViT inference with inference_mode, autocast, GPU normalize, and OOM backoff.

        Args:
            batch_cpu: Float32 tensor of shape `(N, 1, 224, 224)` (if `expand_gray=True`)
                or `(N, 3, 224, 224)` with values in `[0, 1]`.
        """
        n_total = batch_cpu.shape[0]
        if n_total == 0:
            return np.empty((0, 0), dtype=np.float32)

        model = DINOv2Singleton.get_model()
        device = DINOv2Singleton.get_device()
        amp_dtype = DINOv2Singleton.get_autocast_dtype()
        mean_gpu, std_gpu = DINOv2Singleton.get_norm_tensors()
        non_blocking = device.type == "cuda"

        if non_blocking and not batch_cpu.is_pinned():
            try:
                batch_cpu = batch_cpu.pin_memory()
            except RuntimeError:
                pass

        cur_bs = max(1, min(self.batch_size, n_total))
        outputs: List[np.ndarray] = []
        idx = 0

        with torch.inference_mode():
            while idx < n_total:
                end = min(idx + cur_bs, n_total)
                try:
                    chunk = batch_cpu[idx:end].to(
                        device=device, dtype=torch.float32, non_blocking=non_blocking
                    )
                    if expand_gray:
                        chunk = chunk.expand(-1, 3, -1, -1)
                    chunk = (chunk - mean_gpu) / std_gpu
                    with _autocast_ctx(device, amp_dtype):
                        emb = model(chunk)
                    outputs.append(emb.float().cpu().numpy())
                    idx = end
                except torch.cuda.OutOfMemoryError:
                    if cur_bs == 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    torch.cuda.empty_cache()
                    get_paralogger().warning(
                        "CUDA OOM in %s; retrying with batch_size=%d", self.name, cur_bs
                    )

        return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)

    def extract_features(self, images: List[np.ndarray]) -> np.ndarray:
        """Backward-compatible single/small-list feature extraction (accelerated with inference_mode + autocast)."""
        model = DINOv2Singleton.get_model()
        device = DINOv2Singleton.get_device()
        amp_dtype = DINOv2Singleton.get_autocast_dtype()

        input_image = self.get_transformed_batch(images).to(device, dtype=torch.float32)
        with torch.inference_mode(), _autocast_ctx(device, amp_dtype):
            dino_embeddings = model(input_image)
        return dino_embeddings.float().cpu().numpy()

    def _ensure_float32_channels(self, fov: FOV) -> None:
        for chan_name, chan_image in fov.channels.items():
            if not fov.is_processed_channel(plabel="float32", channel=chan_name):
                img_float32 = (chan_image * np.float32(1.0 / 65535.0)).astype(np.float32)
                fov.add_processed_channel(plabel="float32", channel=chan_name, arr=img_float32)

    def extract_fov_dataframe(self, fov: FOV) -> pd.DataFrame:
        """Extract DINOv2 embeddings for ALL cells × channels in `fov` in batched GPU passes.

        Transfers single-channel float32 crops `(N*C, 1, 224, 224)` (3x less PCIe traffic),
        expands to 3 channels and ImageNet-normalizes on GPU, and constructs the output
        DataFrame directly from contiguous float32 arrays.
        """
        cells = fov.cells
        chan_names = list(fov.channels.keys())
        if len(cells) == 0 or len(chan_names) == 0:
            return pd.DataFrame(columns=["METADATA__OutlineIdx"])

        self._ensure_float32_channels(fov)
        f32_chans = [fov.get_processed_channel(plabel="float32", channel=c) for c in chan_names]

        n_cells = len(cells)
        n_chans = len(chan_names)
        buf = np.empty((n_cells * n_chans, 1, 224, 224), dtype=np.float32)

        pos = 0
        for cell in cells:
            x1, y1, x2, y2 = cell.bbox
            mask = cell.mask
            for chan_img in f32_chans:
                crop = chan_img[y1 : y2 + 1, x1 : x2 + 1] * mask
                buf[pos, 0] = _square_pad_224_gray(crop, size=224)
                pos += 1

        embs = self._run_batched_tensor(torch.from_numpy(buf), expand_gray=True)
        embed_dim = embs.shape[1]
        # Reshape (n_cells, n_chans * embed_dim) matching column order per channel
        embs_2d = embs.reshape(n_cells, n_chans * embed_dim)

        col_names = [
            f"{self.prefix}__{chan_name}_Feature_{i + 1}"
            for chan_name in chan_names
            for i in range(embed_dim)
        ]
        df = pd.DataFrame(embs_2d, columns=col_names)
        df.insert(0, "METADATA__OutlineIdx", [int(c.outline_idx) for c in cells])
        return df

    def analyze_image(self, fov: FOV):
        if fov.is_channels_loaded():
            chan_names = list(fov.channels.keys())
            imgs = [np.stack((fov.channels[c],) * 3, axis=-1) for c in chan_names]
            embs = self.extract_features(imgs)
            for chan_name, img_emb in zip(chan_names, embs):
                for i, val in enumerate(img_emb):
                    fov.add_statistic(
                        f"{self.prefix}__{chan_name}_Chan_Feature_{i + 1}", float(val)
                    )

    def analyze_cell(self, cell: Cell, fov: FOV):
        logger = get_paralogger()
        self._ensure_float32_channels(fov)

        channel_images = []
        for chan_name in fov.channels.keys():
            chan_image = fov.get_processed_channel(plabel="float32", channel=chan_name)
            cell_chan_image = ops.cropped_img(chan_image, cell.bbox) * cell.mask
            chan_stacked = np.stack((cell_chan_image,) * 3, axis=-1)
            centred_cell_image = ops.centre_paste(chan_stacked, chan_stacked, "dynamic")

            if logger.isEnabledFor(logging.DEBUG):
                debug.print_image_statistics(
                    cell_chan_image,
                    f"cell_chan_image - Cell {cell.outline_idx}__{chan_name}",
                    logger,
                )
            channel_images.append(centred_cell_image)

        if channel_images:
            img_embeddings = self.extract_features(channel_images)
            for embeddings, chan_name in zip(img_embeddings, fov.channels.keys()):
                for i, emb in enumerate(embeddings):
                    cell.add_statistic(f"{self.prefix}__{chan_name}_Feature_{i + 1}", float(emb))


class RGBDINOv2FeatureExtractor(DINOV2FeatureExtractor):
    """Merge multi-channel fluorescence into a distinct 5-colour RGB composite
    and extract batched DINOv2 embeddings."""

    name = "RGBDINOv2"
    prefix = "RGBDINO"
    supports_fov_batch = True

    def __init__(self, batch_size: int = 128, legacy_colour_map: bool = False):
        if legacy_colour_map:
            # Preserved solely for regression comparison against stock Paracell v2
            self.chao_lab_colour_dict = {
                "DAPI": RGBColor.BLUE,
                "Cyan": RGBColor.GREEN,
                "FITC": RGBColor.RED,
                "Cy3": RGBColor.RED,
                "Cy5": RGBColor.MAGENTA,
            }
            self.cell_painting_colour_dict = {
                "DNA": RGBColor.BLUE,
                "AGP": RGBColor.GREEN,
                "Mito": RGBColor.RED,
                "ER": RGBColor.RED,
                "RNA": RGBColor.MAGENTA,
            }
        else:
            # Fixed distinct optical-wavelength mapping (eliminates FITC/Cy3 and Mito/ER RED collision)
            self.chao_lab_colour_dict = {
                "DAPI": RGBColor.BLUE,  # (0, 0, 1)
                "Cyan": RGBColor.CYAN,  # (0, 1, 1)
                "FITC": RGBColor.GREEN,  # (0, 1, 0)
                "Cy3": RGBColor.RED,  # (1, 0, 0)
                "Cy5": RGBColor.MAGENTA,  # (1, 0, 1)
            }
            self.cell_painting_colour_dict = {
                "DNA": RGBColor.BLUE,  # (0, 0, 1)
                "ER": RGBColor.CYAN,  # (0, 1, 1)
                "AGP": RGBColor.GREEN,  # (0, 1, 0)
                "Mito": RGBColor.RED,  # (1, 0, 0)
                "RNA": RGBColor.MAGENTA,  # (1, 0, 1)
            }
        super().__init__(batch_size=batch_size)

    def _get_colour_dict(self, fov: FOV) -> Dict[str, RGBColor]:
        return (
            self.chao_lab_colour_dict
            if "DAPI" in fov.channels.keys()
            else self.cell_painting_colour_dict
        )

    def extract_fov_dataframe(self, fov: FOV) -> pd.DataFrame:
        """Build 5-channel RGB composites for all cells in `fov` and run batched GPU inference."""
        logger = get_paralogger()
        cells = fov.cells
        if len(cells) == 0:
            return pd.DataFrame(columns=["METADATA__OutlineIdx"])

        colour_dict = self._get_colour_dict(fov)
        for k in fov.channels.keys():
            if k not in colour_dict:
                logger.warning(
                    "Channel %s not mapped to colour for RGB DINO feature extraction. Skipping.",
                    k,
                )

        self._ensure_float32_channels(fov)
        chan_arrays = []
        chan_weights = []
        for chan_name, col_enum in colour_dict.items():
            if not fov.is_processed_channel(plabel="float32", channel=chan_name):
                logger.warning(
                    "Missing required channel %s for RGB DINO feature extraction. Skipping FOV %s.",
                    chan_name,
                    fov.prefix,
                )
                return pd.DataFrame({"METADATA__OutlineIdx": [int(c.outline_idx) for c in cells]})
            chan_arrays.append(fov.get_processed_channel(plabel="float32", channel=chan_name))
            chan_weights.append(np.asarray(col_enum.value, dtype=np.float32).reshape(1, 1, 3))

        n_cells = len(cells)
        buf = np.empty((n_cells, 3, 224, 224), dtype=np.float32)

        for idx, cell in enumerate(cells):
            x1, y1, x2, y2 = cell.bbox
            mask = cell.mask
            h, w = mask.shape
            comp = np.zeros((h, w, 3), dtype=np.float32)
            for c_img, c_w in zip(chan_arrays, chan_weights):
                cropped = (c_img[y1 : y2 + 1, x1 : x2 + 1] * mask)[:, :, None]
                comp += cropped * c_w
            rgb_u8 = _square_pad_224_rgb(comp, size=224)
            # HWC uint8 [0, 255] -> CHW float32 [0, 1]
            buf[idx] = np.transpose(rgb_u8, (2, 0, 1)).astype(np.float32) * np.float32(1.0 / 255.0)

        embs = self._run_batched_tensor(torch.from_numpy(buf), expand_gray=False)
        embed_dim = embs.shape[1]
        col_names = [f"{self.prefix}__Feature_{i + 1}" for i in range(embed_dim)]
        df = pd.DataFrame(embs, columns=col_names)
        df.insert(0, "METADATA__OutlineIdx", [int(c.outline_idx) for c in cells])
        return df

    def analyze_cell(self, cell: Cell, fov: FOV) -> None:
        logger = get_paralogger()
        colour_dict = self._get_colour_dict(fov)

        for k in fov.channels.keys():
            if k not in colour_dict.keys():
                logger.warning(
                    "Channel %s not mapped to colour for RGB DINO feature extraction. Skipping.",
                    k,
                )
        self._ensure_float32_channels(fov)

        ims = []
        for chan_name in colour_dict.keys():
            if not fov.is_processed_channel(plabel="float32", channel=chan_name):
                logger.warning(
                    "Missing required channel %s for RGB DINO feature extraction. Skipping feature extraction on FOV %s.",
                    chan_name,
                    fov.prefix,
                )
                return
            chan_image = fov.get_processed_channel(plabel="float32", channel=chan_name)
            curr_colour = colour_dict[chan_name]
            cell_chan_image = ops.cropped_img(chan_image, cell.bbox) * cell.mask
            ims.append(ops.colour_image(cell_chan_image, curr_colour.value))

        composite_im = ops.get_composite(ims)
        centred_cell_image = ops.centre_paste(composite_im, composite_im, "dynamic")
        composite_im_uint8 = cv2.normalize(
            centred_cell_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
        ).astype(np.uint8)

        img_embeddings = self.extract_features([composite_im_uint8])[0]
        for i, emb in enumerate(img_embeddings):
            cell.add_statistic(f"{self.prefix}__Feature_{i + 1}", float(emb))
