"""Reusable trainer for brightfield -> Virtual Cell Painting translation models.

Implements dihedral D4-augmented patch sampling, AdamW with cosine learning-rate decay,
exponential moving average (EMA) weights, and ``VirtualCPLoss`` supervision for label-free
brightfield-to-fluorescence prediction (Christiansen et al., 2018; Ounkomol et al., 2018;
Cross-Zamirski et al., 2022).

References
----------

* Cross-Zamirski, J. O., Mouchet, E., Williams, G., Schönlieb, C.-B., Turkki, R., &
  Wang, Y. (2022). Label-free prediction of cell painting from brightfield images.
  *Scientific Reports*, 12, 10001. https://doi.org/10.1038/s41598-022-12914-x
* Christiansen, E. M., Yang, S. J., Ando, D. M., et al. (2018). In silico labeling:
  predicting fluorescent labels in unlabeled images. *Cell*, 173(3), 792-803.e19.
  https://doi.org/10.1016/j.cell.2018.03.040
* Ounkomol, C., Seshamani, S., Maleckar, M. M., Collman, F., & Johnson, G. R. (2018).
  Label-free prediction of three-dimensional fluorescence images from transmitted-light
  microscopy. *Nature Methods*, 15(11), 917-920. https://doi.org/10.1038/s41592-018-0111-2
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from paracell.feature_extraction.dfe import _autocast_ctx, _select_autocast_dtype, _select_device
from paracell.paralog import get_paralogger
from paracell.virtual_staining.losses import VirtualCPLoss, compute_batch_ssim_pearson
from paracell.virtual_staining.models import VirtualCPUNet


@dataclass
class VirtualCPTrainConfig:
    """Hyperparameters for training a ``VirtualCPUNet`` brightfield -> fluorescence translator."""

    output_dir: str
    encoder_name: str = "resnet34"
    in_chans: int = 5
    out_chans: int = 5
    pretrained_encoder: bool = True
    crop_size: int = 256
    batch_size: int = 16
    steps: int = 12000
    lr: float = 3e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.995
    val_every_steps: int = 500
    grad_clip: float = 1.0
    seed: int = 42
    num_workers: int = 0
    checkpoint_name: str = "virtual_cp_best_ema.pt"


class PairedPatchDataset(Dataset):
    """Randomly samples aligned ``(crop_size, crop_size)`` D4-augmented paired crops.

    Args:
        inputs_nchw: ``(N, C_in, H, W)`` uint8 ``[0, 255]`` or float32 ``[0, 1]`` brightfield/DPC array.
        targets_nchw: ``(N, C_out, H, W)`` uint8 ``[0, 255]`` or float32 ``[0, 1]`` fluorescence array.
        crop_size: Square crop edge length.
        augment: Apply random dihedral D4 flips and 90-degree rotations.
        seed: Base random seed.
    """

    def __init__(
        self,
        inputs_nchw: np.ndarray,
        targets_nchw: np.ndarray,
        crop_size: int = 256,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        if len(inputs_nchw) != len(targets_nchw):
            raise ValueError("inputs_nchw and targets_nchw must have matching lengths.")
        if inputs_nchw.shape[-2:] != targets_nchw.shape[-2:]:
            raise ValueError("inputs_nchw and targets_nchw must have matching spatial shapes.")
        self.inputs = inputs_nchw
        self.targets = targets_nchw
        self.crop_size = int(crop_size)
        self.augment = bool(augment)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.inputs)

    @staticmethod
    def _to_f01(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint8:
            return arr.astype(np.float32) * np.float32(1.0 / 255.0)
        return arr.astype(np.float32, copy=False)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.inputs[idx]
        y = self.targets[idx]
        _, h, w = x.shape
        cs = min(self.crop_size, h, w)
        if self.augment and (h > cs or w > cs):
            y0 = int(self._rng.integers(0, h - cs + 1))
            x0 = int(self._rng.integers(0, w - cs + 1))
        else:
            y0 = (h - cs) // 2
            x0 = (w - cs) // 2

        xc = np.array(x[:, y0 : y0 + cs, x0 : x0 + cs], copy=True)
        yc = np.array(y[:, y0 : y0 + cs, x0 : x0 + cs], copy=True)

        if self.augment:
            if self._rng.random() < 0.5:
                xc = xc[:, :, ::-1]
                yc = yc[:, :, ::-1]
            if self._rng.random() < 0.5:
                xc = xc[:, ::-1, :]
                yc = yc[:, ::-1, :]
            k_rot = int(self._rng.integers(0, 4))
            if k_rot > 0:
                xc = np.rot90(xc, k=k_rot, axes=(1, 2))
                yc = np.rot90(yc, k=k_rot, axes=(1, 2))

        return (
            torch.from_numpy(np.ascontiguousarray(self._to_f01(xc))),
            torch.from_numpy(np.ascontiguousarray(self._to_f01(yc))),
        )


def train_virtual_cp(
    train_dataset: Dataset,
    val_dataset: Optional[Dataset],
    config: VirtualCPTrainConfig,
    device: Optional[torch.device] = None,
    progress_callback: Optional[Callable[[int, Dict[str, float]], None]] = None,
) -> Dict[str, Any]:
    """Train a ``VirtualCPUNet`` model with AdamW, cosine LR, EMA weights, and ``VirtualCPLoss``.

    Writes the best EMA checkpoint atomically to ``{output_dir}/{checkpoint_name}`` and a JSON
    training summary to ``{output_dir}/train_summary.json``.
    """
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device if device is not None else _select_device()
    amp_dtype = _select_autocast_dtype(dev)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    model = VirtualCPUNet(
        encoder_name=config.encoder_name,
        in_chans=config.in_chans,
        out_chans=config.out_chans,
        pretrained_encoder=config.pretrained_encoder,
    ).to(dev)
    ema_model = copy.deepcopy(model).eval()
    for p_ema in ema_model.parameters():
        p_ema.requires_grad_(False)

    loss_fn = VirtualCPLoss(channels=config.out_chans).to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    warmup = min(500, max(1, config.steps // 20))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / float(max(config.steps - warmup, 1))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    use_scaler = dev.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_loader = DataLoader(
        train_dataset,
        batch_size=min(config.batch_size, max(1, len(train_dataset))),
        shuffle=True,
        num_workers=config.num_workers,
        drop_last=False,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=min(config.batch_size, max(1, len(val_dataset))),
            shuffle=False,
            num_workers=config.num_workers,
        )
        if val_dataset is not None and len(val_dataset) > 0
        else None
    )

    @torch.inference_mode()
    def _eval_val() -> Tuple[float, float, List[float]]:
        if val_loader is None:
            return float("nan"), float("nan"), []
        ema_model.eval()
        ssims, pears = [], []
        for vx, vy in val_loader:
            vx = vx.to(dev, non_blocking=(dev.type == "cuda"))
            vy = vy.to(dev, non_blocking=(dev.type == "cuda"))
            with _autocast_ctx(dev, amp_dtype):
                vp = ema_model(vx)
            sb, pb = compute_batch_ssim_pearson(vp, vy, loss_fn)
            ssims.append(sb)
            pears.append(pb)
        s_mat = np.concatenate(ssims, axis=0)
        p_mat = np.concatenate(pears, axis=0)
        return float(s_mat.mean()), float(p_mat.mean()), s_mat.mean(axis=0).tolist()

    ckpt_path = out_dir / config.checkpoint_name
    best_val_ssim = -1.0
    best_val_pear = -1.0
    best_step = 0
    last_loss = float("nan")
    train_iter = iter(train_loader)
    logger = get_paralogger()

    def _save_atomic(state: Dict[str, Any]) -> None:
        tmp = ckpt_path.with_suffix(ckpt_path.suffix + f".tmp.{os.getpid()}")
        torch.save(state, str(tmp))
        os.replace(tmp, ckpt_path)

    model.train()
    for step in range(1, config.steps + 1):
        try:
            xb, yb = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            xb, yb = next(train_iter)

        xb = xb.to(dev, non_blocking=(dev.type == "cuda"))
        yb = yb.to(dev, non_blocking=(dev.type == "cuda"))

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(dev, amp_dtype):
            pred = model(xb)
        loss = loss_fn(pred, yb)

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
        scheduler.step()

        with torch.no_grad():
            d_ema = min(config.ema_decay, (1.0 + step) / (10.0 + step))
            for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                p_e.data.mul_(d_ema).add_(p_m.data, alpha=1.0 - d_ema)
            for b_e, b_m in zip(ema_model.buffers(), model.buffers()):
                b_e.data.copy_(b_m.data)

        last_loss = float(loss.item())

        should_val = (step % config.val_every_steps == 0) or (step == config.steps)
        if should_val:
            val_ssim, val_pear, per_ch = _eval_val()
            model.train()
            improved = (val_loader is None) or (val_ssim > best_val_ssim)
            if improved:
                best_val_ssim = val_ssim
                best_val_pear = val_pear
                best_step = step
                _save_atomic(
                    {
                        "model": ema_model.state_dict(),
                        "encoder_name": config.encoder_name,
                        "in_chans": config.in_chans,
                        "out_chans": config.out_chans,
                        "step": step,
                        "val_ssim": val_ssim,
                        "val_pearson": val_pear,
                        "per_channel_ssim": per_ch,
                    }
                )
            logger.info(
                "VirtualCP step %d/%d | loss=%.4f | val_ssim=%.4f | val_pearson=%.4f",
                step,
                config.steps,
                last_loss,
                val_ssim,
                val_pear,
            )
            if progress_callback is not None:
                progress_callback(
                    step,
                    {"loss": last_loss, "val_ssim": val_ssim, "val_pearson": val_pear},
                )

    summary = {
        "checkpoint_path": str(ckpt_path),
        "encoder_name": config.encoder_name,
        "in_chans": config.in_chans,
        "out_chans": config.out_chans,
        "steps": config.steps,
        "best_step": best_step,
        "best_val_ssim": best_val_ssim,
        "best_val_pearson": best_val_pear,
        "final_loss": last_loss,
    }
    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_paired_npz_dataset(
    npz_path: Union[str, Path],
    crop_size: int = 256,
    augment: bool = True,
    seed: int = 42,
) -> PairedPatchDataset:
    """Load paired brightfield/DPC ``inputs`` and fluorescence ``targets`` from an ``.npz`` archive."""
    with np.load(str(npz_path)) as data:
        if "inputs" not in data or "targets" not in data:
            raise KeyError(
                f"Expected 'inputs' and 'targets' arrays in {npz_path}; found {list(data.keys())}"
            )
        return PairedPatchDataset(
            inputs_nchw=np.array(data["inputs"]),
            targets_nchw=np.array(data["targets"]),
            crop_size=crop_size,
            augment=augment,
            seed=seed,
        )


__all__ = [
    "VirtualCPTrainConfig",
    "PairedPatchDataset",
    "train_virtual_cp",
    "load_paired_npz_dataset",
]
