"""CLI commands for training and applying Virtual Cell Painting models."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer

app = typer.Typer(
    name="virtual-stain",
    help="Train or run label-free brightfield -> Virtual Cell Painting translation.",
)


@app.command("train")
def train_cmd(
    train_npz: str = typer.Argument(
        ...,
        help="Path to paired training .npz containing 'inputs' (N,C_in,H,W) and 'targets' (N,C_out,H,W).",
    ),
    output_dir: str = typer.Argument(
        ..., help="Directory to write checkpoints and train_summary.json."
    ),
    val_npz: Optional[str] = typer.Option(
        None, "--val-npz", help="Optional paired validation .npz archive."
    ),
    encoder_name: str = typer.Option("resnet34", "--encoder", help="timm encoder backbone name."),
    in_chans: int = typer.Option(5, "--in-chans", help="Input brightfield/DPC channel count."),
    out_chans: int = typer.Option(5, "--out-chans", help="Output fluorescence stain count."),
    crop_size: int = typer.Option(256, "--crop-size", help="Training square crop size."),
    batch_size: int = typer.Option(16, "--batch-size", help="Minibatch size."),
    steps: int = typer.Option(12000, "--steps", help="Total optimizer steps."),
    lr: float = typer.Option(3e-4, "--lr", help="Peak AdamW learning rate."),
    pretrained_encoder: bool = typer.Option(
        True,
        "--pretrained-encoder/--no-pretrained-encoder",
        help="Initialize encoder from ImageNet weights (disable for offline/scratch runs).",
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
):
    """Train a VirtualCPUNet brightfield -> Virtual Cell Painting model."""
    from paracell.virtual_staining.train import (
        VirtualCPTrainConfig,
        load_paired_npz_dataset,
        train_virtual_cp,
    )

    train_ds = load_paired_npz_dataset(train_npz, crop_size=crop_size, augment=True, seed=seed)
    val_ds = (
        load_paired_npz_dataset(val_npz, crop_size=crop_size, augment=False, seed=seed + 1)
        if val_npz
        else None
    )
    cfg = VirtualCPTrainConfig(
        output_dir=output_dir,
        encoder_name=encoder_name,
        pretrained_encoder=pretrained_encoder,
        in_chans=in_chans,
        out_chans=out_chans,
        crop_size=crop_size,
        batch_size=batch_size,
        steps=steps,
        lr=lr,
        seed=seed,
    )
    summary = train_virtual_cp(train_ds, val_ds, cfg)
    typer.echo(
        f"Saved best EMA checkpoint to {summary['checkpoint_path']} "
        f"(val_ssim={summary['best_val_ssim']:.4f}, val_pearson={summary['best_val_pearson']:.4f})"
    )


@app.command("predict")
def predict_cmd(
    checkpoint: List[str] = typer.Option(
        ...,
        "--checkpoint",
        "-c",
        help="Checkpoint path(s) (.pt/.safetensors); pass multiple to ensemble.",
    ),
    high_z: str = typer.Option(..., "--high-z", help="Path to High-Z brightfield TIFF."),
    brightfield: str = typer.Option(
        ..., "--brightfield", help="Path to in-focus brightfield TIFF."
    ),
    low_z: str = typer.Option(..., "--low-z", help="Path to Low-Z brightfield TIFF."),
    output_dir: str = typer.Option(
        ..., "--output-dir", "-o", help="Directory to write virtual stain TIFFs."
    ),
    prefix: str = typer.Option("fov", "--prefix", help="Output filename prefix."),
    encoder_name: str = typer.Option(
        "resnet34", "--encoder", help="timm encoder backbone matching checkpoint."
    ),
    tile_mode: str = typer.Option(
        "tiled_blend", "--tile-mode", help="quadrant, tiled_blend, or full."
    ),
    work_size: Optional[int] = typer.Option(
        None, "--work-size", help="Optional working square resolution."
    ),
    use_tie_dpc: bool = typer.Option(
        True, "--tie-dpc/--no-tie-dpc", help="Include TIE-DPC channels."
    ),
):
    """Synthesize 5-channel Virtual Cell Painting TIFFs from a brightfield Z-triplet."""
    import cv2

    from paracell.paradata import FOV
    from paracell.virtual_staining.inference import VirtualCPTranslator

    fov = FOV(prefix=prefix)
    for name, path in (("HighZBF", high_z), ("Brightfield", brightfield), ("LowZBF", low_z)):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise typer.BadParameter(f"Failed to read brightfield image: {path}")
        fov.channels[name] = img

    translator = VirtualCPTranslator(
        checkpoint_path=checkpoint,
        encoder_name=encoder_name,
        use_tie_dpc=use_tie_dpc,
        tile_mode=tile_mode,  # type: ignore[arg-type]
        work_size=work_size,
    )
    try:
        written = translator.translate_fov(
            fov,
            channel_strategy="replace",
            save_dir=Path(output_dir),
        )
    finally:
        translator.deallocate_model()

    typer.echo(
        f"Wrote {len(written)} virtual channels ({', '.join(written.keys())}) to {output_dir}"
    )
