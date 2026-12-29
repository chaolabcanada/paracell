"""Zero-config directory runner (`paracell run`)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer

cmd_name = "run"


def export_cmd(
    target: str = typer.Argument(
        ".",
        help="Directory of microscopy images (or path to an existing YAML config).",
    ),
    config: Optional[str] = typer.Option(
        None,
        "--config",
        help="Explicit YAML config file to use instead of auto-detection.",
    ),
    output_dir: Optional[str] = typer.Option(
        None,
        "--out",
        "-o",
        help="Output directory (default: <image_dir>/paracell_output).",
    ),
    preset: Optional[str] = typer.Option(
        None,
        "--preset",
        "-p",
        help="Workflow preset: classical, v3, fov, or virtual_cp.",
    ),
    channels: Optional[str] = typer.Option(
        None,
        "--channels",
        "-c",
        help="Comma-separated channel names overriding detected order.",
    ),
    backbone: Optional[str] = typer.Option(
        None,
        "--backbone",
        help="Vision backbone name (e.g. OpenPhenom, DINOv3-ViT-L, DINOv3-ViT-H+).",
    ),
    mode: Optional[str] = typer.Option(
        None,
        "--mode",
        help="Embedding granularity: single_cell, fov, or both.",
    ),
    seg_backend: Optional[str] = typer.Option(
        None,
        "--seg-backend",
        help="Segmentation backend: cellpose3 or cellpose_sam.",
    ),
    shard_idx: Optional[int] = typer.Option(
        None,
        "--shard-idx",
        help="0-based shard index for multi-GPU runs.",
    ),
    num_shards: Optional[int] = typer.Option(
        None,
        "--num-shards",
        help="Total number of shards for multi-GPU runs.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Recompute all FOVs instead of resuming completed checkpoints.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Inspect and print the resolved execution plan without running.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip interactive confirmation before running.",
    ),
):
    """Run Paracell directly on any directory of microscopy images with auto-detection."""
    from paracell.cli.prompts import (
        ask_confirm,
        console,
        render_dataset_summary,
        render_plan_summary,
    )
    from paracell.config import load_analysis_config
    from paracell.discovery import (
        PresetName,
        build_preset_config,
        inspect_image_dir,
        probe_environment,
        save_analysis_config_yaml,
    )
    from paracell.utils.sharding import validate_shard

    target_path = Path(target).expanduser().resolve()
    cfg_path: Optional[Path] = Path(config).expanduser().resolve() if config else None

    if (
        cfg_path is None
        and target_path.is_file()
        and target_path.suffix.lower() in (".yaml", ".yml")
    ):
        cfg_path = target_path
    elif cfg_path is None and target_path.is_dir() and preset is None and channels is None:
        local_cfg = target_path / "paracell.yaml"
        if local_cfg.is_file():
            cfg_path = local_cfg

    if cfg_path is not None:
        if not cfg_path.is_file():
            typer.secho(f"Config file not found: {cfg_path}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
        cfg = load_analysis_config(str(cfg_path))
        if output_dir:
            cfg.output_dir = str(Path(output_dir).expanduser().resolve())
        if overwrite:
            cfg.save_analysis_mode = "overwrite"
    else:
        chan_list = [c.strip() for c in channels.split(",") if c.strip()] if channels else None
        try:
            ds = inspect_image_dir(target_path, channels=chan_list)
        except (FileNotFoundError, ValueError) as exc:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc

        env = probe_environment()
        render_dataset_summary(ds, env=env)

        if preset is not None and preset not in ("classical", "v3", "fov", "virtual_cp"):
            typer.secho(
                f"Invalid preset {preset!r}. Choose from: classical, v3, fov, virtual_cp.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)
        if mode is not None and mode not in ("single_cell", "fov", "both"):
            typer.secho(
                f"Invalid mode {mode!r}. Choose from: single_cell, fov, both.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)

        chosen_preset: PresetName = (
            preset  # type: ignore[assignment]
            or (
                "virtual_cp"
                if ds.has_brightfield_triplet
                else ("v3" if env.extras.get("v3") else "classical")
            )
        )
        out_str = output_dir or str(Path(ds.root_dir) / "paracell_output")
        cfg = build_preset_config(
            ds,
            output_dir=out_str,
            preset=chosen_preset,
            channels=chan_list,
            seg_backend=seg_backend,
            backbone=backbone,
            embedding_mode=mode,  # type: ignore[arg-type]
            save_analysis_mode="overwrite" if overwrite else "resume",
            env=env,
        )

    if shard_idx is not None:
        cfg.shard_idx = shard_idx
    if num_shards is not None:
        cfg.num_shards = num_shards
    if shard_idx is not None or num_shards is not None:
        try:
            validate_shard(int(cfg.shard_idx), int(cfg.num_shards))
        except ValueError as exc:
            typer.secho(f"Invalid sharding options: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc

    render_plan_summary(cfg)

    if dry_run:
        console.print("[cyan]Dry run complete; no files were written.[/cyan]")
        return

    if not yes and sys.stdin.isatty():
        try:
            if not ask_confirm("Proceed with this run?", default=True):
                console.print("Cancelled.")
                raise typer.Exit(code=0)
        except KeyboardInterrupt:
            console.print("\nCancelled.")
            raise typer.Exit(code=130)

    resolved_yaml = save_analysis_config_yaml(cfg, Path(cfg.output_dir) / "paracell.yaml")
    console.print(f"Saved resolved config to {resolved_yaml}")

    from paracell.pipeline import run_analysis

    run_analysis(cfg)
