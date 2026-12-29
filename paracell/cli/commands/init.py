"""Interactive configuration wizard (`paracell init`)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer

cmd_name = "init"

_ALL_CLASSICAL = [
    "Basic Shape Analysis",
    "Intensity Analysis",
    "Texture Analysis",
    "Colocalization Analysis",
    "Object Analysis",
    "Compartment Analysis",
]

_BACKBONES = [
    ("OpenPhenom (384-D microscopy MAE)", "OpenPhenom"),
    ("OpenPhenom (Channelwise, 1,920-D)", "OpenPhenom (Channelwise)"),
    ("DINOv3-ViT-L (1,024-D/ch)", "DINOv3-ViT-L"),
    ("DINOv3-ViT-H+ (1,280-D/ch)", "DINOv3-ViT-H+"),
    ("DINOv2-Reg4-ViT-L", "DINOv2-Reg4-ViT-L"),
    ("None (classical only)", ""),
]


def export_cmd(
    image_dir: str = typer.Argument(
        ".",
        help="Directory of microscopy images to configure.",
    ),
    config_out: Optional[str] = typer.Option(
        None,
        "--config-out",
        "-o",
        help="Output YAML config path (default: <image_dir>/paracell.yaml).",
    ),
    output_dir: Optional[str] = typer.Option(
        None,
        "--output-dir",
        help="Directory where analysis outputs will be written.",
    ),
    preset: Optional[str] = typer.Option(
        None,
        "--preset",
        "-p",
        help="Preset workflow: classical, v3, fov, or virtual_cp.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Accept auto-detected defaults without interactive prompts.",
    ),
    run_now: bool = typer.Option(
        False,
        "--run",
        help="Immediately launch analysis after writing the config.",
    ),
    plain: bool = typer.Option(
        False,
        "--plain",
        help="Use plain numbered prompts instead of questionary arrow-key menus.",
    ),
):
    """Launch an interactive wizard to inspect images and generate a paracell.yaml config."""
    from paracell.cli.prompts import (
        ask_checkbox,
        ask_confirm,
        ask_select,
        ask_text,
        console,
        render_dataset_summary,
        render_plan_summary,
    )
    from paracell.discovery import (
        PresetName,
        build_preset_config,
        inspect_image_dir,
        probe_environment,
        save_analysis_config_yaml,
    )

    try:
        ds = inspect_image_dir(image_dir)
    except (FileNotFoundError, ValueError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    env = probe_environment()
    render_dataset_summary(ds, env=env)

    default_out_dir = output_dir or str(Path(ds.root_dir) / "paracell_output")
    default_cfg_path = config_out or str(Path(ds.root_dir) / "paracell.yaml")

    if preset is not None and preset not in ("classical", "v3", "fov", "virtual_cp"):
        typer.secho(
            f"Invalid preset {preset!r}. Choose from: classical, v3, fov, virtual_cp.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    if yes:
        chosen_preset: PresetName = (
            preset  # type: ignore[assignment]
            or (
                "virtual_cp"
                if ds.has_brightfield_triplet
                else ("v3" if env.extras.get("v3") else "classical")
            )
        )
        cfg = build_preset_config(ds, output_dir=default_out_dir, preset=chosen_preset, env=env)
        saved = save_analysis_config_yaml(cfg, default_cfg_path)
        render_plan_summary(cfg)
        console.print(f"[green]Saved config:[/green] {saved}")
        if run_now:
            from paracell.pipeline import run_analysis

            run_analysis(cfg)
        return

    try:
        plate_name = ask_text("Plate name", default=ds.plate_name, plain=plain) or ds.plate_name
        out_dir_str = ask_text("Output directory", default=default_out_dir, plain=plain)

        ch_raw = ask_text(
            "Channel names (comma-separated, in order)",
            default=", ".join(ds.channels),
            plain=plain,
        )
        channels = [c.strip() for c in ch_raw.split(",") if c.strip()] or list(ds.channels)

        preset_choices = [
            ("Classical profiling (Cellpose + 956 classical features)", "classical"),
            ("Paracell v3 (Cellpose + Classical + Vision Foundation Model)", "v3"),
            ("Fast FOV-only (segmentation-free foundation embeddings)", "fov"),
        ]
        if ds.has_brightfield_triplet:
            preset_choices.append(
                (
                    "Label-free Virtual Cell Painting (Brightfield -> 5-ch CP via HF weights)",
                    "virtual_cp",
                )
            )
        preset_choices.append(("Custom (choose analyses & backend manually)", "custom"))

        default_preset = preset or (
            "virtual_cp"
            if ds.has_brightfield_triplet
            else ("v3" if env.extras.get("v3") else "classical")
        )
        picked = ask_select(
            "Select workflow preset",
            preset_choices,
            default=default_preset,
            plain=plain,
        )

        chosen_backbone: Optional[str] = None
        chosen_seg_backend: Optional[str] = None
        chosen_mode = None
        custom_analyses: Optional[List[str]] = None
        vs_ckpt: Optional[str] = None

        if picked in ("v3", "fov", "virtual_cp"):
            default_bb = "DINOv3-ViT-L" if picked == "fov" else "OpenPhenom"
            bb = ask_select(
                "Select vision foundation backbone",
                _BACKBONES[:-1],
                default=default_bb,
                plain=plain,
            )
            chosen_backbone = bb or None

        if picked == "virtual_cp":
            use_hf = ask_confirm(
                "Download pretrained U2OS weights from Hugging Face (nguyenldavid/paracell-virtual-cp)?",
                default=True,
                plain=plain,
            )
            if not use_hf:
                vs_ckpt = ask_text(
                    "Local Virtual CP checkpoint path (.safetensors / .pt)", plain=plain
                )

        if picked == "custom":
            chosen_mode = ask_select(
                "Embedding granularity",
                [
                    ("Single-cell (segmented cells)", "single_cell"),
                    ("FOV-only (segmentation-free)", "fov"),
                    ("Both (single-cell + FOV multiscale)", "both"),
                ],
                default="single_cell",
                plain=plain,
            )
            chosen_seg_backend = ask_select(
                "Segmentation backend",
                [
                    ("Cellpose 3 (cyto3)", "cellpose3"),
                    ("Cellpose-SAM v4 (cpsam)", "cellpose_sam"),
                ],
                default="cellpose_sam" if (env.cellpose_major or 3) >= 4 else "cellpose3",
                plain=plain,
            )
            picked_classical = ask_checkbox(
                "Select classical feature modules",
                [(name, name, True) for name in _ALL_CLASSICAL],
                plain=plain,
            )
            bb = ask_select(
                "Select deep vision backbone", _BACKBONES, default="OpenPhenom", plain=plain
            )
            custom_analyses = list(picked_classical) + ([bb] if bb else [])
            base_preset: PresetName = "classical"
        else:
            base_preset = picked  # type: ignore[assignment]

        cfg_path_str = ask_text("Save config file to", default=default_cfg_path, plain=plain)

        cfg = build_preset_config(
            ds,
            output_dir=out_dir_str,
            preset=base_preset,
            plate_name=plate_name,
            channels=channels,
            seg_backend=chosen_seg_backend,
            backbone=chosen_backbone,
            embedding_mode=chosen_mode,  # type: ignore[arg-type]
            virtual_cp_checkpoint=vs_ckpt,
            env=env,
        )
        if custom_analyses is not None:
            cfg.analyses = custom_analyses

        saved = save_analysis_config_yaml(cfg, cfg_path_str)
        render_plan_summary(cfg)
        console.print(f"[green]Saved config:[/green] {saved}")

        should_run = run_now or ask_confirm("Run analysis now?", default=False, plain=plain)
        if should_run:
            from paracell.pipeline import run_analysis

            run_analysis(cfg)
        else:
            console.print(f"Run later with: [bold]paracell analyze {saved}[/bold]")
    except KeyboardInterrupt:
        console.print("\nCancelled.")
        raise typer.Exit(code=130)
