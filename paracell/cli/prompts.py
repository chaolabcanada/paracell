"""Interactive prompt helpers (questionary with rich.prompt fallback) and CLI renderers."""

from __future__ import annotations

import sys
from typing import List, Optional, Sequence, Tuple

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from paracell.config import AnalysisPipelineConfig
from paracell.discovery import DetectedDataset, EnvironmentInfo

console = Console()


def _can_use_questionary(plain: bool = False) -> bool:
    if plain or not sys.stdin.isatty():
        return False
    try:
        import questionary  # noqa: F401

        return True
    except ImportError:
        return False


def ask_text(message: str, default: str = "", *, plain: bool = False) -> str:
    if _can_use_questionary(plain):
        import questionary

        ans = questionary.text(message, default=default).ask()
        if ans is None:
            raise KeyboardInterrupt
        return ans.strip()

    from rich.prompt import Prompt

    return Prompt.ask(message, default=default).strip()


def ask_confirm(message: str, default: bool = True, *, plain: bool = False) -> bool:
    if _can_use_questionary(plain):
        import questionary

        ans = questionary.confirm(message, default=default).ask()
        if ans is None:
            raise KeyboardInterrupt
        return bool(ans)

    from rich.prompt import Confirm

    return bool(Confirm.ask(message, default=default))


def ask_select(
    message: str,
    choices: Sequence[Tuple[str, str]],
    default: Optional[str] = None,
    *,
    plain: bool = False,
) -> str:
    """Ask the user to pick one value from ``[(label, value), ...]``."""
    if _can_use_questionary(plain):
        import questionary

        q_choices = [questionary.Choice(title=label, value=val) for label, val in choices]
        ans = questionary.select(message, choices=q_choices, default=default).ask()
        if ans is None:
            raise KeyboardInterrupt
        return str(ans)

    from rich.prompt import Prompt

    console.print(f"\n[bold]{message}[/bold]")
    default_idx = 1
    for i, (label, val) in enumerate(choices, start=1):
        if val == default:
            default_idx = i
        console.print(f"  [{i}] {label}")
    valid = [str(i) for i in range(1, len(choices) + 1)]
    picked = Prompt.ask("Select option", choices=valid, default=str(default_idx))
    return choices[int(picked) - 1][1]


def ask_checkbox(
    message: str,
    choices: Sequence[Tuple[str, str, bool]],
    *,
    plain: bool = False,
) -> List[str]:
    """Ask the user to pick one or more values from ``[(label, value, checked), ...]``."""
    if _can_use_questionary(plain):
        import questionary

        q_choices = [
            questionary.Choice(title=label, value=val, checked=checked)
            for label, val, checked in choices
        ]
        ans = questionary.checkbox(message, choices=q_choices).ask()
        if ans is None:
            raise KeyboardInterrupt
        return [str(v) for v in ans]

    from rich.prompt import Prompt

    console.print(f"\n[bold]{message}[/bold]")
    defaults: List[str] = []
    for i, (label, _val, checked) in enumerate(choices, start=1):
        mark = "*" if checked else " "
        if checked:
            defaults.append(str(i))
        console.print(f"  [{i}] ({mark}) {label}")
    raw = Prompt.ask(
        "Enter comma-separated numbers",
        default=",".join(defaults) if defaults else "1",
    )
    selected: List[str] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if tok.isdigit():
            idx = int(tok) - 1
            if 0 <= idx < len(choices):
                selected.append(choices[idx][1])
    return selected or [val for _, val, checked in choices if checked]


def render_dataset_summary(
    ds: DetectedDataset, env: Optional[EnvironmentInfo] = None, target: Console = console
) -> None:
    """Display a compact Rich summary of a detected image directory."""
    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value")

    table.add_row("Directory", ds.root_dir)
    table.add_row("Detected format", f"{ds.format} (plate_type={ds.plate_type})")
    table.add_row(
        "Plate / Wells / FOVs",
        f"{ds.plate_name}  |  {ds.n_wells} wells  |  {ds.n_fovs} FOVs ({ds.n_files} files)",
    )
    table.add_row("Channels", ", ".join(ds.channels))
    if ds.raw_channel_tokens and ds.raw_channel_tokens != ds.channels:
        table.add_row("Raw channel tokens", ", ".join(ds.raw_channel_tokens))
    if ds.image_shape:
        shape_str = "x".join(str(x) for x in ds.image_shape)
        table.add_row("Sample image", f"{shape_str} ({ds.image_dtype or 'unknown'})")
    if ds.suggested_seg_channels:
        table.add_row("Suggested seg channels", ", ".join(ds.suggested_seg_channels))
    if ds.has_brightfield_triplet:
        table.add_row("Brightfield Z-triplet", "Detected (eligible for Virtual Cell Painting)")

    if env is not None:
        if env.cuda_available and env.gpu_names:
            hw = f"CUDA ({len(env.gpu_names)}x {env.gpu_names[0]}), {env.cpu_count} CPUs"
        elif env.mps_available:
            hw = f"Apple MPS, {env.cpu_count} CPUs"
        else:
            hw = f"CPU only ({env.cpu_count} CPUs)"
        installed = [k for k, ok in env.extras.items() if ok]
        table.add_row("Hardware", hw)
        table.add_row("Extras installed", ", ".join(installed) if installed else "core only")

    target.print(Panel(table, title="Paracell Dataset Inspection", border_style="red"))

    if ds.sample_fovs:
        sample_tbl = Table(title="Sample FOV Mapping (first 3)", show_lines=False)
        sample_tbl.add_column("Well", style="cyan", no_wrap=True)
        sample_tbl.add_column("FOV Prefix")
        sample_tbl.add_column("Channels -> Files")
        for well, prefix, ch_map in ds.sample_fovs:
            pairs = ", ".join(f"{k}: {v}" for k, v in list(ch_map.items())[:5])
            if len(ch_map) > 5:
                pairs += f", ... (+{len(ch_map) - 5})"
            sample_tbl.add_row(well, prefix, pairs)
        target.print(sample_tbl)

    for w in ds.warnings:
        target.print(f"[yellow]Warning:[/yellow] {w}")


def render_plan_summary(config: AnalysisPipelineConfig, target: Console = console) -> None:
    """Display the resolved execution plan before launching a run."""
    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_column("Setting", style="cyan", no_wrap=True)
    table.add_column("Value")

    table.add_row("Plate", f"{config.plate_name} ({config.plate_type})")
    table.add_row("Images", config.image_dir)
    table.add_row("Output", config.output_dir)
    table.add_row("Channels", ", ".join(config.channels or []))
    table.add_row("Embedding mode", config.embedding_mode)
    table.add_row("Save mode", config.save_analysis_mode)
    if config.embedding_mode != "fov":
        seg = config.segmentation_config
        table.add_row("Segmentation", f"{seg.seg_backend} ({', '.join(seg.channels)})")
    if config.virtual_staining_config and config.virtual_staining_config.enabled:
        vs = config.virtual_staining_config
        src = (
            vs.checkpoint_path
            or f"hf://{vs.hf_repo_id}/{vs.hf_filename or 'virtual_cp_resnet34.safetensors'}"
        )
        table.add_row("Virtual staining", f"enabled ({src}, tile_mode={vs.tile_mode})")
    analyses_names = [
        a if isinstance(a, str) else getattr(a, "name", str(a)) for a in (config.analyses or [])
    ]
    table.add_row("Analyses", ", ".join(analyses_names))
    if config.num_shards > 1:
        table.add_row("Shard", f"{config.shard_idx} / {config.num_shards}")

    target.print(Panel(table, title="Paracell Execution Plan", border_style="green"))
