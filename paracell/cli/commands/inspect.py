"""Read-only dataset inspection command (`paracell inspect`)."""

from __future__ import annotations

import json
from typing import Optional

import typer

cmd_name = "inspect"


def export_cmd(
    image_dir: str = typer.Argument(
        ".",
        help="Directory of microscopy images to inspect.",
    ),
    channels: Optional[str] = typer.Option(
        None,
        "--channels",
        "-c",
        help="Optional comma-separated channel names to map detected channel tokens.",
    ),
    no_recursive: bool = typer.Option(
        False,
        "--no-recursive",
        help="Only scan top-level files in the directory.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print detected metadata as JSON.",
    ),
):
    """Auto-detect microscopy image layout, wells, FOVs, and channels in a directory."""
    from paracell.cli.prompts import render_dataset_summary
    from paracell.discovery import inspect_image_dir, probe_environment

    chan_list = [c.strip() for c in channels.split(",") if c.strip()] if channels else None

    try:
        ds = inspect_image_dir(image_dir, recursive=not no_recursive, channels=chan_list)
    except (FileNotFoundError, ValueError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    env = probe_environment()
    if json_output:
        payload = ds.to_summary_dict()
        payload["environment"] = env.to_dict()
        typer.echo(json.dumps(payload, indent=2))
        return

    render_dataset_summary(ds, env=env)
