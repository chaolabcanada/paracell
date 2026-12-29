"""Convenience top-level alias for `paracell queue list` (`paracell jobs`)."""

from __future__ import annotations

import json
from typing import Optional

import typer

cmd_name = "jobs"


def export_cmd(
    status: Optional[str] = typer.Option(
        None,
        "--status",
        "-s",
        help="Filter by status: queued, running, completed, failed, cancelled.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Print queue as JSON."),
    queue_dir: Optional[str] = typer.Option(
        None, "--queue-dir", help="Override queue state directory."
    ),
):
    """Show the status of local Paracell jobs (alias for `paracell queue list`)."""
    from paracell.cli.commands.queue import render_jobs_table
    from paracell.queue import JobQueue

    if status is not None and status not in (
        "queued",
        "running",
        "completed",
        "failed",
        "cancelled",
    ):
        typer.secho(f"Invalid status: {status!r}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    q = JobQueue(queue_dir=queue_dir)
    jobs = q.list_jobs(status=status)  # type: ignore[arg-type]
    if json_output:
        typer.echo(json.dumps([j.to_dict() for j in jobs], indent=2))
        return
    render_jobs_table(jobs)
