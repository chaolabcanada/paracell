"""Multi-plate local job queue and Slurm export CLI (`paracell queue`)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table

from paracell.queue import (
    JobQueue,
    JobRecord,
    expand_targets,
    generate_slurm_script,
    run_queue,
)

app = typer.Typer(
    name="queue",
    help="Queue, run, monitor, and export multi-plate Paracell jobs.",
)

console = Console()

_STATUS_STYLES = {
    "queued": "cyan",
    "running": "yellow",
    "completed": "green",
    "failed": "red",
    "cancelled": "dim",
}


def _fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    total = int(seconds)
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h{mins:02d}m{secs:02d}s"
    if mins > 0:
        return f"{mins}m{secs:02d}s"
    return f"{secs}s"


def render_jobs_table(jobs: List[JobRecord], target: Console = console) -> None:
    if not jobs:
        target.print("[dim]No jobs in queue.[/dim]")
        return

    tbl = Table(title=f"Paracell Job Queue ({len(jobs)} job{'s' if len(jobs) != 1 else ''})")
    tbl.add_column("ID", style="bold", justify="right", no_wrap=True)
    tbl.add_column("Name", no_wrap=True)
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("GPU", no_wrap=True)
    tbl.add_column("FOVs", justify="right", no_wrap=True)
    tbl.add_column("Duration", justify="right", no_wrap=True)
    tbl.add_column("Target")

    for j in jobs:
        style = _STATUS_STYLES.get(j.status, "white")
        status_cell = f"[{style}]{j.status}[/{style}]"
        gpu_cell = j.gpu_id if j.gpu_id is not None else "-"
        if j.fovs_total is not None:
            fov_cell = f"{j.fovs_done}/{j.fovs_total}"
        elif j.fovs_done > 0:
            fov_cell = str(j.fovs_done)
        else:
            fov_cell = "-"
        tbl.add_row(
            str(j.id),
            j.name,
            status_cell,
            gpu_cell,
            fov_cell,
            _fmt_duration(j.duration_seconds),
            j.target,
        )

    target.print(tbl)


@app.command("add")
def queue_add(
    targets: List[str] = typer.Argument(
        ...,
        help="One or more image directories, YAML configs, or glob patterns.",
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", "-p", help="Workflow preset: classical, v3, fov, or virtual_cp."
    ),
    backbone: Optional[str] = typer.Option(
        None, "--backbone", help="Vision foundation backbone name."
    ),
    mode: Optional[str] = typer.Option(
        None, "--mode", help="Embedding mode: single_cell, fov, or both."
    ),
    channels: Optional[str] = typer.Option(
        None, "--channels", "-c", help="Comma-separated channel names."
    ),
    out_root: Optional[str] = typer.Option(
        None,
        "--out-root",
        "-o",
        help="Base output directory (each plate gets <out-root>/<plate_name>).",
    ),
    shards: int = typer.Option(
        1, "--shards", help="Split each target into N deterministic shard jobs."
    ),
    name: Optional[str] = typer.Option(
        None, "--name", help="Custom job name (only when adding a single target)."
    ),
    queue_dir: Optional[str] = typer.Option(
        None, "--queue-dir", help="Override queue state directory."
    ),
):
    """Add one or more plates or YAML configs to the local job queue."""
    if shards < 1:
        typer.secho("--shards must be >= 1.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    paths = expand_targets(targets)
    if not paths:
        typer.secho("No matching files or directories found.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    q = JobQueue(queue_dir=queue_dir)
    added: List[JobRecord] = []
    for p in paths:
        out_dir = str(Path(out_root).expanduser().resolve() / p.stem) if out_root else None
        for s_idx in range(shards):
            try:
                rec = q.enqueue(
                    p,
                    name=name if len(paths) == 1 and shards == 1 else None,
                    output_dir=out_dir,
                    preset=preset,
                    backbone=backbone,
                    mode=mode,
                    channels=channels,
                    shard_idx=s_idx,
                    num_shards=shards,
                )
            except (FileNotFoundError, ValueError) as exc:
                typer.secho(f"Error adding {p}: {exc}", fg=typer.colors.RED, err=True)
                raise typer.Exit(code=1) from exc
            added.append(rec)

    console.print(f"[green]Enqueued {len(added)} job(s).[/green]")
    render_jobs_table(added)


@app.command("list")
def queue_list(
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
    """List jobs in the local queue."""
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


@app.command("start")
def queue_start(
    gpus: Optional[str] = typer.Option(
        None,
        "--gpus",
        help="Comma-separated CUDA GPU IDs to run in parallel (e.g. '0,1,2,3').",
    ),
    workers: int = typer.Option(
        1,
        "--workers",
        "-w",
        help="Parallel worker count when --gpus is not specified.",
    ),
    stop_on_error: bool = typer.Option(
        False,
        "--stop-on-error",
        help="Stop launching new jobs if any job fails.",
    ),
    queue_dir: Optional[str] = typer.Option(
        None, "--queue-dir", help="Override queue state directory."
    ),
):
    """Execute queued jobs locally across GPUs or CPU workers."""
    q = JobQueue(queue_dir=queue_dir)
    pending = q.list_jobs(status="queued", probe_progress=False)
    if not pending:
        console.print("[dim]No queued jobs to run.[/dim]")
        return

    gpu_list = [g.strip() for g in gpus.split(",") if g.strip()] if gpus else None
    slot_desc = f"GPUs {','.join(gpu_list)}" if gpu_list else f"{workers} worker(s)"
    console.print(f"Starting {len(pending)} queued job(s) on {slot_desc}...")

    def _on_event(event: str, job: JobRecord) -> None:
        gpu_tag = f" [GPU {job.gpu_id}]" if job.gpu_id is not None else ""
        if event == "started":
            console.print(f"[yellow]->[/yellow] Job #{job.id} ({job.name}){gpu_tag} started")
        elif event == "completed":
            console.print(
                f"[green]OK[/green] Job #{job.id} ({job.name}){gpu_tag} completed "
                f"({_fmt_duration(job.duration_seconds)})"
            )
        elif event == "failed":
            console.print(
                f"[red]FAILED[/red] Job #{job.id} ({job.name}){gpu_tag} "
                f"(exit={job.returncode}; log: {job.log_path})"
            )
        elif event == "cancelled":
            console.print(f"[dim]CANCELLED[/dim] Job #{job.id} ({job.name})")

    counts = run_queue(
        q,
        gpus=gpu_list,
        max_workers=workers,
        stop_on_error=stop_on_error,
        on_event=_on_event,
    )
    console.print(
        f"Queue finished: {counts['completed']} completed, "
        f"{counts['failed']} failed, {counts['cancelled']} cancelled."
    )
    if counts["failed"] > 0:
        raise typer.Exit(code=1)


@app.command("logs")
def queue_logs(
    job_id: int = typer.Argument(..., help="Numeric job ID."),
    lines: int = typer.Option(50, "--lines", "-n", help="Number of trailing lines to show."),
    follow: bool = typer.Option(
        False, "--follow", "-f", help="Stream new log lines until job ends."
    ),
    queue_dir: Optional[str] = typer.Option(
        None, "--queue-dir", help="Override queue state directory."
    ),
):
    """Display stdout/stderr logs for a queued or finished job."""
    q = JobQueue(queue_dir=queue_dir)
    job = q.get_job(job_id, probe_progress=False)
    if job is None:
        typer.secho(f"Job #{job_id} not found.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    if not job.log_path or not Path(job.log_path).is_file():
        console.print(f"[dim]No log output yet for job #{job_id} (status: {job.status}).[/dim]")
        return

    log_file = Path(job.log_path)
    content = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in content[-max(1, lines) :]:
        typer.echo(line)

    if not follow:
        return

    offset = log_file.stat().st_size
    try:
        while True:
            cur = q.get_job(job_id, probe_progress=False)
            with open(log_file, "r", encoding="utf-8", errors="replace") as fh:
                fh.seek(offset)
                chunk = fh.read()
                if chunk:
                    typer.echo(chunk, nl=False)
                    offset = fh.tell()
            if cur is None or cur.status != "running":
                break
            time.sleep(0.3)
    except KeyboardInterrupt:
        pass


@app.command("retry")
def queue_retry(
    job_id: Optional[int] = typer.Argument(None, help="Job ID to re-queue."),
    all_failed: bool = typer.Option(
        False, "--all-failed", help="Re-queue all failed and cancelled jobs."
    ),
    queue_dir: Optional[str] = typer.Option(
        None, "--queue-dir", help="Override queue state directory."
    ),
):
    """Re-queue a failed/cancelled job (or all failed jobs)."""
    q = JobQueue(queue_dir=queue_dir)
    try:
        retried = q.retry_jobs(job_id=job_id, all_failed=all_failed)
    except (KeyError, ValueError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    if not retried:
        console.print("[dim]No matching jobs to retry.[/dim]")
        return
    console.print(f"[green]Re-queued {len(retried)} job(s).[/green]")
    render_jobs_table(retried)


@app.command("cancel")
def queue_cancel(
    job_id: int = typer.Argument(..., help="Job ID to cancel."),
    queue_dir: Optional[str] = typer.Option(
        None, "--queue-dir", help="Override queue state directory."
    ),
):
    """Cancel a queued or running job."""
    q = JobQueue(queue_dir=queue_dir)
    try:
        job = q.cancel_job(job_id)
    except KeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    console.print(f"Job #{job.id} ({job.name}) status: {job.status}")


@app.command("clear")
def queue_clear(
    all_jobs: bool = typer.Option(
        False, "--all", help="Remove all non-running jobs (including queued and failed)."
    ),
    queue_dir: Optional[str] = typer.Option(
        None, "--queue-dir", help="Override queue state directory."
    ),
):
    """Remove completed and cancelled jobs from the queue history."""
    q = JobQueue(queue_dir=queue_dir)
    removed = q.clear_jobs(include_all=all_jobs)
    console.print(f"Removed {removed} job(s) from queue.")


@app.command("slurm")
def queue_slurm(
    out: str = typer.Option(
        "paracell_queue.sbatch",
        "--out",
        "-o",
        help="Destination path for the generated Slurm array script.",
    ),
    partition: str = typer.Option("gpu", "--partition", help="Slurm partition name."),
    gpus_per_task: int = typer.Option(1, "--gpus-per-task", help="GPUs per array task."),
    cpus: int = typer.Option(8, "--cpus", help="CPUs per array task."),
    mem: str = typer.Option("32G", "--mem", help="Memory request per task."),
    time_limit: str = typer.Option("12:00:00", "--time", help="Wall-time limit per task."),
    job_name: str = typer.Option("paracell-queue", "--job-name", help="Slurm job name."),
    account: Optional[str] = typer.Option(None, "--account", help="Optional Slurm account."),
    conda_env: Optional[str] = typer.Option(
        None, "--conda-env", help="Optional conda environment name to activate."
    ),
    include_failed: bool = typer.Option(
        False, "--include-failed", help="Include failed jobs alongside queued jobs."
    ),
    queue_dir: Optional[str] = typer.Option(
        None, "--queue-dir", help="Override queue state directory."
    ),
):
    """Export queued jobs into a Slurm job-array (.sbatch) script."""
    q = JobQueue(queue_dir=queue_dir)
    jobs = q.list_jobs(status="queued", probe_progress=False)
    if include_failed:
        jobs.extend(q.list_jobs(status="failed", probe_progress=False))
    if not jobs:
        typer.secho("No queued jobs to export.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    script_path = generate_slurm_script(
        jobs,
        out,
        partition=partition,
        gpus_per_task=gpus_per_task,
        cpus_per_task=cpus,
        mem=mem,
        time_limit=time_limit,
        job_name=job_name,
        account=account,
        conda_env=conda_env,
    )
    console.print(f"[green]Wrote Slurm array script ({len(jobs)} tasks):[/green] {script_path}")
    console.print(f"Submit with: sbatch {script_path}")
