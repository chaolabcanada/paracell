"""Local SQLite job queue, multi-GPU subprocess dispatcher, and Slurm script exporter.

Designed to work with zero external daemons or brokers: state lives in a single WAL-mode
SQLite database (default ``~/.paracell/queue/jobs.db``) alongside per-job log files.
"""

from __future__ import annotations

import datetime
import glob
import os
import shlex
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union

import yaml

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    target TEXT NOT NULL,
    config_path TEXT,
    output_dir TEXT NOT NULL,
    preset TEXT,
    backbone TEXT,
    mode TEXT,
    channels TEXT,
    shard_idx INTEGER NOT NULL DEFAULT 0,
    num_shards INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'queued',
    gpu_id TEXT,
    pid INTEGER,
    returncode INTEGER,
    log_path TEXT,
    error TEXT,
    fovs_total INTEGER,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (status);
"""


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def default_queue_dir() -> Path:
    env_dir = os.environ.get("PARACELL_QUEUE_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".paracell" / "queue").resolve()


def _pid_is_alive(pid: Optional[int]) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _count_completed_fovs(output_dir: str) -> int:
    out = Path(output_dir)
    if not out.is_dir():
        return 0
    try:
        return sum(1 for entry in os.scandir(out) if entry.name.endswith("_imdata.json"))
    except OSError:
        return 0


@dataclass
class JobRecord:
    id: int
    name: str
    target: str
    config_path: Optional[str]
    output_dir: str
    preset: Optional[str]
    backbone: Optional[str]
    mode: Optional[str]
    channels: Optional[str]
    shard_idx: int
    num_shards: int
    status: JobStatus
    gpu_id: Optional[str]
    pid: Optional[int]
    returncode: Optional[int]
    log_path: Optional[str]
    error: Optional[str]
    fovs_total: Optional[int]
    created_at: str
    started_at: Optional[str]
    finished_at: Optional[str]
    fovs_done: int = 0

    @property
    def duration_seconds(self) -> Optional[float]:
        if not self.started_at:
            return None
        try:
            t0 = datetime.datetime.fromisoformat(self.started_at)
            t1 = (
                datetime.datetime.fromisoformat(self.finished_at)
                if self.finished_at
                else datetime.datetime.now(datetime.timezone.utc)
            )
            return max(0.0, (t1 - t0).total_seconds())
        except ValueError:
            return None

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "target": self.target,
            "config_path": self.config_path,
            "output_dir": self.output_dir,
            "preset": self.preset,
            "backbone": self.backbone,
            "mode": self.mode,
            "channels": self.channels,
            "shard_idx": self.shard_idx,
            "num_shards": self.num_shards,
            "status": self.status,
            "gpu_id": self.gpu_id,
            "pid": self.pid,
            "returncode": self.returncode,
            "log_path": self.log_path,
            "error": self.error,
            "fovs_total": self.fovs_total,
            "fovs_done": self.fovs_done,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
        }


def expand_targets(raw_targets: Sequence[str]) -> List[Path]:
    """Expand explicit paths and shell-style glob patterns into sorted unique paths."""
    resolved: List[Path] = []
    seen: set[Path] = set()
    for raw in raw_targets:
        expanded_raw = os.path.expanduser(raw)
        if any(ch in expanded_raw for ch in ("*", "?", "[")):
            matches = sorted(glob.glob(expanded_raw))
            candidates = [Path(m).resolve() for m in matches]
        else:
            candidates = [Path(expanded_raw).resolve()]
        for cand in candidates:
            if cand not in seen:
                seen.add(cand)
                resolved.append(cand)
    return resolved


class JobQueue:
    """Persistent SQLite-backed queue for Paracell plate and shard jobs."""

    def __init__(self, queue_dir: Optional[Union[str, Path]] = None):
        self.queue_dir = (
            Path(queue_dir).expanduser().resolve() if queue_dir else default_queue_dir()
        )
        self.logs_dir = self.queue_dir / "logs"
        self.db_path = self.queue_dir / "jobs.db"
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    @staticmethod
    def _row_to_job(row: sqlite3.Row, *, probe_progress: bool = False) -> JobRecord:
        fovs_done = _count_completed_fovs(row["output_dir"]) if probe_progress else 0
        return JobRecord(
            id=int(row["id"]),
            name=str(row["name"]),
            target=str(row["target"]),
            config_path=row["config_path"],
            output_dir=str(row["output_dir"]),
            preset=row["preset"],
            backbone=row["backbone"],
            mode=row["mode"],
            channels=row["channels"],
            shard_idx=int(row["shard_idx"]),
            num_shards=int(row["num_shards"]),
            status=row["status"],
            gpu_id=row["gpu_id"],
            pid=row["pid"],
            returncode=row["returncode"],
            log_path=row["log_path"],
            error=row["error"],
            fovs_total=row["fovs_total"],
            created_at=str(row["created_at"]),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            fovs_done=fovs_done,
        )

    def enqueue(
        self,
        target: Union[str, Path],
        *,
        name: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        preset: Optional[str] = None,
        backbone: Optional[str] = None,
        mode: Optional[str] = None,
        channels: Optional[str] = None,
        shard_idx: int = 0,
        num_shards: int = 1,
    ) -> JobRecord:
        """Add one plate or shard job to the queue."""
        target_path = Path(target).expanduser().resolve()
        if not target_path.exists():
            raise FileNotFoundError(f"Target does not exist: {target_path}")

        config_path: Optional[str] = None
        inferred_name = target_path.stem if target_path.is_file() else target_path.name
        inferred_out: Optional[str] = None
        fovs_total: Optional[int] = None

        if target_path.is_file() and target_path.suffix.lower() in (".yaml", ".yml"):
            config_path = str(target_path)
            try:
                raw_cfg = yaml.safe_load(target_path.read_text(encoding="utf-8")) or {}
                if isinstance(raw_cfg, dict):
                    if raw_cfg.get("plate_name"):
                        inferred_name = str(raw_cfg["plate_name"])
                    if raw_cfg.get("output_dir"):
                        inferred_out = str(Path(str(raw_cfg["output_dir"])).expanduser().resolve())
            except Exception:
                pass
        elif target_path.is_dir():
            local_cfg = target_path / "paracell.yaml"
            if local_cfg.is_file() and preset is None and channels is None:
                config_path = str(local_cfg)
            try:
                from paracell.discovery import inspect_image_dir

                chan_list = (
                    [c.strip() for c in channels.split(",") if c.strip()] if channels else None
                )
                ds = inspect_image_dir(target_path, channels=chan_list)
                fovs_total = ds.n_fovs
                if num_shards > 1:
                    fovs_total = len(range(shard_idx, ds.n_fovs, num_shards))
            except Exception:
                pass
        else:
            raise ValueError(
                f"Target must be an image directory or a .yaml/.yml config file: {target_path}"
            )

        resolved_out = (
            str(Path(output_dir).expanduser().resolve())
            if output_dir is not None
            else (inferred_out or str(target_path / "paracell_output"))
        )
        job_name = name or (
            f"{inferred_name}[{shard_idx}/{num_shards}]" if num_shards > 1 else inferred_name
        )
        now = _utc_now_iso()

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO jobs (
                    name, target, config_path, output_dir, preset, backbone, mode, channels,
                    shard_idx, num_shards, status, fovs_total, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)
                """,
                (
                    job_name,
                    str(target_path),
                    config_path,
                    resolved_out,
                    preset,
                    backbone,
                    mode,
                    channels,
                    int(shard_idx),
                    int(num_shards),
                    fovs_total,
                    now,
                ),
            )
            job_id = int(cur.lastrowid)
            log_path = str(self.logs_dir / f"job_{job_id:04d}.log")
            conn.execute("UPDATE jobs SET log_path = ? WHERE id = ?", (log_path, job_id))
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_job(row)

    def get_job(self, job_id: int, *, probe_progress: bool = True) -> Optional[JobRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_job(row, probe_progress=probe_progress)

    def list_jobs(
        self,
        status: Optional[JobStatus] = None,
        *,
        limit: int = 200,
        probe_progress: bool = True,
    ) -> List[JobRecord]:
        with self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY id ASC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY id ASC LIMIT ?", (limit,)
                ).fetchall()
        return [self._row_to_job(r, probe_progress=probe_progress) for r in rows]

    def next_queued_job(self) -> Optional[JobRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY id ASC LIMIT 1"
            ).fetchone()
        return self._row_to_job(row) if row is not None else None

    def mark_running(self, job_id: int, *, pid: int, gpu_id: Optional[str] = None) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'running', pid = ?, gpu_id = ?, started_at = ?,
                    finished_at = NULL, returncode = NULL, error = NULL
                WHERE id = ?
                """,
                (pid, gpu_id, _utc_now_iso(), job_id),
            )

    def mark_finished(
        self,
        job_id: int,
        *,
        status: Literal["completed", "failed", "cancelled"],
        returncode: Optional[int] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, returncode = ?, error = ?, finished_at = ?
                WHERE id = ?
                """,
                (status, returncode, error, _utc_now_iso(), job_id),
            )

    def cancel_job(self, job_id: int) -> JobRecord:
        job = self.get_job(job_id, probe_progress=False)
        if job is None:
            raise KeyError(f"Job {job_id} not found.")
        if job.status in ("completed", "cancelled"):
            return job
        if job.status == "running" and _pid_is_alive(job.pid):
            try:
                os.kill(int(job.pid), signal.SIGTERM)  # type: ignore[arg-type]
            except OSError:
                pass
        self.mark_finished(job_id, status="cancelled", error="Cancelled by user")
        updated = self.get_job(job_id, probe_progress=False)
        assert updated is not None
        return updated

    def retry_jobs(
        self,
        job_id: Optional[int] = None,
        *,
        all_failed: bool = False,
    ) -> List[JobRecord]:
        if job_id is None and not all_failed:
            raise ValueError("Specify a job_id or set all_failed=True.")

        with self._connect() as conn:
            if job_id is not None:
                row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if row is None:
                    raise KeyError(f"Job {job_id} not found.")
                if row["status"] == "running":
                    raise ValueError(f"Job {job_id} is currently running.")
                ids = [job_id]
            else:
                rows = conn.execute(
                    "SELECT id FROM jobs WHERE status IN ('failed', 'cancelled') ORDER BY id ASC"
                ).fetchall()
                ids = [int(r["id"]) for r in rows]

            for jid in ids:
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'queued', gpu_id = NULL, pid = NULL, returncode = NULL,
                        error = NULL, started_at = NULL, finished_at = NULL
                    WHERE id = ?
                    """,
                    (jid,),
                )
            if not ids:
                return []
            placeholders = ",".join("?" for _ in ids)
            updated_rows = conn.execute(
                f"SELECT * FROM jobs WHERE id IN ({placeholders}) ORDER BY id ASC", ids
            ).fetchall()
        return [self._row_to_job(r) for r in updated_rows]

    def clear_jobs(self, *, include_all: bool = False) -> int:
        with self._connect() as conn:
            if include_all:
                cur = conn.execute("DELETE FROM jobs WHERE status != 'running'")
            else:
                cur = conn.execute("DELETE FROM jobs WHERE status IN ('completed', 'cancelled')")
            return int(cur.rowcount)


def build_job_command(
    job: JobRecord,
    *,
    executable: Optional[List[str]] = None,
) -> List[str]:
    """Build the subprocess command to run a queued job."""
    base = list(executable) if executable is not None else [sys.executable, "-m", "paracell.cli"]
    cmd = [*base, "run", job.target, "--out", job.output_dir, "--yes"]
    if job.config_path:
        cmd.extend(["--config", job.config_path])
    if job.preset:
        cmd.extend(["--preset", job.preset])
    if job.backbone:
        cmd.extend(["--backbone", job.backbone])
    if job.mode:
        cmd.extend(["--mode", job.mode])
    if job.channels:
        cmd.extend(["--channels", job.channels])
    if job.num_shards > 1:
        cmd.extend(["--shard-idx", str(job.shard_idx), "--num-shards", str(job.num_shards)])
    return cmd


def run_queue(
    queue: JobQueue,
    *,
    gpus: Optional[Sequence[str]] = None,
    max_workers: int = 1,
    poll_interval: float = 0.25,
    stop_on_error: bool = False,
    command_builder: Optional[Callable[[JobRecord], List[str]]] = None,
    on_event: Optional[Callable[[str, JobRecord], None]] = None,
) -> Dict[str, int]:
    """Execute all queued jobs across local GPU or CPU worker slots."""
    gpu_list = [str(g).strip() for g in gpus if str(g).strip()] if gpus else []
    slots: List[Optional[str]] = list(gpu_list) if gpu_list else [None] * max(1, int(max_workers))
    free_slots: List[Optional[str]] = list(slots)
    builder = command_builder or build_job_command

    # Active workers: job_id -> (JobRecord, slot_gpu, Popen, log_file_handle)
    active: Dict[int, Tuple[JobRecord, Optional[str], subprocess.Popen, object]] = {}
    counts = {"completed": 0, "failed": 0, "cancelled": 0}
    interrupted = False
    halt_new_launches = False

    def _handle_signal(_signum, _frame):
        nonlocal interrupted, halt_new_launches
        interrupted = True
        halt_new_launches = True

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    in_main_thread = True
    try:
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)
    except ValueError:
        in_main_thread = False

    try:
        while True:
            # Launch new jobs into available slots
            while free_slots and not halt_new_launches:
                next_job = queue.next_queued_job()
                if next_job is None:
                    break
                slot_gpu = free_slots.pop(0)
                cmd = builder(next_job)
                env = os.environ.copy()
                if slot_gpu is not None:
                    env["CUDA_VISIBLE_DEVICES"] = slot_gpu
                log_path = Path(
                    next_job.log_path or (queue.logs_dir / f"job_{next_job.id:04d}.log")
                )
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_fh = open(log_path, "a", encoding="utf-8")
                log_fh.write(
                    f"\n=== Paracell job #{next_job.id} ({next_job.name}) started at {_utc_now_iso()} ===\n"
                )
                log_fh.write(f"Command: {shlex.join(cmd)}\n")
                if slot_gpu is not None:
                    log_fh.write(f"CUDA_VISIBLE_DEVICES={slot_gpu}\n")
                log_fh.flush()

                proc = subprocess.Popen(
                    cmd,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
                queue.mark_running(next_job.id, pid=proc.pid, gpu_id=slot_gpu)
                updated = queue.get_job(next_job.id, probe_progress=False) or next_job
                active[next_job.id] = (updated, slot_gpu, proc, log_fh)
                if on_event:
                    on_event("started", updated)

            if not active:
                break

            if interrupted:
                for jid, (_job, slot_gpu, proc, log_fh) in list(active.items()):
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                time.sleep(0.2)
                for jid, (_job, slot_gpu, proc, log_fh) in list(active.items()):
                    rc = proc.poll()
                    if rc is None:
                        try:
                            proc.kill()
                            rc = proc.wait(timeout=2.0)
                        except Exception:
                            rc = -9
                    log_fh.close()
                    queue.mark_finished(
                        jid,
                        status="cancelled",
                        returncode=rc,
                        error="Interrupted by signal",
                    )
                    counts["cancelled"] += 1
                    finished_job = queue.get_job(jid, probe_progress=False)
                    if on_event and finished_job:
                        on_event("cancelled", finished_job)
                    free_slots.append(slot_gpu)
                    del active[jid]
                break

            finished_ids: List[int] = []
            for jid, (_job, slot_gpu, proc, log_fh) in active.items():
                rc = proc.poll()
                if rc is not None:
                    finished_ids.append(jid)

            for jid in finished_ids:
                _job, slot_gpu, proc, log_fh = active.pop(jid)
                rc = int(proc.returncode or 0)
                log_fh.write(f"\n=== Finished at {_utc_now_iso()} with exit code {rc} ===\n")
                log_fh.close()

                current = queue.get_job(jid, probe_progress=False)
                if current is not None and current.status == "cancelled":
                    counts["cancelled"] += 1
                    ev_status = "cancelled"
                elif rc == 0:
                    queue.mark_finished(jid, status="completed", returncode=0)
                    counts["completed"] += 1
                    ev_status = "completed"
                else:
                    queue.mark_finished(
                        jid,
                        status="failed",
                        returncode=rc,
                        error=f"Process exited with code {rc}",
                    )
                    counts["failed"] += 1
                    ev_status = "failed"
                    if stop_on_error:
                        halt_new_launches = True

                free_slots.append(slot_gpu)
                updated = queue.get_job(jid, probe_progress=False)
                if on_event and updated:
                    on_event(ev_status, updated)

            if active:
                time.sleep(poll_interval)
    finally:
        if in_main_thread:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

    return counts


def generate_slurm_script(
    jobs: Sequence[JobRecord],
    output_path: Union[str, Path],
    *,
    partition: str = "gpu",
    gpus_per_task: int = 1,
    cpus_per_task: int = 8,
    mem: str = "32G",
    time_limit: str = "12:00:00",
    job_name: str = "paracell-queue",
    account: Optional[str] = None,
    conda_env: Optional[str] = None,
    log_dir: str = "slurm_logs",
) -> Path:
    """Export queued jobs into a portable Slurm job-array ``.sbatch`` script."""
    if not jobs:
        raise ValueError("No jobs provided to export to Slurm.")

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --array=0-{len(jobs) - 1}",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
        f"#SBATCH --mem={mem}",
        f"#SBATCH --time={time_limit}",
        f"#SBATCH --output={log_dir}/%x_%A_%a.out",
        f"#SBATCH --error={log_dir}/%x_%A_%a.err",
    ]
    if gpus_per_task > 0:
        lines.append(f"#SBATCH --gres=gpu:{gpus_per_task}")
    if account:
        lines.append(f"#SBATCH --account={account}")

    lines.extend(
        [
            "",
            "set -euo pipefail",
            f"mkdir -p {shlex.quote(log_dir)}",
            "",
        ]
    )
    if conda_env:
        lines.extend(
            [
                f"# Activate environment: {conda_env}",
                f"conda activate {shlex.quote(conda_env)}",
                "",
            ]
        )

    lines.append("COMMANDS=(")
    for job in jobs:
        cmd = build_job_command(job, executable=["paracell"])
        lines.append(f"    {shlex.quote(shlex.join(cmd))}")
    lines.extend(
        [
            ")",
            "",
            'TASK_CMD="${COMMANDS[$SLURM_ARRAY_TASK_ID]}"',
            'echo "[$(date -Is)] Running task ${SLURM_ARRAY_TASK_ID}: ${TASK_CMD}"',
            'eval "${TASK_CMD}"',
            "",
        ]
    )

    out.write_text("\n".join(lines), encoding="utf-8")
    out.chmod(0o755)
    return out


__all__ = [
    "JobQueue",
    "JobRecord",
    "JobStatus",
    "build_job_command",
    "default_queue_dir",
    "expand_targets",
    "generate_slurm_script",
    "run_queue",
]
