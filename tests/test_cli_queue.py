"""Tests for the local SQLite job queue, multi-GPU dispatcher, and Slurm exporter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from paracell.cli import app
from paracell.queue import JobQueue, JobRecord, generate_slurm_script, run_queue

runner = CliRunner()


def _make_plate_dir(path: Path, n_wells: int = 2) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    img = np.full((12, 12), 40, dtype=np.uint16)
    for i in range(1, n_wells + 1):
        cv2.imwrite(str(path / f"A{i:02d}_s1_DAPI.tif"), img)
        cv2.imwrite(str(path / f"A{i:02d}_s1_GFP.tif"), img)
    return path


class TestJobQueueCore:
    def test_enqueue_list_cancel_retry_clear(self, tmp_path: Path):
        qdir = tmp_path / "q"
        p1 = _make_plate_dir(tmp_path / "plate_a", n_wells=2)
        p2 = _make_plate_dir(tmp_path / "plate_b", n_wells=3)

        q = JobQueue(qdir)
        j1 = q.enqueue(p1, preset="fov", backbone="DINOv3-ViT-L")
        j2 = q.enqueue(p2, preset="classical")

        assert j1.status == "queued"
        assert j1.fovs_total == 2
        assert j2.fovs_total == 3
        assert len(q.list_jobs()) == 2

        cancelled = q.cancel_job(j2.id)
        assert cancelled.status == "cancelled"

        retried = q.retry_jobs(all_failed=True)
        assert [r.id for r in retried] == [j2.id]
        assert q.get_job(j2.id).status == "queued"

        q.mark_finished(j1.id, status="completed", returncode=0)
        removed = q.clear_jobs(include_all=False)
        assert removed == 1
        assert [j.id for j in q.list_jobs()] == [j2.id]

    def test_run_queue_parallel_gpus_and_failure_retry(self, tmp_path: Path):
        q = JobQueue(tmp_path / "q")
        p1 = _make_plate_dir(tmp_path / "plate_ok")
        p2 = _make_plate_dir(tmp_path / "plate_fail")

        j_ok = q.enqueue(p1, preset="fov")
        j_fail = q.enqueue(p2, preset="fov")

        def fake_cmd(job: JobRecord):
            if job.name == "plate_fail":
                return [
                    sys.executable,
                    "-c",
                    "import os, sys; print('GPU=' + os.environ.get('CUDA_VISIBLE_DEVICES', '')); sys.exit(2)",
                ]
            return [
                sys.executable,
                "-c",
                "import os, sys, pathlib; "
                "out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); "
                "(out / 'A01_s1_imdata.json').write_text('{}'); "
                "print('GPU=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''))",
                job.output_dir,
            ]

        events = []
        counts = run_queue(
            q,
            gpus=["0", "1"],
            poll_interval=0.05,
            command_builder=fake_cmd,
            on_event=lambda ev, j: events.append((ev, j.id)),
        )
        assert counts == {"completed": 1, "failed": 1, "cancelled": 0}
        assert ("completed", j_ok.id) in events
        assert ("failed", j_fail.id) in events

        refreshed_ok = q.get_job(j_ok.id)
        refreshed_fail = q.get_job(j_fail.id)
        assert refreshed_ok.status == "completed"
        assert refreshed_ok.gpu_id in ("0", "1")
        assert refreshed_ok.fovs_done == 1
        assert refreshed_fail.status == "failed"
        assert refreshed_fail.returncode == 2
        assert Path(refreshed_ok.log_path).is_file()
        assert "GPU=" in Path(refreshed_ok.log_path).read_text(encoding="utf-8")

        # Retry the failed job and make it succeed on second pass.
        retried = q.retry_jobs(j_fail.id)
        assert len(retried) == 1
        counts2 = run_queue(
            q,
            max_workers=1,
            poll_interval=0.05,
            command_builder=lambda _j: [sys.executable, "-c", "print('retry ok')"],
        )
        assert counts2["completed"] == 1
        assert q.get_job(j_fail.id).status == "completed"

    def test_generate_slurm_script(self, tmp_path: Path):
        q = JobQueue(tmp_path / "q")
        p1 = _make_plate_dir(tmp_path / "plate1")
        j0 = q.enqueue(p1, preset="v3", shard_idx=0, num_shards=2)
        j1 = q.enqueue(p1, preset="v3", shard_idx=1, num_shards=2)

        script = generate_slurm_script(
            [j0, j1],
            tmp_path / "run_plates.sbatch",
            partition="gpu-a100",
            gpus_per_task=1,
            cpus_per_task=4,
            mem="16G",
            time_limit="04:00:00",
        )
        text = script.read_text(encoding="utf-8")
        assert "#SBATCH --array=0-1" in text
        assert "#SBATCH --partition=gpu-a100" in text
        assert "#SBATCH --gres=gpu:1" in text
        assert "--shard-idx 0 --num-shards 2" in text
        assert "--shard-idx 1 --num-shards 2" in text


class TestQueueCLI:
    def test_cli_add_glob_jobs_logs_slurm_and_clear(self, tmp_path: Path):
        qdir = tmp_path / "queue_state"
        plates_root = tmp_path / "plates"
        _make_plate_dir(plates_root / "plate_01")
        _make_plate_dir(plates_root / "plate_02")

        res_add = runner.invoke(
            app,
            [
                "queue",
                "add",
                str(plates_root / "plate_*"),
                "--preset",
                "fov",
                "--shards",
                "2",
                "--queue-dir",
                str(qdir),
            ],
        )
        assert res_add.exit_code == 0, res_add.output
        assert "Enqueued 4 job(s)" in res_add.output

        res_jobs = runner.invoke(app, ["jobs", "--json", "--queue-dir", str(qdir)])
        assert res_jobs.exit_code == 0, res_jobs.output
        payload = json.loads(res_jobs.output)
        assert len(payload) == 4
        assert all(item["status"] == "queued" for item in payload)

        sbatch_out = tmp_path / "batch.sbatch"
        res_slurm = runner.invoke(
            app,
            ["queue", "slurm", "--out", str(sbatch_out), "--queue-dir", str(qdir)],
        )
        assert res_slurm.exit_code == 0, res_slurm.output
        assert sbatch_out.is_file()
        assert "#SBATCH --array=0-3" in sbatch_out.read_text(encoding="utf-8")

        res_cancel = runner.invoke(app, ["queue", "cancel", "1", "--queue-dir", str(qdir)])
        assert res_cancel.exit_code == 0, res_cancel.output

        res_clear = runner.invoke(app, ["queue", "clear", "--all", "--queue-dir", str(qdir)])
        assert res_clear.exit_code == 0, res_clear.output
        assert "Removed 4 job(s)" in res_clear.output
