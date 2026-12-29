"""Generate reproducible asciinema v2 (.cast) terminal recordings of Paracell CLI commands.

Creates temporary synthetic Cell Painting plates, runs the real ``paracell`` CLI with
ANSI color enabled, sanitizes temporary directory prefixes to clean ``~/demo_screen``
paths, and writes compact v2 ``.cast`` files into ``docs/_static/casts/``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CASTS_DIR = REPO_ROOT / "docs" / "_static" / "casts"


def _make_cp_plate(
    plate_dir: Path, plate_name: str, wells: Sequence[str], sites: Sequence[str]
) -> None:
    plate_dir.mkdir(parents=True, exist_ok=True)
    img = np.full((64, 64), 120, dtype=np.uint16)
    for well in wells:
        for site in sites:
            for w in range(1, 6):
                fname = f"{plate_name}_{well}_{site}_w{w}demo{w:02d}.tif"
                cv2.imwrite(str(plate_dir / fname), img)


def _run_cli(args: Sequence[str], cwd: Path, extra_env: dict[str, str], width: int = 96) -> str:
    env = os.environ.copy()
    env.update(extra_env)
    env["FORCE_COLOR"] = "1"
    env["CLICOLOR_FORCE"] = "1"
    env["COLUMNS"] = str(width)
    env["TERM"] = "xterm-256color"
    proc = subprocess.run(
        [sys.executable, "-m", "paracell.cli", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout
    if proc.stderr:
        out += proc.stderr
    return out


def _sanitize(text: str, root: Path, display_root: str) -> str:
    resolved = str(root.resolve())
    raw = str(root)
    text = text.replace(resolved, display_root).replace(raw, display_root)
    # Normalize CRLF for xterm/asciinema playback.
    text = text.replace("\r\n", "\n").replace("\n", "\r\n")
    return text


def _write_cast(
    dest: Path,
    steps: Sequence[Tuple[str, str]],
    *,
    width: int = 96,
    height: int = 28,
    title: str = "Paracell CLI",
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "version": 2,
        "width": width,
        "height": height,
        "timestamp": 1735430400,
        "title": title,
        "env": {"TERM": "xterm-256color", "SHELL": "/bin/zsh"},
    }
    events: List[Tuple[float, str, str]] = []
    t = 0.25
    prompt = "\x1b[1;32m$\x1b[0m "

    for cmd_display, output in steps:
        events.append((round(t, 3), "o", prompt))
        t += 0.35
        for ch in cmd_display:
            events.append((round(t, 3), "o", ch))
            t += 0.035
        t += 0.25
        events.append((round(t, 3), "o", "\r\n"))
        t += 0.15

        lines = output.split("\r\n")
        for idx, line in enumerate(lines):
            suffix = "\r\n" if idx < len(lines) - 1 else ""
            if line or suffix:
                events.append((round(t, 3), "o", line + suffix))
                t += 0.03
        t += 1.2

    events.append((round(t, 3), "o", prompt))

    with open(dest, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(header) + "\n")
        for ts, kind, data in events:
            fh.write(json.dumps([ts, kind, data]) + "\n")


def main() -> None:
    CASTS_DIR.mkdir(parents=True, exist_ok=True)

    # Use a short temporary directory path under /tmp so Rich table wrapping
    # matches the sanitized /data/demo_screen path length cleanly.
    with tempfile.TemporaryDirectory(prefix="pc_", dir="/tmp") as tmp:
        work = Path(tmp) / "screen"
        plates_dir = work / "plates"
        plate1 = plates_dir / "Plate01"
        plate2 = plates_dir / "Plate02"
        qdir = work / ".queue"

        _make_cp_plate(plate1, "Plate01", wells=("A01", "A02", "B01"), sites=("s1", "s2"))
        _make_cp_plate(plate2, "Plate02", wells=("A01", "A02", "B01"), sites=("s1", "s2"))

        display_root = "/data/demo_screen"
        env = {"PARACELL_QUEUE_DIR": str(qdir)}

        # 1. Inspect & init cast
        out_inspect = _sanitize(
            _run_cli(["inspect", "plates/Plate01"], cwd=work, extra_env=env, width=100),
            work,
            display_root,
        )
        out_init = _sanitize(
            _run_cli(
                ["init", "plates/Plate01", "--preset", "v3", "--yes"],
                cwd=work,
                extra_env=env,
                width=100,
            ),
            work,
            display_root,
        )
        _write_cast(
            CASTS_DIR / "inspect-init.cast",
            [
                ("paracell inspect plates/Plate01", out_inspect),
                ("paracell init plates/Plate01 --preset v3 --yes", out_init),
            ],
            width=100,
            height=28,
            title="Paracell CLI: inspect & init",
        )

        # 2. Zero-config run (--dry-run) cast
        out_run = _sanitize(
            _run_cli(
                [
                    "run",
                    "plates/Plate01",
                    "--preset",
                    "fov",
                    "--backbone",
                    "DINOv3-ViT-L",
                    "--dry-run",
                ],
                cwd=work,
                extra_env=env,
                width=100,
            ),
            work,
            display_root,
        )
        _write_cast(
            CASTS_DIR / "run-plate.cast",
            [
                (
                    "paracell run plates/Plate01 --preset fov --backbone DINOv3-ViT-L --dry-run",
                    out_run,
                ),
            ],
            width=100,
            height=28,
            title="Paracell CLI: zero-config run",
        )

        # 3. Queue & Slurm export cast
        out_qadd = _sanitize(
            _run_cli(
                ["queue", "add", "plates/Plate*", "--preset", "fov", "--shards", "2"],
                cwd=work,
                extra_env=env,
                width=100,
            ),
            work,
            display_root,
        )
        out_jobs = _sanitize(
            _run_cli(["jobs"], cwd=work, extra_env=env, width=100),
            work,
            display_root,
        )
        out_slurm = _sanitize(
            _run_cli(
                ["queue", "slurm", "--out", "run_screen.sbatch", "--partition", "gpu"],
                cwd=work,
                extra_env=env,
                width=100,
            ),
            work,
            display_root,
        )
        _write_cast(
            CASTS_DIR / "queue-jobs.cast",
            [
                ('paracell queue add "plates/Plate*" --preset fov --shards 2', out_qadd),
                ("paracell jobs", out_jobs),
                ("paracell queue slurm --out run_screen.sbatch --partition gpu", out_slurm),
            ],
            width=100,
            height=26,
            title="Paracell CLI: job queue & Slurm export",
        )

    print("Generated casts in", CASTS_DIR)


if __name__ == "__main__":
    main()
