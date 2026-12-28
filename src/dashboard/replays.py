"""Video replay: run the lane-center + Wheel / Speed overlay on a video the user uploads.

The dashboard's **Upload video** button sends any FPV clip here. Each upload becomes a folder
``outputs/replays/<date>_replay/`` with the same files as every other run (``original.mp4``,
``overlay.mp4``, ``log.csv``, ``diagnostics.csv``, ``run_meta.json``), so the normal run view plays it.

The work is done by the ordinary command line, in its own process::

    python main.py video-overlay --input <upload> --out <folder> --track-theme <theme> --diagnostics

so an upload gets exactly the result the command gives, and a broken video can only fail its own
job, never the server. It is offline by construction: ``video-overlay`` drives a ``MockActuator``,
nothing is ever sent to a car. Uploads are processed one at a time, in the order they arrive.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from src.runs import archive

REPLAYS_DIR = Path("outputs") / "replays"
UPLOAD_DIR = ".upload"   # the uploaded file, inside the replay's folder; removed once it is processed
THEMES = ("auto", "dark", "light", "pink")
CAMERAS = ("course", "car")   # car = recorded by our real car: use the `live` camera + controller preset
ACTIVE = ("queued", "running")


class _Job:
    def __init__(self) -> None:
        self.process: Optional[subprocess.Popen] = None
        self.cancelled = False
        self.thread: Optional[threading.Thread] = None


class ReplayJobs:
    """The replay folders and the background jobs that fill them."""

    def __init__(self, replays_dir: Path = REPLAYS_DIR) -> None:
        self.dir = Path(replays_dir)
        self._lock = threading.Lock()
        self._turn = threading.Lock()  # held by the job that is running
        self._jobs: Dict[str, _Job] = {}

    # ------------------------------------------------------------------ create
    def check(self, original_name: str, theme: str, camera: str) -> str:
        """The upload's file extension; ValueError if a parameter is not allowed."""
        ext = Path(original_name or "").suffix.lower()
        if ext not in archive.PHONE_EXTENSIONS:
            raise ValueError(f"unsupported video type '{ext or '?'}': use one of "
                             f"{', '.join(archive.PHONE_EXTENSIONS)}")
        if theme not in THEMES:
            raise ValueError(f"unknown track theme '{theme}': use one of {', '.join(THEMES)}")
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera '{camera}': use one of {', '.join(CAMERAS)}")
        return ext

    def new_folder(self) -> Path:
        """A new, empty replay folder (two uploads in the same second get different ones)."""
        with self._lock:
            folder = self.dir / archive.make_run_id(archive.now(), "replay", None, self.dir)
            (folder / UPLOAD_DIR).mkdir(parents=True)
        return folder

    def start(self, folder: Path, upload: Path, original_name: str, theme: str, camera: str,
              total_frames: Optional[int] = None) -> dict:
        """Queue the overlay job for an uploaded file; returns the replay's metadata."""
        argv = ["video-overlay", "--input", str(upload), "--out", str(folder), "--track-theme", theme,
                "--diagnostics"] + (["--live-preset"] if camera == "car" else [])
        name = Path(original_name.replace("\\", "/")).name[:200]
        meta = {**archive.base_meta(folder.name, folder), "status": "queued", "started_at": archive.iso(archive.now()),
                "command": archive.command_line(argv), "flags": {"track_theme": theme},
                "replay": {"original_name": name, "camera": camera, "total_frames": total_frames, "error": None}}
        archive.write_meta(folder, meta)
        job = _Job()
        job.thread = threading.Thread(target=self._work, args=(folder, argv, job), daemon=True)
        with self._lock:
            self._jobs[folder.name] = job
        job.thread.start()
        return self.describe(folder)

    # ------------------------------------------------------------------ worker
    def _update(self, folder: Path, **fields) -> None:
        meta = archive.read_meta(folder)
        if meta is not None:
            error = fields.pop("error", None)
            meta.update(fields)
            meta["replay"] = {**(meta.get("replay") or {}), "error": error}
            archive.write_meta(folder, meta)

    def _work(self, folder: Path, argv: List[str], job: _Job) -> None:
        with self._turn:
            if job.cancelled:
                return
            began = time.monotonic()
            try:
                self._update(folder, status="running")
                with self._lock:
                    if job.cancelled:
                        return
                    job.process = subprocess.Popen(
                        [sys.executable, str(archive.REPO_ROOT / "main.py"), *argv], stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                        env={**os.environ, "PYTHONIOENCODING": "utf-8"})  # non-English folder names
                output, _ = job.process.communicate()
                if job.cancelled:
                    return
                rows = _csv_rows(folder / "log.csv")
                if job.process.returncode != 0 or rows == 0:
                    lines = [line for line in output.splitlines() if line.strip()]
                    raise RuntimeError((lines[-1] if job.process.returncode and lines else
                                        "no frame of this file could be decoded")[-300:])
                fps = archive.video_fps(folder)
                self._update(folder, status="finished", ended_at=archive.iso(archive.now()), video_fps=fps,
                             duration_s=round(time.monotonic() - began, 1), files=archive.present_files(folder),
                             summary=archive.compute_summary(folder, fps))
                shutil.rmtree(folder / UPLOAD_DIR, ignore_errors=True)  # original.mp4 is the recorded copy
            except Exception as exc:
                if not job.cancelled and folder.is_dir():
                    self._update(folder, status="error", ended_at=archive.iso(archive.now()),
                                 error=str(exc) or exc.__class__.__name__)

    # ------------------------------------------------------------------ read
    def describe(self, folder: Path) -> dict:
        """One entry of the replay list, with the progress (0..1) of a running job."""
        meta = archive.read_meta(folder) or archive.base_meta(folder.name, folder)
        replay = meta.get("replay") or {}
        status = meta.get("status")
        with self._lock:
            job = self._jobs.get(folder.name)
        if status in ACTIVE and (job is None or not job.thread.is_alive()):
            status = "interrupted"  # the server was stopped while this one was being processed
        progress = 1.0 if status == "finished" else 0.0
        if status == "running" and replay.get("total_frames"):
            progress = min(0.99, _csv_rows(folder / "log.csv") / replay["total_frames"])
        return {"run_id": folder.name, "status": status, "started_at": meta.get("started_at"),
                "original_name": replay.get("original_name") or folder.name, "error": replay.get("error"),
                "theme": (meta.get("flags") or {}).get("track_theme"), "camera": replay.get("camera"),
                "progress": round(progress, 3), "summary": meta.get("summary")}

    def list(self) -> List[dict]:
        return [self.describe(p) for p in archive.list_run_dirs(self.dir)]

    # ------------------------------------------------------------------ delete
    def delete(self, run_id: str) -> None:
        """Stop the replay's job if it is still going and delete its folder."""
        folder = archive.run_dir_for(run_id, self.dir)
        if folder is None:
            raise KeyError(f"no replay '{run_id}'")
        with self._lock:
            job = self._jobs.pop(run_id, None)
            if job is not None:
                job.cancelled = True
                if job.process is not None and job.process.poll() is None:
                    job.process.kill()
        if job is not None and job.process is not None:
            job.thread.join(10)
        shutil.rmtree(folder)

    def wait(self, run_id: str, timeout: Optional[float] = None) -> dict:
        """Block until a replay's job ends (tests, scripts)."""
        with self._lock:
            job = self._jobs.get(run_id)
        if job is not None:
            job.thread.join(timeout)
        return self.describe(self.dir / run_id)


def _csv_rows(path: Path) -> int:
    try:
        with open(path, "rb") as f:
            return max(0, sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 16), b"")) - 1)
    except OSError:
        return 0
