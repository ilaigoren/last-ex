"""Video overlay: the lane line and the Wheel / Speed read-out, drawn on a video the user uploads.

Each upload becomes a folder ``outputs/replays/<date>_replay/`` with the same files as every other
run (``original.mp4``, ``overlay.mp4``, ``log.csv``, ``diagnostics.csv``, ``run_meta.json``), so the
run view plays it. Simulator recordings live next to them (``<date>_sim-<track>/``).

The work is done by the ordinary command line, in its own process (``worker.py``)::

    python main.py video-overlay --input <upload> --out <folder> --track-theme <theme> --diagnostics

so an upload gets exactly the result the command gives, and a broken video can only fail its own
job, never the server. The process also sends each finished picture to the page, so the lines can be
watched while they are drawn, at the video's own speed (``pace`` 1) or as fast as the computer can
(``pace`` 0). It is offline by construction: ``video-overlay`` drives a ``MockActuator``, nothing is
ever sent to a car. Uploads are processed one at a time, in the order they arrive, and the queue
stands still while the real car drives (``hold``).
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from src.dashboard.sessions import Session
from src.dashboard.worker import PACES
from src.runs import archive

REPLAYS_DIR = Path("outputs") / "replays"
UPLOAD_DIR = ".upload"   # the uploaded file, inside the replay's folder; removed once it is processed
THEMES = ("auto", "dark", "light", "pink")
CAMERAS = ("course", "car")   # car = recorded by our real car: use the `live` camera + controller preset
ACTIVE = ("queued", "running")


class _Job:
    def __init__(self) -> None:
        self.session: Optional[Session] = None
        self.cancelled = False
        self.thread: Optional[threading.Thread] = None


class ReplayJobs:
    """The replay folders and the background jobs that fill them."""

    def __init__(self, replays_dir: Path = REPLAYS_DIR) -> None:
        self.dir = Path(replays_dir)
        self._lock = threading.Lock()
        self._turn = threading.Lock()  # held by the job that is running
        self._jobs: Dict[str, _Job] = {}
        self._free = threading.Event()  # cleared while the real car needs the computer
        self._free.set()

    # ------------------------------------------------------------------ create
    def check(self, original_name: str, theme: str, camera: str, pace: float = 0.0) -> str:
        """The upload's file extension; ValueError if a parameter is not allowed."""
        ext = Path(original_name or "").suffix.lower()
        if ext not in archive.PHONE_EXTENSIONS:
            raise ValueError(f"unsupported video type '{ext or '?'}': use one of "
                             f"{', '.join(archive.PHONE_EXTENSIONS)}")
        if theme not in THEMES:
            raise ValueError(f"unknown track theme '{theme}': use one of {', '.join(THEMES)}")
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera '{camera}': use one of {', '.join(CAMERAS)}")
        if pace not in PACES:
            raise ValueError(f"unknown pace {pace}: use one of {', '.join(f'{p:g}' for p in PACES)}")
        return ext

    def new_folder(self) -> Path:
        """A new, empty replay folder (two uploads in the same second get different ones)."""
        with self._lock:
            folder = self.dir / archive.make_run_id(archive.now(), "replay", None, self.dir)
            (folder / UPLOAD_DIR).mkdir(parents=True)
        return folder

    def start(self, folder: Path, upload: Path, original_name: str, theme: str, camera: str,
              total_frames: Optional[int] = None, pace: float = 0.0) -> dict:
        """Queue the overlay job for an uploaded file; returns the replay's metadata."""
        argv = ["video-overlay", "--input", str(upload), "--out", str(folder), "--track-theme", theme,
                "--diagnostics"] + (["--live-preset"] if camera == "car" else [])
        name = Path(original_name.replace("\\", "/")).name[:200]
        meta = {**archive.base_meta(folder.name, folder), "status": "queued", "started_at": archive.iso(archive.now()),
                "command": archive.command_line(argv), "flags": {"track_theme": theme},
                "replay": {"original_name": name, "camera": camera, "total_frames": total_frames, "error": None}}
        archive.write_meta(folder, meta)
        job = _Job()
        job.thread = threading.Thread(target=self._work, args=(folder, argv, job, pace, total_frames),
                                      daemon=True)
        with self._lock:
            self._jobs[folder.name] = job
        job.thread.start()
        return self.describe(folder)

    # ------------------------------------------------------------------ while it runs
    def session(self, run_id: str) -> Optional[Session]:
        """The process drawing this replay right now, to watch it or change its pace."""
        with self._lock:
            job = self._jobs.get(run_id)
        return job.session if job is not None else None

    def hold(self, on: bool) -> None:
        """Pause everything (True) while the real car drives, then go on (False)."""
        self._free.clear() if on else self._free.set()
        with self._lock:
            sessions = [j.session for j in self._jobs.values() if j.session is not None]
        for session in sessions:
            session.send({"t": "pause", "on": on, "why": "car"})

    def close(self) -> None:
        """The web server is stopping: end the running job."""
        with self._lock:
            jobs = list(self._jobs.values())
            for job in jobs:
                job.cancelled = True
        for job in jobs:
            if job.session is not None and job.session.alive:
                job.session.quit(timeout=5)
                job.session.join(8)

    # ------------------------------------------------------------------ worker
    def _update(self, folder: Path, **fields) -> None:
        meta = archive.read_meta(folder)
        if meta is not None:
            error = fields.pop("error", None)
            meta.update(fields)
            meta["replay"] = {**(meta.get("replay") or {}), "error": error}
            archive.write_meta(folder, meta)

    def _work(self, folder: Path, argv: List[str], job: _Job, pace: float, total: Optional[int]) -> None:
        with self._turn:
            while not self._free.wait(0.2) and not job.cancelled:
                pass
            if job.cancelled:
                return
            began = time.monotonic()
            try:
                self._update(folder, status="running")
                with self._lock:
                    if job.cancelled:
                        return
                    job.session = Session("video", {"argv": argv, "pace": pace, "total": total,
                                                    "about": {"run_id": folder.name}})
                if not self._free.is_set():  # the car started in this very moment
                    job.session.send({"t": "pause", "on": True, "why": "car"})
                job.session.join()
                if job.cancelled:
                    return
                rows = _csv_rows(folder / "log.csv")
                if job.session.code != 0 or rows == 0:
                    raise RuntimeError((job.session.error or "no frame of this file could be decoded")[-300:])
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
        # A simulator drive writes its details when it ends: until then only its name tells what it is.
        sim = bool(meta.get("sim")) or (not replay and "_sim-" in folder.name)
        if sim and not meta.get("sim"):
            status = "interrupted"
        progress = 1.0 if status == "finished" else 0.0
        if status == "running" and replay.get("total_frames"):
            progress = min(0.99, _csv_rows(folder / "log.csv") / replay["total_frames"])
        return {"run_id": folder.name, "status": status, "started_at": meta.get("started_at"),
                "original_name": replay.get("original_name") or folder.name, "error": replay.get("error"),
                "theme": (meta.get("flags") or {}).get("track_theme"), "camera": replay.get("camera"),
                "progress": round(progress, 3), "summary": meta.get("summary"),
                "kind": "sim" if sim else "video", "sim": meta.get("sim"),
                "duration_s": meta.get("duration_s"), "tags": meta.get("tags") or [], "notes": meta.get("notes") or "",
                "total_frames": replay.get("total_frames"), "on_hold": status in ACTIVE and not self._free.is_set()}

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
        if job is not None and job.session is not None:
            job.session.quit(timeout=5)  # it closes its files first: Windows cannot delete open ones
            job.thread.join(10)
        for attempt in range(20):
            try:
                shutil.rmtree(folder)
                return
            except PermissionError:  # a video encoder or a player letting go of the file
                if attempt == 19:
                    raise
                time.sleep(0.1)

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
