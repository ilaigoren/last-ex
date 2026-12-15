"""Browser-playable copies of run videos, made on demand with the bundled ffmpeg.

Recordings made with imageio-ffmpeg are already H.264 / yuv420p MP4 and are served as they are.
OpenCV ``mp4v`` fallbacks, HEVC / 10-bit phone clips, ``.mov`` / ``.mkv`` / ``.avi`` files are
transcoded once into ``<run>/.cache/<name>.browser.mp4`` (H.264, yuv420p, faststart, every frame
kept: ``-fps_mode passthrough``) by a background job whose progress the dashboard polls. A cached
copy older than its source is made again.

Without ffmpeg (no imageio-ffmpeg and none on PATH) playable files still play; the others are
reported as ``unavailable`` with the reason instead of failing.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.runs.archive import CACHE_DIR

PLAYABLE_CONTAINERS = (".mp4", ".m4v")
PLAYABLE_VIDEO = ("h264",)
PLAYABLE_PIX = ("yuv420p", "yuvj420p")
PLAYABLE_AUDIO = (None, "aac", "mp3", "opus")
TRANSCODE_MAX_WIDTH = 1280


def find_ffmpeg() -> Optional[str]:
    """The ffmpeg the recorder uses (imageio-ffmpeg's), else one on PATH, else None."""
    try:
        from src.io.video_writer import ffmpeg_exe
        exe = ffmpeg_exe()
    except Exception:
        exe = None
    return exe or shutil.which("ffmpeg")


@dataclass
class Probe:
    codec: Optional[str] = None
    pix_fmt: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    duration_s: Optional[float] = None
    audio: Optional[str] = None


_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):([\d.]+)")
_VIDEO = re.compile(r"Stream #\d+:\d+.*?: Video: (\w+)[^,\n]*, (\w+)")
_SIZE = re.compile(r"Video: .*?, (\d{2,5})x(\d{2,5})")
_FPS = re.compile(r"Video: .*?([\d.]+) fps")
_AUDIO = re.compile(r"Stream #\d+:\d+.*?: Audio: (\w+)")


def parse_probe(text: str) -> Probe:
    """What ``ffmpeg -i <file>`` prints about the first video / audio stream."""
    p = Probe()
    if m := _DURATION.search(text):
        p.duration_s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    if m := _VIDEO.search(text):
        p.codec, p.pix_fmt = m.group(1), m.group(2)
    if m := _SIZE.search(text):
        p.width, p.height = int(m.group(1)), int(m.group(2))
    if m := _FPS.search(text):
        p.fps = float(m.group(1))
    if m := _AUDIO.search(text):
        p.audio = m.group(1)
    return p


def _probe_cv2(path: Path) -> Probe:
    """Without ffmpeg: the codec from OpenCV's FOURCC (pixel format assumed 4:2:0)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii", "replace").lower()
        fps = cap.get(cv2.CAP_PROP_FPS) or None
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        codec = "h264" if fourcc in ("avc1", "h264", "x264") else fourcc.strip("\x00 ") or None
        return Probe(codec=codec, pix_fmt="yuv420p" if codec == "h264" else None,
                     width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None,
                     height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None,
                     fps=fps, duration_s=(frames / fps) if fps and frames else None)
    finally:
        cap.release()


def is_browser_playable(path: Path, probe: Probe) -> bool:
    return (Path(path).suffix.lower() in PLAYABLE_CONTAINERS and probe.codec in PLAYABLE_VIDEO
            and probe.pix_fmt in PLAYABLE_PIX and probe.audio in PLAYABLE_AUDIO)


def cache_path(path: Path) -> Path:
    path = Path(path)
    return path.parent / CACHE_DIR / f"{path.name}.browser.mp4"


class _Job:
    def __init__(self) -> None:
        self.progress = 0.0
        self.error: Optional[str] = None
        self.done = False
        self.thread: Optional[threading.Thread] = None


class MediaCache:
    """Probe results and transcode jobs, shared by the server's threads."""

    def __init__(self, ffmpeg: Optional[str] = "auto") -> None:
        self.ffmpeg = find_ffmpeg() if ffmpeg == "auto" else ffmpeg
        self._lock = threading.Lock()
        self._probes: Dict[Tuple[str, int, int], Probe] = {}
        self._jobs: Dict[str, _Job] = {}

    # ------------------------------------------------------------------ probing
    def probe(self, path: Path) -> Probe:
        path = Path(path)
        st = path.stat()
        key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
        with self._lock:
            if key in self._probes:
                return self._probes[key]
        if self.ffmpeg:
            try:
                out = subprocess.run([self.ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True,
                                     timeout=20, encoding="utf-8", errors="replace")
                probe = parse_probe(out.stderr)
            except (OSError, subprocess.SubprocessError):
                probe = _probe_cv2(path)
        else:
            probe = _probe_cv2(path)
        with self._lock:
            self._probes[key] = probe
        return probe

    def _cache_ready(self, path: Path) -> bool:
        cached = cache_path(path)
        return cached.is_file() and cached.stat().st_mtime >= path.stat().st_mtime

    # ------------------------------------------------------------------ API
    def status(self, path: Path) -> dict:
        """``state``: ``ready`` (serve it) | ``needs_transcode`` | ``transcoding`` | ``unavailable``
        (no ffmpeg, or the transcode failed: ``error`` says why) | ``missing``."""
        path = Path(path)
        if not path.is_file():
            return {"state": "missing", "error": f"{path.name} does not exist"}
        probe = self.probe(path)
        info = {"probe": asdict(probe), "size": path.stat().st_size}
        if is_browser_playable(path, probe):
            return {"state": "ready", "transcoded": False, **info}
        if self._cache_ready(path):
            return {"state": "ready", "transcoded": True, **info}
        with self._lock:
            job = self._jobs.get(str(path.resolve()))
        if job is not None and not job.done:
            return {"state": "transcoding", "progress": round(job.progress, 3), **info}
        if job is not None and job.error:
            return {"state": "unavailable", "error": job.error, **info}
        if not self.ffmpeg:
            return {"state": "unavailable", "error": f"{probe.codec or 'this'} video needs ffmpeg to play in a "
                                                      "browser, and none was found (pip install imageio-ffmpeg)",
                    **info}
        return {"state": "needs_transcode", **info}

    def playable_path(self, path: Path) -> Optional[Path]:
        """The file to serve for ``path``, or None while it is not browser-playable yet."""
        path = Path(path)
        if not path.is_file():
            return None
        if is_browser_playable(path, self.probe(path)):
            return path
        return cache_path(path) if self._cache_ready(path) else None

    def prepare(self, path: Path) -> dict:
        """Start the transcode (once) and return the status."""
        path = Path(path)
        state = self.status(path)
        if state["state"] not in ("needs_transcode", "unavailable") or not self.ffmpeg:
            return state
        key = str(path.resolve())
        with self._lock:
            job = self._jobs.get(key)
            if job is None or job.done:
                job = self._jobs[key] = _Job()
                job.thread = threading.Thread(target=self._transcode, args=(path, job), daemon=True)
                job.thread.start()
        return self.status(path)

    def wait(self, path: Path, timeout: Optional[float] = None) -> dict:
        """Block until a running transcode of ``path`` ends (tests, scripts)."""
        with self._lock:
            job = self._jobs.get(str(Path(path).resolve()))
        if job is not None and job.thread is not None:
            job.thread.join(timeout)
        return self.status(path)

    # ------------------------------------------------------------------ worker
    def _transcode(self, path: Path, job: _Job) -> None:
        target = cache_path(path)
        tmp = target.with_name(target.name + ".part")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            duration = self.probe(path).duration_s or 0.0
            scale = f"scale='trunc(min({TRANSCODE_MAX_WIDTH},iw)/2)*2':-2"
            cmd = [self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1",
                   "-i", str(path), "-map", "0:v:0", "-map", "0:a:0?", "-vf", scale,
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                   "-fps_mode", "passthrough", "-c:a", "aac", "-b:a", "128k",
                   "-movflags", "+faststart", "-f", "mp4", str(tmp)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                    encoding="utf-8", errors="replace")
            err_lines: list = []
            drain = threading.Thread(target=lambda: err_lines.extend(proc.stderr), daemon=True)
            drain.start()
            for line in proc.stdout:
                key, _, value = line.strip().partition("=")
                if key in ("out_time_us", "out_time_ms") and duration > 0 and value.isdigit():
                    job.progress = min(0.99, int(value) / 1e6 / duration)
            code = proc.wait()
            drain.join(5)
            if code != 0:
                raise RuntimeError("ffmpeg failed: " + "".join(err_lines).strip()[-400:])
            os.replace(tmp, target)
            job.progress = 1.0
        except Exception as exc:
            job.error = str(exc) or exc.__class__.__name__
            try:
                tmp.unlink()
            except OSError:
                pass
        finally:
            job.done = True
