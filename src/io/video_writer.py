"""MP4 writer for the recorded runs: small, web-playable H.264 with exact frame sync.

* Frames wider than ``max_width`` (default 960 px) are scaled down, keeping the aspect
  ratio: 1920x1080 -> 960x540, while 848x478 or 640x360 stay as they are. Both sides are
  kept even, which H.264 in yuv420p requires.
* With ``imageio-ffmpeg`` installed (it ships its own ffmpeg binary), frames are piped
  raw into ``libx264 -crf 28 -pix_fmt yuv420p -movflags +faststart``: ~5 MB for 35 s of 1080p
  footage,
  and it plays in browsers and in GitHub's web UI.
* Without it, OpenCV's ``mp4v`` writer is used (bigger, not playable in browsers) and a
  warning says so once.

Frame sync with ``log.csv`` is the hard requirement: the input rate is the source FPS and
``-fps_mode passthrough`` stops ffmpeg from ever dropping or duplicating a frame, so the
file has exactly one video frame per ``write()`` call, at exactly that FPS.
"""

from __future__ import annotations

import os
import subprocess
import warnings
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

MAX_WIDTH = 960
# libx264 quality: lower = better and bigger. Measured on the 1080p hand-held videos at 960x540:
# CRF 26 -> 5.5-6.7 MB per file, 28 -> 4.4-5.4 MB (the HUD text stays sharp). 28 keeps them ~5 MB.
CRF = 28
PRESET = "veryfast"      # ~4x faster than "medium" for ~3 % bigger files: keeps live mode light

_warned = False


def ffmpeg_exe() -> Optional[str]:
    """Path of the ffmpeg binary bundled with imageio-ffmpeg, or None if it is missing."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # not installed, or no binary for this platform
        return None


def _detached_from_ctrl_c() -> dict:
    """Popen arguments that keep a child process from receiving the console's Ctrl+C."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def output_size(width: int, height: int, max_width: int = MAX_WIDTH) -> Tuple[int, int]:
    """(width, height) capped at ``max_width`` with the same aspect ratio, both even."""
    if width > max_width:
        height = height * max_width / width
        width = max_width
    return max(2, int(width) // 2 * 2), max(2, int(round(height)) // 2 * 2)


class VideoWriter:
    """``write(frame)`` per frame, then ``release()``. The size comes from the first frame."""

    def __init__(self, path: str, fps: float, max_width: int = MAX_WIDTH, crf: int = CRF,
                 preset: str = PRESET, use_ffmpeg: bool = True) -> None:
        self.path = Path(path)
        self.fps = float(fps)
        self.max_width = max_width
        self.crf = crf
        self.preset = preset
        self._exe = ffmpeg_exe() if use_ffmpeg else None
        self.codec = "h264" if self._exe else "mp4v"
        self.size: Optional[Tuple[int, int]] = None
        self.frames = 0
        self._proc: Optional[subprocess.Popen] = None
        self._cv: Optional[cv2.VideoWriter] = None

    def write(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self.size is None:
            self.size = output_size(w, h, self.max_width)
            self._open()
        if (w, h) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        if self._proc is not None:
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            except (BrokenPipeError, OSError) as exc:
                raise IOError(f"ffmpeg stopped while writing {self.path}: {self._stderr()}") from exc
        else:
            self._cv.write(frame)
        self.frames += 1

    def release(self) -> None:
        """Finish the file. Always reaps ffmpeg and closes its pipes, even if it failed."""
        if self._proc is not None:
            proc, self._proc = self._proc, None
            try:
                proc.stdin.close()  # EOF: ffmpeg flushes the last frames and writes the index
            except OSError:
                pass  # ffmpeg already exited; its exit code and stderr say why
            try:
                code = proc.wait()
                error = proc.stderr.read().decode(errors="replace") if code != 0 else ""
            finally:
                if proc.poll() is None:  # interrupted while waiting: don't leave it running
                    proc.kill()
                    proc.wait()
                proc.stderr.close()
            if code != 0:
                raise IOError(f"ffmpeg failed to write {self.path}: {error}")
        if self._cv is not None:
            self._cv.release()
            self._cv = None

    # ------------------------------------------------------------------ internals
    def _open(self) -> None:
        w, h = self.size
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._exe is not None:
            cmd = [self._exe, "-y", "-loglevel", "error",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-framerate", f"{self.fps:.6f}",
                   "-i", "-",
                   "-c:v", "libx264", "-preset", self.preset, "-crf", str(self.crf),
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-fps_mode", "passthrough",
                   "-an", str(self.path)]
            # stderr only ever gets error lines (-loglevel error), so the pipe cannot fill up.
            # ffmpeg runs in its own process group: Ctrl+C (the live-mode emergency stop) must
            # reach only Python, which then closes the pipe cleanly. Otherwise ffmpeg aborts
            # too, truncating the recording and breaking its sync with log.csv.
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE, **_detached_from_ctrl_c())
            return
        global _warned
        if not _warned:
            _warned = True
            warnings.warn("imageio-ffmpeg is not installed: writing mp4v videos (larger, not playable in "
                          "browsers/GitHub). `pip install imageio-ffmpeg` for small H.264 files.",
                          RuntimeWarning, stacklevel=3)
        self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if not self._cv.isOpened():
            raise IOError(f"cannot open video writer for {self.path}")

    def _stderr(self) -> str:
        try:
            self._proc.wait(timeout=5)
            return self._proc.stderr.read().decode(errors="replace")
        except Exception:
            return "(no error output)"
