"""Records a run: original video, overlay video and a CSV of the commands.

CSV format (one row per processed frame, synchronised with the videos):

    time,frame,wheel,speed
    0.000,0,50.0,40.0
    0.040,1,51.8,39.3

* ``time``  - seconds on the source timeline (video time / sim time / live wall time)
* ``frame`` - frame index, identical to the frame number in both videos
* ``wheel`` - steering in % (0 = full left, 50 = straight, 100 = full right)
* ``speed`` - throttle in % (0 = stop, 100 = full forward; negative only while the cockpit's
  MANUAL reverse drives, -100 = full reverse - never from the autopilot)

Videos are small, web-playable H.264 capped at 960 px wide (see ``video_writer``),
with exactly one video frame per CSV row in both files.

Writing video is slow, so frames go into a queue and a background thread
encodes them. The control loop never waits for the disk (unless the queue is
full, in which case it blocks briefly instead of dropping frames - dropping
would break the frame <-> CSV synchronisation).
"""

from __future__ import annotations

import csv
import queue
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.io.video_writer import MAX_WIDTH, VideoWriter
from src.models.data_models import ControlCommand, FramePacket

CSV_HEADER = ["time", "frame", "wheel", "speed"]
_STOP = object()


class DataLogger:
    def __init__(self, output_dir: str, fps: float, save_original: bool = True,
                 save_overlay: bool = True, queue_size: int = 32,
                 video_scale: float = 1.0, max_width: int = MAX_WIDTH) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.save_original = save_original
        self.save_overlay = save_overlay
        self.video_scale = video_scale
        self.max_width = max_width
        self.csv_path = self.output_dir / "log.csv"
        self.original_path = self.output_dir / "original.mp4"
        self.overlay_path = self.output_dir / "overlay.mp4"
        self.rows_written = 0
        self._queue: "queue.Queue" = queue.Queue(maxsize=queue_size)
        self._writers: dict = {}
        self._error: Optional[BaseException] = None
        self._csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(CSV_HEADER)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._closed = False

    # ------------------------------------------------------------------ API
    def log(self, packet: FramePacket, command: ControlCommand,
            overlay: Optional[np.ndarray] = None) -> None:
        """Queue one frame's record. Cheap: the heavy work happens in the worker."""
        if self._error is not None:
            raise RuntimeError("data logger failed") from self._error
        original = packet.image if self.save_original else None
        overlay = overlay if self.save_overlay else None
        self._queue.put((packet.timestamp, packet.index, command.wheel_percent, command.speed, original, overlay))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(_STOP)
        self._thread.join()
        for writer in self._writers.values():
            try:
                writer.release()
            except BaseException as exc:  # e.g. ffmpeg failed: still close the rest
                self._error = self._error or exc
        self._csv_file.close()
        if self._error is not None:
            raise RuntimeError("data logger failed") from self._error

    def __enter__(self) -> "DataLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -------------------------------------------------------------- worker
    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            if self._error is not None:
                continue  # keep draining so producers never block forever
            try:
                t, idx, wheel, speed, original, overlay = item
                self._csv.writerow([f"{t:.3f}", idx, f"{wheel:.1f}", f"{speed:.1f}"])
                self.rows_written += 1
                if original is not None:
                    self._write("original", self.original_path, original)
                if overlay is not None:
                    self._write("overlay", self.overlay_path, overlay)
            except BaseException as exc:  # surfaced to the caller on the next log()/close()
                self._error = exc

    def _write(self, key: str, path: Path, frame: np.ndarray) -> None:
        if self.video_scale != 1.0:
            frame = cv2.resize(frame, None, fx=self.video_scale, fy=self.video_scale,
                               interpolation=cv2.INTER_AREA)
        writer = self._writers.get(key)
        if writer is None:
            writer = self._writers[key] = VideoWriter(str(path), self.fps, max_width=self.max_width)
        writer.write(frame)
