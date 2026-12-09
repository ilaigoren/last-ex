"""Concrete video sources: recorded file, simulator, and the car's live RTSP stream."""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from src.interfaces.video_source import VideoSource
from src.models.data_models import FramePacket
from src.simulation.fpv_simulator import FPVSimulator

# Defaults from the course starter code (reference/beginner_car_control.py)
DEFAULT_RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"


class FileVideoSource(VideoSource):
    """Reads a recorded video file frame by frame.

    Timestamps follow the *video* timeline (frame_index / fps), so the CSV log
    stays in sync with the original video no matter how fast we process it.
    """

    def __init__(self, path: str, max_frames: Optional[int] = None) -> None:
        self.path = path
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = fps if fps and fps > 1 else 25.0
        self._index = 0
        self._max_frames = max_frames
        self._active = True

    def read_frame(self) -> Optional[FramePacket]:
        if not self._active:
            return None
        if self._max_frames is not None and self._index >= self._max_frames:
            self._active = False
            return None
        ok, frame = self._cap.read()
        if not ok:
            self._active = False
            return None
        packet = FramePacket(image=frame, index=self._index, timestamp=self._index / self._fps)
        self._index += 1
        return packet

    def get_fps(self) -> float:
        return self._fps

    def frame_count(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def is_active(self) -> bool:
        return self._active

    def release(self) -> None:
        self._active = False
        self._cap.release()


class SimVideoSource(VideoSource):
    """Frames rendered by the FPV simulator.

    Each ``read_frame`` first advances the simulation by one frame period
    (using the last command the SimActuator gave it) and then renders.
    """

    def __init__(self, simulator: FPVSimulator, duration_s: float = 60.0) -> None:
        self.sim = simulator
        self.duration_s = duration_s
        self._fps = simulator.camera.fps
        self._index = 0
        self._active = True

    def read_frame(self) -> Optional[FramePacket]:
        if not self._active:
            return None
        if self._index > 0:
            self.sim.step(1.0 / self._fps)
        if self.sim.stats.time_s >= self.duration_s - 1e-9 and self._index > 0:
            self._active = False
            return None
        packet = FramePacket(image=self.sim.render(), index=self._index, timestamp=self.sim.stats.time_s)
        self._index += 1
        return packet

    def get_fps(self) -> float:
        return self._fps

    def is_active(self) -> bool:
        return self._active

    def release(self) -> None:
        self._active = False


class LiveStreamVideoSource(VideoSource):
    """The car's live camera over RTSP (or any URL / webcam index OpenCV accepts).

    A background thread keeps reading so we always process the *newest* frame:
    on WiFi, OpenCV otherwise queues old frames and the car reacts to the past.
    """

    def __init__(self, url: str = DEFAULT_RTSP_URL, fps_hint: float = 25.0,
                 timeout_s: float = 5.0) -> None:
        self.url = url
        self.timeout_s = timeout_s
        source = int(url) if isinstance(url, str) and url.isdigit() else url
        self._cap = cv2.VideoCapture(source)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            self._cap.release()
            raise ConnectionError(
                f"cannot open stream {url}. Is the computer on the car's WiFi? "
                "Try the URL in VLC (Media > Open Network Stream) first."
            )
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._fps = fps if fps and 1 < fps < 121 else fps_hint
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._last_returned_id = 0
        self._index = 0
        self._start = time.monotonic()
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        failures = 0
        try:
            while self._running:
                ok, frame = self._cap.read()
                if not ok:
                    failures += 1
                    if failures > 50:  # ~ a few seconds of silence: give up
                        self._running = False
                    time.sleep(0.02)
                    continue
                failures = 0
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
        finally:
            # Only this thread touches the capture once it runs: releasing it from another
            # thread while read() is blocked on a dead RTSP stream can crash OpenCV.
            self._cap.release()

    def read_frame(self) -> Optional[FramePacket]:
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame is not None and self._frame_id != self._last_returned_id:
                    self._last_returned_id = self._frame_id
                    packet = FramePacket(self._frame, self._index, time.monotonic() - self._start)
                    self._index += 1
                    return packet
            if not self._running:
                return None
            time.sleep(0.002)
        self._running = False  # stream stalled
        return None

    def get_fps(self) -> float:
        return self._fps

    def is_active(self) -> bool:
        return self._running

    def release(self) -> None:
        """Stop the reader; it releases the capture as soon as its current read() returns."""
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
