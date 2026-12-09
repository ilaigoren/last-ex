"""Concrete video sources: recorded file, simulator, and the car's live RTSP stream."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Deque, Dict, List, Optional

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


class RealTimeVideoSource(VideoSource):
    """Hands out another source's frames at that source's fps (1x speed).

    The simulator renders faster than real time; in the cockpit window it must run like a
    camera, so you can drive it by hand. If the reader falls far behind, the schedule restarts
    instead of racing to catch up.
    """

    def __init__(self, inner: VideoSource, clock=time.monotonic, sleep=time.sleep) -> None:
        self.inner = inner
        self.clock, self.sleep = clock, sleep
        self._period = 1.0 / max(inner.get_fps(), 1.0)
        self._next: Optional[float] = None

    def read_frame(self) -> Optional[FramePacket]:
        now = self.clock()
        if self._next is None or now - self._next > 5 * self._period:
            self._next = now
        elif self._next > now:
            self.sleep(self._next - now)
        self._next += self._period
        return self.inner.read_frame()

    def get_fps(self) -> float:
        return self.inner.get_fps()

    def is_active(self) -> bool:
        return self.inner.is_active()

    def release(self) -> None:
        self.inner.release()


# FFmpeg options for a low-latency network stream (OpenCV reads them from this environment
# variable when it opens the capture): no input buffering, low-delay decoding, a small probe
# and at most 0.1 s of RTP re-ordering wait. ``rtsp_transport`` is added only when asked for:
# by default FFmpeg tries UDP (lowest latency) and falls back to TCP itself, like the starter code.
LOW_LATENCY_FFMPEG_OPTIONS = "fflags;nobuffer|flags;low_delay|probesize;32768|max_delay;100000"
RTSP_TRANSPORTS = ("auto", "udp", "tcp")


def low_latency_options(transport: str = "auto") -> str:
    if transport not in RTSP_TRANSPORTS:
        raise ValueError(f"rtsp transport must be one of {RTSP_TRANSPORTS}, not '{transport}'")
    extra = "" if transport == "auto" else f"rtsp_transport;{transport}|"
    return extra + LOW_LATENCY_FFMPEG_OPTIONS


def _open_capture(url, transport: str = "auto") -> cv2.VideoCapture:
    """Open a webcam index, a file, or a network URL (the latter with low-latency options).

    A user-set OPENCV_FFMPEG_CAPTURE_OPTIONS wins; ours is removed again after opening.
    """
    if isinstance(url, int) or "://" not in str(url):
        return cv2.VideoCapture(url)
    key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    previous = os.environ.get(key)
    if previous is None:
        os.environ[key] = low_latency_options(transport)
    try:
        return cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    finally:
        if previous is None:
            os.environ.pop(key, None)


class LiveStreamVideoSource(VideoSource):
    """The car's live camera over RTSP (or any URL / webcam index OpenCV accepts).

    A background thread reads every frame as soon as it arrives (draining FFmpeg's queue) and
    keeps only the newest, so we always process the *newest* frame: on WiFi, OpenCV otherwise
    queues old frames and the car reacts to the past. ``stats()`` measures how fresh they are.
    """

    def __init__(self, url: str = DEFAULT_RTSP_URL, fps_hint: float = 25.0,
                 timeout_s: float = 5.0, transport: str = "auto", measure_fps_s: float = 2.0) -> None:
        self.url = url
        self.timeout_s = timeout_s
        source = int(url) if isinstance(url, str) and url.isdigit() else url
        self.network = isinstance(source, str) and "://" in source
        self._cap = _open_capture(source, transport)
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
        # stream statistics (written by the reader thread, read under the lock)
        self._arrival = 0.0                 # monotonic time the newest frame arrived
        self._arrivals: Deque[float] = deque(maxlen=50)
        self._pts_base: Optional[float] = None  # min of (arrival - pts): the least-delayed frame
        self._buffer_lag_s: Optional[float] = None
        self._frame_age_s = 0.0
        self.skipped_frames = 0             # frames that arrived but were never processed
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        if self.network and measure_fps_s > 0:
            self._measure_fps(measure_fps_s)

    def _measure_fps(self, max_wait_s: float, skip_s: float = 0.4, window_s: float = 0.8) -> None:
        """Real frame rate of the stream (cameras often report 30 but send 25), so the
        recording plays at the right speed. Keeps the reported value if it can't tell.

        On connect FFmpeg hands over a burst of buffered frames (~350 fps on the real car), so
        the first ``skip_s`` after the first frame are ignored, then ``window_s`` is measured.
        """
        deadline = time.monotonic() + max_wait_s
        first = None
        while time.monotonic() < deadline and self._running:
            with self._lock:
                arrivals = list(self._arrivals)
            if arrivals and first is None:
                first = arrivals[0]
            if first is not None and time.monotonic() >= first + skip_s + window_s:
                break
            time.sleep(0.01)
        with self._lock:
            steady = [t for t in self._arrivals if first is not None and t >= first + skip_s]
        if len(steady) >= 5 and steady[-1] > steady[0]:
            measured = (len(steady) - 1) / (steady[-1] - steady[0])
            if 5.0 <= measured <= 61.0:
                self._fps = measured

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
                now = time.monotonic()
                pts_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC) if self.network else 0.0
                with self._lock:
                    if self._frame_id != self._last_returned_id and self._frame is not None:
                        self.skipped_frames += 1
                    self._frame = frame
                    self._frame_id += 1
                    self._arrival = now
                    self._arrivals.append(now)
                    if pts_ms and pts_ms > 0:
                        # Wall-clock time minus stream time: it grows when frames pile up in a
                        # buffer. Relative to the least-delayed frame so far (the fixed camera /
                        # encoder delay is invisible here; this shows extra, growing delay).
                        lag = now - pts_ms / 1000.0
                        self._pts_base = lag if self._pts_base is None else min(self._pts_base, lag)
                        self._buffer_lag_s = lag - self._pts_base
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
                    now = time.monotonic()
                    self._frame_age_s = now - self._arrival
                    packet = FramePacket(self._frame, self._index, now - self._start)
                    self._index += 1
                    return packet
            if not self._running:
                return None
            time.sleep(0.002)
        self._running = False  # stream stalled
        return None

    # ------------------------------------------------------------------ statistics
    @property
    def stream_fps(self) -> Optional[float]:
        """Frames per second actually arriving (over the last ~2 s), None until known."""
        with self._lock:
            arrivals = list(self._arrivals)
        if len(arrivals) < 3 or arrivals[-1] <= arrivals[0]:
            return None
        return (len(arrivals) - 1) / (arrivals[-1] - arrivals[0])

    def stats(self) -> Dict[str, Optional[float]]:
        """``stream_fps``, ``frame_age_ms`` (how long the newest frame waited for the loop),
        ``buffer_lag_ms`` (extra delay that built up in the stream buffer) and ``skipped``."""
        fps = self.stream_fps
        with self._lock:
            lag = self._buffer_lag_s
            return {"stream_fps": fps, "frame_age_ms": self._frame_age_s * 1000.0,
                    "buffer_lag_ms": None if lag is None else lag * 1000.0,
                    "skipped": float(self.skipped_frames)}

    def hud_lines(self) -> List[str]:
        st = self.stats()
        fps = "?" if st["stream_fps"] is None else f"{st['stream_fps']:.0f}"
        lag = "n/a" if st["buffer_lag_ms"] is None else f"+{st['buffer_lag_ms']:.0f} ms"
        return [f"Stream {fps} fps", f"Age {st['frame_age_ms']:.0f} ms", f"Buffer {lag}"]

    def get_fps(self) -> float:
        return self._fps

    def is_active(self) -> bool:
        return self._running

    def release(self) -> None:
        """Stop the reader; it releases the capture as soon as its current read() returns."""
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
