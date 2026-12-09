"""The real-time control loop.

    read frame -> detect lane -> compute controls -> send to car -> draw + log

Every part is injected through its interface (Dependency Injection), so the
same loop drives a recorded video, the simulator or the real car - only the
objects passed in change.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import cv2
import numpy as np

from src.interfaces.car_actuator import CarActuator
from src.interfaces.controller import Controller
from src.interfaces.lane_detector import LaneDetector
from src.interfaces.video_source import VideoSource
from src.io.data_logger import DataLogger
from src.io.overlay_renderer import OverlayRenderer
from src.models.data_models import ControlCommand, DetectionResult, FramePacket


@dataclass
class LoopStats:
    frames: int = 0
    lost_frames: int = 0
    latencies_ms: List[float] = field(default_factory=list)  # frame in -> command out
    wheels: List[float] = field(default_factory=list)
    speeds: List[float] = field(default_factory=list)
    wall_time_s: float = 0.0

    @property
    def mean_latency_ms(self) -> float:
        return float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0

    @property
    def p95_latency_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0.0

    @property
    def processing_fps(self) -> float:
        return self.frames / self.wall_time_s if self.wall_time_s > 0 else 0.0

    @property
    def smoothness(self) -> float:
        """Mean absolute change of the wheel between frames (lower = smoother)."""
        return float(np.mean(np.abs(np.diff(self.wheels)))) if len(self.wheels) > 1 else 0.0


FrameCallback = Callable[[FramePacket, DetectionResult, ControlCommand], None]
# Decides the command to drive (e.g. the cockpit: AUTO / MANUAL / E-STOP), SENDS it to the
# actuator itself and returns what it sent.
Pilot = Callable[[ControlCommand, DetectionResult], ControlCommand]


class AutonomousLoop:
    def __init__(self, source: VideoSource, detector: LaneDetector, controller: Controller,
                 actuator: CarActuator, renderer: Optional[OverlayRenderer] = None,
                 logger: Optional[DataLogger] = None, display: bool = False,
                 on_frame: Optional[FrameCallback] = None, realtime: bool = False,
                 hud: Optional[Callable[[], List[str]]] = None, pilot: Optional[Pilot] = None,
                 on_overlay: Optional[Callable[[np.ndarray], None]] = None,
                 stop_event: Optional[threading.Event] = None) -> None:
        """``realtime``: with ``display``, show frames at the source's FPS (1x speed) instead of
        as fast as the CPU allows. Has no effect without ``display`` - headless runs never sleep.
        ``hud``: extra overlay text per frame (live mode: stream fps and delay).
        ``pilot``: sends the command in place of the loop (the cockpit GUI: manual driving,
        E-STOP); the command it returns is the one logged. ``on_overlay``: gets every rendered
        overlay frame (the cockpit's video panel). ``stop_event``: set it to end the run."""
        self.source = source
        self.detector = detector
        self.controller = controller
        self.actuator = actuator
        self.renderer = renderer
        self.logger = logger
        self.display = display
        self.on_frame = on_frame
        self.realtime = realtime
        self.hud = hud
        self.pilot = pilot
        self.on_overlay = on_overlay
        self.stop_event = stop_event
        self.stats = LoopStats()

    def run(self, max_frames: Optional[int] = None) -> LoopStats:
        """Run until the source ends, ``max_frames`` is reached or 'q' is pressed."""
        stats = self.stats
        fallback_dt = 1.0 / max(self.source.get_fps(), 1.0)
        prev_time: Optional[float] = None
        started = time.perf_counter()
        pacer = _RealTimePacer(fallback_dt) if (self.display and self.realtime) else None
        try:
            while max_frames is None or stats.frames < max_frames:
                if self.stop_event is not None and self.stop_event.is_set():
                    break
                packet = self.source.read_frame()
                if packet is None:
                    break
                t0 = time.perf_counter()
                detection = self.detector.detect(packet.image)
                dt = fallback_dt if prev_time is None else max(packet.timestamp - prev_time, 1e-3)
                prev_time = packet.timestamp
                command = self.controller.compute_controls(detection, dt)
                if self.pilot is None:
                    self.actuator.send_command(command)
                else:
                    command = self.pilot(command, detection)  # sent by the pilot
                stats.latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                stats.frames += 1
                stats.lost_frames += int(not detection.found)
                stats.wheels.append(command.wheel)
                stats.speeds.append(command.speed)
                if self.on_frame is not None:
                    self.on_frame(packet, detection, command)

                overlay = None
                if self.renderer is not None and (self.logger is not None or self.display
                                                  or self.on_overlay is not None):
                    extra = self.hud() if self.hud is not None else None
                    overlay = self.renderer.render(packet.image, detection, command, extra)
                if self.logger is not None:
                    self.logger.log(packet, command, overlay)
                if self.on_overlay is not None and overlay is not None:
                    self.on_overlay(overlay)
                if self.display and overlay is not None:
                    cv2.imshow("Autonomous FPV - press Q to quit", _fit_to_screen(overlay))
                    delay_ms = pacer.delay_ms() if pacer is not None else 1
                    if (cv2.waitKey(delay_ms) & 0xFF) in (ord("q"), 27):
                        break
        finally:
            # Whatever happens (end of video, error, Ctrl+C): leave the car stopped - first,
            # before anything else can fail. The nested finally blocks make every cleanup step
            # run even if an earlier one raises (e.g. the video encoder failed).
            try:
                self.actuator.stop()
            finally:
                stats.wall_time_s = time.perf_counter() - started
                try:
                    if self.logger is not None:
                        self.logger.close()
                finally:
                    try:
                        self.source.release()
                    finally:
                        if self.display:
                            cv2.destroyAllWindows()
        return stats


class _RealTimePacer:
    """Says how long to wait so frame *n* is shown at ``start + n * period`` (1x speed).

    The schedule is absolute, so the time spent processing each frame is absorbed and
    waitKey's coarse timing does not accumulate drift. If the loop falls far behind
    (e.g. the window was dragged), the schedule restarts instead of racing to catch up.
    """

    def __init__(self, period_s: float, clock: Callable[[], float] = time.perf_counter,
                 max_lag_frames: int = 5) -> None:
        self.period_s = period_s
        self.clock = clock
        self.max_lag_s = max_lag_frames * period_s
        self.next_deadline: Optional[float] = None

    def delay_ms(self) -> int:
        now = self.clock()
        if self.next_deadline is None or now - self.next_deadline > self.max_lag_s:
            self.next_deadline = now  # first frame, or hopelessly late: restart the schedule
        self.next_deadline += self.period_s
        # waitKey(0) would block forever, so always wait at least 1 ms (also keeps Q/ESC responsive).
        return max(1, int(round((self.next_deadline - now) * 1000.0)))


def _fit_to_screen(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
