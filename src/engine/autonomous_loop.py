"""The real-time control loop.

    read frame -> detect lane -> compute controls -> send to car -> draw + log

Every part is injected through its interface (Dependency Injection), so the
same loop drives a recorded video, the simulator or the real car - only the
objects passed in change.
"""

from __future__ import annotations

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


class AutonomousLoop:
    def __init__(self, source: VideoSource, detector: LaneDetector, controller: Controller,
                 actuator: CarActuator, renderer: Optional[OverlayRenderer] = None,
                 logger: Optional[DataLogger] = None, display: bool = False,
                 on_frame: Optional[FrameCallback] = None) -> None:
        self.source = source
        self.detector = detector
        self.controller = controller
        self.actuator = actuator
        self.renderer = renderer
        self.logger = logger
        self.display = display
        self.on_frame = on_frame
        self.stats = LoopStats()

    def run(self, max_frames: Optional[int] = None) -> LoopStats:
        """Run until the source ends, ``max_frames`` is reached or 'q' is pressed."""
        stats = self.stats
        fallback_dt = 1.0 / max(self.source.get_fps(), 1.0)
        prev_time: Optional[float] = None
        started = time.perf_counter()
        try:
            while max_frames is None or stats.frames < max_frames:
                packet = self.source.read_frame()
                if packet is None:
                    break
                t0 = time.perf_counter()
                detection = self.detector.detect(packet.image)
                dt = fallback_dt if prev_time is None else max(packet.timestamp - prev_time, 1e-3)
                prev_time = packet.timestamp
                command = self.controller.compute_controls(detection, dt)
                self.actuator.send_command(command)
                stats.latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                stats.frames += 1
                stats.lost_frames += int(not detection.found)
                stats.wheels.append(command.wheel)
                stats.speeds.append(command.speed)
                if self.on_frame is not None:
                    self.on_frame(packet, detection, command)

                overlay = None
                if self.renderer is not None and (self.logger is not None or self.display):
                    overlay = self.renderer.render(packet.image, detection, command)
                if self.logger is not None:
                    self.logger.log(packet, command, overlay)
                if self.display and overlay is not None:
                    cv2.imshow("Autonomous FPV - press Q to quit", _fit_to_screen(overlay))
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
        finally:
            # Whatever happens (end of video, error, Ctrl+C): leave the car stopped.
            self.actuator.stop()
            stats.wall_time_s = time.perf_counter() - started
            if self.logger is not None:
                self.logger.close()
            self.source.release()
            if self.display:
                cv2.destroyAllWindows()
        return stats


def _fit_to_screen(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    return cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
