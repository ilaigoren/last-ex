"""Plain data objects passed between the pipeline stages.

Every stage of the loop talks to the next one only through these small,
immutable dataclasses. That keeps the stages independent and easy to test:

    VideoSource --FramePacket--> LaneDetector --DetectionResult--> Controller
    Controller --ControlCommand--> CarActuator / DataLogger
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

import numpy as np

WHEEL_LIMIT = 100.0  # internal steering range [-100, +100] (negative = left, positive = right)
SPEED_LIMIT = 100.0  # Speed % range is [0, 100]       (0 = stopped, never reverse)


def clamp(value: float, low: float, high: float) -> float:
    """Keep ``value`` inside ``[low, high]``."""
    return max(low, min(high, value))


@dataclass(frozen=True)
class FramePacket:
    """One camera frame plus where it sits on the source's timeline."""

    image: np.ndarray  # BGR image, H x W x 3
    index: int         # 0-based frame counter
    timestamp: float   # seconds since the source started (video time / sim time / wall time)
    received: Optional[float] = None  # live only: time.monotonic() the frame arrived from the stream


@dataclass(frozen=True)
class BorderView:
    """One frame's lane borders with what the overlay needs to steady them (display only).

    Coordinates are pixels of the detector's small working image; a point of the original frame is
    ``(x * scale, (y + top) * scale)``.
    """

    left: np.ndarray    # (n, 2) x, y, near the car first
    right: np.ndarray
    left_seen: bool     # False: not visible, guessed from the lane's width
    right_seen: bool
    line: np.ndarray    # uint8 mask (0 / 1): thin dark lines
    sheet: np.ndarray   # uint8 mask (0 / 255): the track's sheet
    scale: float
    top: int


@dataclass(frozen=True)
class DetectionResult:
    """What the lane detector saw in one frame.

    Offsets are normalised to [-1, 1]: 0 = lane center is straight ahead,
    +1 = lane center at the right image border, -1 = at the left border.
    """

    found: bool
    offset: float = 0.0             # lane-center offset close to the car
    lookahead_offset: float = 0.0   # lane-center offset further ahead
    confidence: float = 0.0         # 0..1, fraction of scanlines that saw the road
    center_points: Tuple[Tuple[int, int], ...] = ()  # (x, y) pixels in the ORIGINAL frame
    roi_top: int = 0                # first ROI row in the original frame (for drawing)
    # Light-track corridor tracker only (0 / empty elsewhere, so the dark theme is unchanged):
    # curvature: a sharp turn ahead, -1 (hard left) .. +1 (hard right), stronger the nearer it is;
    # left/right_points: the lane borders (x, y) in the ORIGINAL frame, near the car first.
    curvature: float = 0.0
    left_points: Tuple[Tuple[int, int], ...] = ()
    right_points: Tuple[Tuple[int, int], ...] = ()
    borders: Optional[BorderView] = field(default=None, compare=False, repr=False)  # for the overlay

    @property
    def heading(self) -> float:
        """How much the lane bends between the near and far point (>0 = bends right)."""
        return self.lookahead_offset - self.offset

    @classmethod
    def lost(cls, roi_top: int = 0) -> "DetectionResult":
        return cls(found=False, roi_top=roi_top)


@dataclass(frozen=True)
class ControlCommand:
    """Steering and throttle in human-friendly percentages.

    Values are clamped on construction, so a ControlCommand can never ask for
    more than full lock or for reverse driving: a negative speed becomes 0 (stop).

    The only exception is the cockpit's MANUAL reverse (``ControlCommand.reverse``), which sets
    ``manual_reverse``; only then may ``speed`` be negative (down to -100). The controller never
    sets it, and an actuator still sends reverse only when the caller also passes
    ``allow_reverse=True`` (see ``actuators.command_to_bytes``), which only MANUAL mode does.

    ``wheel`` is signed (easy steering math: 0 = straight). People see the
    assignment's scale instead, ``wheel_percent``: 0 % = full left,
    50 % = straight, 100 % = full right (so 55 % is "a bit right of forward").

    ``throttle_cut`` (0 = none) takes up to that many bytes off the real car's steering throttle
    boost (``RCConfig.steer_throttle_boost``): the controller's turn slow-down. It never takes more
    than the boost itself, so the throttle never falls below what a straight gets at that speed.
    """

    wheel: float  # -100 (full left) .. 0 (straight) .. +100 (full right)
    speed: float  # 0 (stop) .. 100 (full forward); -100 .. 0 only with manual_reverse
    manual_reverse: bool = False  # set only by the cockpit's MANUAL reverse (S / Down / the down button)
    throttle_cut: int = 0  # bytes off the steering throttle boost (0..32), see above

    def __post_init__(self) -> None:
        object.__setattr__(self, "wheel", clamp(float(self.wheel), -WHEEL_LIMIT, WHEEL_LIMIT))
        low = -SPEED_LIMIT if self.manual_reverse else 0.0
        object.__setattr__(self, "speed", clamp(float(self.speed), low, SPEED_LIMIT))
        object.__setattr__(self, "throttle_cut", int(clamp(round(float(self.throttle_cut)), 0, 0x20)))

    @property
    def wheel_percent(self) -> float:
        """Steering on the assignment's scale: 0 = full left, 50 = straight, 100 = full right."""
        return 50.0 + self.wheel / 2.0

    @classmethod
    def from_wheel_percent(cls, wheel_percent: float, speed: float) -> "ControlCommand":
        return cls(wheel=(wheel_percent - 50.0) * 2.0, speed=speed)

    @classmethod
    def stop(cls) -> "ControlCommand":
        return cls(wheel=0.0, speed=0.0)

    @classmethod
    def reverse(cls, wheel: float, speed: float) -> "ControlCommand":
        """MANUAL reverse at ``|speed|`` % (cockpit only; the controller never builds one)."""
        return cls(wheel=wheel, speed=-abs(speed), manual_reverse=True)

    @property
    def reversing(self) -> bool:
        return self.manual_reverse and self.speed < 0.0


@dataclass
class RaceMetrics:
    """Summary of one run (used by the benchmark and the results report)."""

    name: str = ""
    duration_s: float = 0.0
    frames: int = 0
    laps: int = 0
    clean_laps: int = 0
    lap_times_s: list = field(default_factory=list)
    off_track_events: int = 0
    off_track_time_s: float = 0.0
    mean_abs_lateral_error_m: float = 0.0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    smoothness: float = 0.0  # mean |change in wheel %| per frame (lower = smoother)
    lost_frames: int = 0

    @property
    def best_lap_s(self) -> float:
        return min(self.lap_times_s) if self.lap_times_s else float("nan")

    @property
    def passed(self) -> bool:
        """Course pass bar: at least one full lap within the run, never off-track."""
        return self.laps >= 1 and self.off_track_events == 0 and self.best_lap_s < 60.0

    def as_dict(self) -> dict:
        data = asdict(self)
        data["best_lap_s"] = self.best_lap_s
        data["passed"] = self.passed
        return data
