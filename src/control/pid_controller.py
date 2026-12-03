"""PID steering + adaptive speed controller.

Steering
    error = near_weight * offset + far_weight * lookahead_offset   (both in [-1, 1])
    wheel = kp * error + ki * integral(error) + kd * d(error)/dt   (in Wheel %)
The far point lets the car start turning *before* the curve, the near point
keeps it centered. The wheel is then limited to +-100 % and to a maximum
change per second (smooth steering, kinder to the servo).

Speed
    Fast on straights, slower when steering hard, crawl when the lane is
    lost, and stop if it stays lost. Speed is never negative: no reverse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.interfaces.controller import Controller
from src.models.data_models import WHEEL_LIMIT, ControlCommand, DetectionResult, clamp


@dataclass
class PIDConfig:
    # Defaults found by `python main.py tune` (random search, validated on held-out tracks).
    kp: float = 135.0
    ki: float = 0.0
    kd: float = 14.0
    near_weight: float = 0.55
    far_weight: float = 0.45
    integral_limit: float = 0.5       # anti wind-up, in error*seconds
    max_wheel_rate: float = 600.0     # Wheel % per second
    max_speed: float = 85.0           # Speed % on a straight
    min_speed: float = 37.0           # Speed % at full steering lock
    lost_speed: float = 15.0          # Speed % while the lane is briefly lost
    lost_timeout_s: float = 0.6       # stop after the lane is lost for this long
    min_confidence: float = 0.25      # detections below this count as "lost"


class PIDController(Controller):
    """Classic PID on the lane-center error with a speed schedule."""

    def __init__(self, config: Optional[PIDConfig] = None) -> None:
        self.config = config or PIDConfig()
        self.reset()

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error: Optional[float] = None
        self._wheel = 0.0
        self._lost_time = 0.0

    def compute_controls(self, detection: DetectionResult, dt: float) -> ControlCommand:
        cfg = self.config
        dt = max(float(dt), 1e-3)

        if not detection.found or detection.confidence < cfg.min_confidence:
            # Keep the last steering (the lane probably went out of view on the
            # side we were already turning to) and slow down; stop if it lasts.
            self._lost_time += dt
            # Forget the old error: when the lane comes back the D term must not
            # compare it with a stale value (that would kick the steering).
            self._prev_error = None
            self._integral *= 0.9
            speed = cfg.lost_speed if self._lost_time < cfg.lost_timeout_s else 0.0
            return ControlCommand(wheel=self._wheel, speed=speed)
        self._lost_time = 0.0

        error = cfg.near_weight * detection.offset + cfg.far_weight * detection.lookahead_offset
        self._integral = clamp(self._integral + error * dt, -cfg.integral_limit, cfg.integral_limit)
        derivative = 0.0 if self._prev_error is None else (error - self._prev_error) / dt
        self._prev_error = error

        target = cfg.kp * error + cfg.ki * self._integral + cfg.kd * derivative
        target = clamp(target, -WHEEL_LIMIT, WHEEL_LIMIT)
        max_step = cfg.max_wheel_rate * dt
        self._wheel = clamp(target, self._wheel - max_step, self._wheel + max_step)

        steer_ratio = abs(self._wheel) / WHEEL_LIMIT
        speed = cfg.max_speed - (cfg.max_speed - cfg.min_speed) * steer_ratio
        return ControlCommand(wheel=self._wheel, speed=speed)
