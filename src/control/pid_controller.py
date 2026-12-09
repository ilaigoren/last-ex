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

Real-car extras (all OFF by default, so the simulator / benchmark behave exactly as
before; ``LIVE_PID`` in ``live_config.py`` turns them on for the real car):
    glitch_filter         median of the last 3 errors: a one-frame detection glitch can
                          not kick the steering (costs one frame of lag).
    derivative_alpha      low-pass on the D term (1 = off).
    slow_error            also slow down by |error| (error at which min_speed is reached),
                          so the car brakes as soon as it drifts, not only once it steers.
    start_confirm_frames  after a stop (lane lost too long, or at start-up) the lane must be
                          seen this many frames in a row before the car drives again.
    pulse_on_s/off_s      pulse throttle: once the slow-down ratio (steering or |error|)
    pulse_from_slow       reaches pulse_from_slow, drive pulse_on_s then coast pulse_off_s.
                          A real motor has a minimum speed (stiction), so this is the only
                          way to go slower on average - and while it coasts, the delayed
                          video catches up with where the car really is.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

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
    # Real-car extras (see the module docstring). The defaults keep them off.
    glitch_filter: bool = False
    derivative_alpha: float = 1.0
    slow_error: float = 0.0
    start_confirm_frames: int = 0
    pulse_on_s: float = 0.0
    pulse_off_s: float = 0.0          # 0 = no pulsing
    pulse_from_slow: float = 0.5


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
        self._errors: Deque[float] = deque(maxlen=3)
        self._derivative = 0.0
        self._found_streak = 0
        self._pulse_time = 0.0
        self._parked = self.config.start_confirm_frames > 0  # wait for a steady lane first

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
            self._errors.clear()
            self._derivative = 0.0
            self._found_streak = 0
            speed = cfg.lost_speed if self._lost_time < cfg.lost_timeout_s else 0.0
            if cfg.start_confirm_frames > 0 and (speed <= 0.0 or self._parked):
                self._parked = True
                speed = 0.0  # a parked car does not creep off on a lane it saw for one frame
            return ControlCommand(wheel=self._wheel, speed=speed)
        self._lost_time = 0.0
        self._found_streak += 1

        error = cfg.near_weight * detection.offset + cfg.far_weight * detection.lookahead_offset
        if cfg.glitch_filter:
            self._errors.append(error)
            if len(self._errors) == 3:
                error = sorted(self._errors)[1]
        self._integral = clamp(self._integral + error * dt, -cfg.integral_limit, cfg.integral_limit)
        derivative = 0.0 if self._prev_error is None else (error - self._prev_error) / dt
        self._prev_error = error
        if cfg.derivative_alpha < 1.0:
            derivative = self._derivative = (cfg.derivative_alpha * derivative
                                             + (1.0 - cfg.derivative_alpha) * self._derivative)

        target = cfg.kp * error + cfg.ki * self._integral + cfg.kd * derivative
        target = clamp(target, -WHEEL_LIMIT, WHEEL_LIMIT)
        max_step = cfg.max_wheel_rate * dt
        self._wheel = clamp(target, self._wheel - max_step, self._wheel + max_step)

        slow = abs(self._wheel) / WHEEL_LIMIT
        if cfg.slow_error > 0.0:
            slow = max(slow, min(1.0, abs(error) / cfg.slow_error))
        speed = cfg.max_speed - (cfg.max_speed - cfg.min_speed) * slow
        if cfg.pulse_off_s > 0.0 and slow >= cfg.pulse_from_slow:
            # Start each pulse train with the "on" phase, then alternate on / off.
            phase = self._pulse_time % (cfg.pulse_on_s + cfg.pulse_off_s)
            self._pulse_time += dt
            if phase >= cfg.pulse_on_s:
                speed = 0.0
        else:
            self._pulse_time = 0.0
        if self._parked:
            if self._found_streak < cfg.start_confirm_frames:
                speed = 0.0  # steer already, but only drive once the lane is steady
            else:
                self._parked = False
        return ControlCommand(wheel=self._wheel, speed=speed)


def live_pid_config() -> PIDConfig:
    """Controller settings for the REAL car (``live`` mode); the simulator keeps ``PIDConfig()``.

    Why they differ (measured on the first real run, outputs/live, Dec 2026): the car reacts to
    a steering command ~0.7 s later in the video (RTSP buffering + WiFi + car dynamics), the
    motor has a minimum speed (stiction, so it can not simply drive slower), the steering only
    bites near full lock, and the car pulls to one side at "straight". The simulator defaults
    (kp 135, kd 14, 85 % speed, tuned with zero delay) then oscillate and leave the track.

    These values were picked by a random search in the simulator wrapped with 0-0.48 s of
    command delay, a +-10 % steering pull, a 20 % steering deadband and a throttle floor
    (``src/engine/real_car_check.py``): zero off-track events up to 0.32 s of delay on 4 tracks.
    """
    return PIDConfig(
        kp=95.0, ki=25.0, kd=12.0,       # softer P, an I term to cancel the car's pull, damped D
        near_weight=0.4, far_weight=0.6,  # look further ahead: anticipates curves despite the delay
        max_wheel_rate=600.0,
        max_speed=35.0, min_speed=18.0,   # mapped into [--min-throttle, --max-throttle]
        slow_error=0.2,                   # brake as soon as the car drifts off the center line
        glitch_filter=True, derivative_alpha=0.6,
        lost_speed=0.0, lost_timeout_s=0.15,  # lane lost: hold the steering, stop (no creeping)
        start_confirm_frames=3,           # drive again only after 3 frames in a row see the lane
        pulse_on_s=0.2, pulse_off_s=0.25, pulse_from_slow=0.4,  # curves: drive, coast, look again
    )
