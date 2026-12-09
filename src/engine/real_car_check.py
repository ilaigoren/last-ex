"""Check a controller against REAL-car imperfections, in the (unchanged) simulator.

The simulator is ideal: no video delay, perfect steering. The real 1:64 car is not
(measured on its first live run, see ``pid_controller.live_pid_config``):

* commands show up in the camera image ~0.5-0.7 s late (RTSP buffering, WiFi, dynamics),
* the steering pulls to one side at "straight" and barely reacts to small commands,
* the motor has a minimum speed: any Speed > 0 % drives at least that fast.

With an ``RCConfig`` the throttle goes through the real byte mapping (``command_to_bytes``:
[min_throttle, max_throttle], 0x80 = stop) and the byte sets the simulated speed
(``byte_speed``), so a controller is checked at the bytes it will really send. ``steering_load``
models the steering friction of the fourth run: at full lock the motor needs that many more
bytes to move (``byte_speed(byte - load * |wheel| / 100)``; ~9 bytes on the real car).

``RealCarEmulator`` wraps a ``SimActuator`` and adds exactly these effects, so a controller
can be tested (and tuned) for the real car without touching the simulator itself.

    python -m src.engine.real_car_check            # sim defaults vs live settings
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

from src.actuators.actuators import RCConfig, SimActuator, command_to_bytes
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.engine.autonomous_loop import AutonomousLoop, LoopStats
from src.interfaces.car_actuator import CarActuator
from src.io.video_sources import SimVideoSource
from src.models.data_models import ControlCommand
from src.simulation.fpv_simulator import FPVSimulator, RaceStats
from src.simulation.track import Track
from src.vision.cv_lane_detector import CVLaneDetector


def byte_speed(throttle: int) -> float:
    """Simulator Speed % for a real throttle byte: 0 below the motor's deadzone (0x90), then
    linear. Calibrated so the bytes of the first live preset give the speeds this check used
    before bytes were modelled (0x92 -> 33 %, 0x95 -> 37 %); 0x98 (a straight on the real
    mat) -> 41 %."""
    return 0.0 if throttle < 0x90 else 30.0 + (throttle - 0x90) * 4.0 / 3.0


class RealCarEmulator(CarActuator):
    """A SimActuator with delay, steering pull + deadband and a throttle floor (or real bytes)."""

    def __init__(self, inner: CarActuator, delay_frames: int = 0, steering_bias: float = 0.0,
                 steering_deadband: float = 0.0, throttle_floor: float = 0.0,
                 rc: Optional[RCConfig] = None, steering_load: int = 0) -> None:
        self.inner = inner
        self.queue: Deque[ControlCommand] = deque([ControlCommand.stop()] * max(0, delay_frames))
        self.steering_bias = steering_bias          # wheel % added to every command (pull)
        self.steering_deadband = steering_deadband  # |wheel| % below which the wheels do not move
        self.throttle_floor = throttle_floor        # Speed % of the slowest possible motion
        self.rc = rc                                # if set: speed from the real throttle byte
        self.steering_load = steering_load          # bytes lost to steering friction at full lock
        self.driving_frames = 0                     # frames with throttle > 0x80 (rc only)
        self.stalled_frames = 0                     # ... of which the load stopped the car

    def send_command(self, command: ControlCommand) -> None:
        self.queue.append(command)
        delayed = self.queue.popleft()
        wheel, db = delayed.wheel, self.steering_deadband
        if db > 0.0:
            wheel = 0.0 if abs(wheel) < db else (abs(wheel) - db) / (100.0 - db) * 100.0 * (1 if wheel > 0 else -1)
        speed = delayed.speed
        if self.rc is not None:
            throttle = command_to_bytes(delayed, self.rc)[1]
            load = int(round(self.steering_load * min(abs(delayed.wheel), 100.0) / 100.0))
            speed = 0.0 if throttle == 0x80 else byte_speed(throttle - load)
            if throttle > 0x80:
                self.driving_frames += 1
                self.stalled_frames += speed == 0.0
        elif speed > 0.0:
            speed = self.throttle_floor + speed * (100.0 - self.throttle_floor) / 100.0 * 0.5
        self.inner.send_command(ControlCommand(wheel + self.steering_bias, speed))

    def stop(self) -> None:
        self.inner.stop()


def run_check(pid: Optional[PIDConfig] = None, track: str = "oval", delay_frames: int = 8,
              steering_bias: float = 10.0, steering_deadband: float = 20.0, throttle_floor: float = 30.0,
              duration_s: float = 25.0, rc: Optional[RCConfig] = None,
              steering_load: int = 0) -> Tuple[RaceStats, LoopStats]:
    """Drive one headless simulated race through a RealCarEmulator (``rc``: through real bytes)."""
    sim = FPVSimulator(Track.by_name(track))
    actuator = RealCarEmulator(SimActuator(sim), delay_frames, steering_bias, steering_deadband, throttle_floor,
                               rc, steering_load)
    loop = AutonomousLoop(SimVideoSource(sim, duration_s), CVLaneDetector(), PIDController(pid), actuator)
    stats = loop.run()
    return sim.stats, stats


def main() -> None:
    print(f"{'controller':<12}{'track':<9}{'delay':>7}{'progress':>10}{'off-track':>11}{'off time':>10}")
    for name, pid in (("sim default", PIDConfig()), ("live", live_pid_config())):
        for track in ("oval", "playmat"):
            for delay in (0, 8):
                race, _ = run_check(pid, track, delay)
                print(f"{name:<12}{track:<9}{delay * 40:>5}ms{race.progress_m:>9.1f}m{race.off_track_events:>11}"
                      f"{race.off_track_time_s:>9.1f}s")


if __name__ == "__main__":
    main()
