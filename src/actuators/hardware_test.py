"""5-second hardware self-test for the real car: ``python main.py live --test-hardware``.

Lift the wheels off the ground first. The car is sent, through the normal RCActuator
(same bytes, trim, inversion and throttle range as when it drives itself):

    center -> FULL LEFT -> center -> FULL RIGHT -> center -> half left -> half right
    -> center + gentle forward (the --min-throttle byte) -> forward on full left lock
    (plus --steer-throttle-boost) -> stop + center

Each step is printed with the exact steering / throttle bytes, so you can see at once
whether LEFT really steers left (else: --invert-steering), whether full lock is strong
enough (else: widen --steer-left-byte / --steer-right-byte), whether "center" is straight
(else: --steer-center-byte) and whether the wheels turn forward at --min-throttle.
"""

from __future__ import annotations

import time
from typing import Callable, List, NamedTuple

from src.actuators.actuators import RCActuator, command_to_bytes
from src.models.data_models import ControlCommand


class HardwareStep(NamedTuple):
    name: str
    command: ControlCommand
    duration_s: float
    expect: str


STEPS = (
    HardwareStep("center", ControlCommand(0, 0), 0.5, "wheels straight, not moving"),
    HardwareStep("FULL LEFT", ControlCommand(-100, 0), 0.8, "front wheels point LEFT"),
    HardwareStep("center", ControlCommand(0, 0), 0.4, "wheels straight"),
    HardwareStep("FULL RIGHT", ControlCommand(100, 0), 0.8, "front wheels point RIGHT"),
    HardwareStep("center", ControlCommand(0, 0), 0.4, "wheels straight"),
    HardwareStep("half left", ControlCommand(-50, 0), 0.6, "a smaller LEFT angle (proportional steering)"),
    HardwareStep("half right", ControlCommand(50, 0), 0.6, "a smaller RIGHT angle"),
    HardwareStep("gentle forward", ControlCommand(0, 1), 1.0, "wheels straight, drive wheels turn FORWARD"),
    HardwareStep("forward, left lock", ControlCommand(-100, 1), 0.6,
                 "wheels LEFT and still turning forward (steering-load boost)"),
)


def run_hardware_test(actuator: RCActuator, say: Callable[[str], None] = print,
                      sleep: Callable[[float], None] = time.sleep, period_s: float = 0.1) -> List[tuple]:
    """Run the steps; returns ``(name, steering byte, throttle byte)`` per step.

    Commands are re-sent every ``period_s`` (well inside the 0.5 s dead-man switch).
    The car always ends with stop + center, also after an error or Ctrl+C.
    """
    done = []
    try:
        say("HARDWARE TEST - wheels off the ground! Ctrl+C stops the car at any time.")
        for step in STEPS:
            steering, throttle = command_to_bytes(step.command, actuator.config)
            say(f"  {step.name:<18} steering {steering:#04x}  throttle {throttle:#04x}   expect: {step.expect}")
            for _ in range(max(1, round(step.duration_s / period_s))):
                actuator.send_command(step.command)
                sleep(period_s)
            done.append((step.name, steering, throttle))
    finally:
        actuator.stop()
        say("  stop + center sent. If LEFT/RIGHT were swapped, add --invert-steering; if the car "
            "does not run straight at 'center', trim with --steer-center-byte (e.g. 0x7C or 0x84).")
    return done
