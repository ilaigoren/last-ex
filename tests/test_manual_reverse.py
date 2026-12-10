"""Manual-only reverse (cockpit S / Down / the down button): the autopilot can never reverse.

Reverse needs two opt-ins: a ``ControlCommand.reverse`` command AND ``allow_reverse=True`` from
the caller; only the cockpit's MANUAL mode does both. Everything else still maps to >= 0x80.
"""

import math
import random
import time

import pytest

from src.actuators.actuators import (CENTER, REVERSE_FLOOR, THROTTLE_STOP, ByteMappedSimActuator, MockActuator,
                                     RCActuator, RCConfig, SimActuator, build_packet, command_to_bytes)
from src.control.pid_controller import PIDController, live_pid_config
from src.io.data_logger import DataLogger
from src.models.data_models import ControlCommand, DetectionResult, FramePacket
from src.simulation.fpv_simulator import FPVSimulator
from src.simulation.track import Track
from src.ui.cockpit import AUTO, ESTOP, MANUAL, Cockpit

LIVE = RCConfig(dry_run=True)  # 0x94..0x98, as the real car


class _Car:
    def __init__(self):
        self.sent, self.allowed = [], []

    def send_command(self, command, allow_reverse=False):
        self.sent.append(command)
        self.allowed.append(allow_reverse)

    def stop(self):
        self.sent.append(ControlCommand.stop())
        self.allowed.append(False)


def _rc(**kw):
    rc = RCActuator(RCConfig(dry_run=True, **kw))
    sent = []
    real_send = rc._send

    def record(packet):
        sent.append(packet)
        real_send(packet)

    rc._send = record
    return rc, sent


# ------------------------------------------------------------------ the byte mapping
def test_autopilot_commands_can_not_even_express_reverse():
    for speed in (-0.1, -50.0, -100.0, -1e9):
        command = ControlCommand(30.0, speed)                 # what a controller could build
        assert command.speed == 0.0 and not command.reversing
        assert command_to_bytes(command, LIVE)[1] == THROTTLE_STOP
        assert command_to_bytes(command, LIVE, allow_reverse=True)[1] == THROTTLE_STOP


def test_a_reverse_command_without_the_opt_in_is_a_stop():
    command = ControlCommand.reverse(0.0, 100.0)
    assert command.speed == -100.0 and command.reversing
    assert command_to_bytes(command, LIVE) == (CENTER, THROTTLE_STOP)     # default: allow_reverse=False


def test_reverse_mirrors_the_forward_range_below_0x80():
    """Defaults 0x94..0x98 -> reverse 0x6C (gentlest) .. 0x68 (the cockpit's S); the starter code's
    gentle backward is 0x76, which (like its 0x8A forward) is inside this car's motor deadzone."""
    rev = lambda speed, cfg=LIVE, wheel=0.0: command_to_bytes(ControlCommand.reverse(wheel, speed), cfg, True)[1]
    assert rev(100.0) == 0x80 - (0x98 - 0x80) == 0x68
    assert rev(1.0) == 0x6C and rev(50.0) == 0x6A
    boosted = RCConfig(dry_run=True, steer_throttle_boost=4)
    assert rev(100.0, boosted, wheel=100.0) == 0x64                      # the steering load, mirrored
    assert rev(100.0, RCConfig(dry_run=True, min_throttle=0xC0, max_throttle=0xFF)) == REVERSE_FLOOR == 0x60
    assert rev(100.0, RCConfig(dry_run=True, min_throttle=0x80, max_throttle=0x80)) == THROTTLE_STOP


def test_reverse_keeps_steering_trim_and_inversion():
    trimmed = RCConfig(dry_run=True, steer_center=0x84)
    assert command_to_bytes(ControlCommand.reverse(0.0, 100.0), trimmed, True)[0] == 0x84
    inverted = RCConfig(dry_run=True, invert_steering=True)
    forward = command_to_bytes(ControlCommand(60.0, 100.0), inverted)[0]
    assert command_to_bytes(ControlCommand.reverse(60.0, 100.0), inverted, True)[0] == forward  # same wheels


def test_no_random_command_or_config_goes_below_0x80_without_the_opt_in():
    rng = random.Random(7)
    for _ in range(3000):
        low = rng.randint(0x80, 0xFF)
        cfg = RCConfig(dry_run=True, min_throttle=low, max_throttle=rng.randint(low, 0xFF),
                       steer_throttle_boost=rng.randint(0, 0x20))
        wheel, speed = rng.uniform(-150, 150), rng.uniform(-150, 150)
        for command in (ControlCommand(wheel, speed), ControlCommand.reverse(wheel, speed)):
            assert THROTTLE_STOP <= command_to_bytes(command, cfg)[1] <= 0xFF
            assert REVERSE_FLOOR <= command_to_bytes(command, cfg, allow_reverse=True)[1] <= 0xFF


# ------------------------------------------------------------------ the real-car actuator
def test_rc_actuator_reverses_only_with_the_opt_in_and_keeps_the_dead_man_switch():
    rc, sent = _rc(heartbeat_hz=200.0, command_timeout_s=0.1)
    try:
        rc.send_command(ControlCommand.reverse(0.0, 100.0))               # no opt-in: stop
        assert rc.last_bytes == (CENTER, THROTTLE_STOP)
        rc.send_command(ControlCommand.reverse(0.0, 100.0), allow_reverse=True)
        assert rc.last_bytes == (CENTER, 0x68) and sent[-1] == build_packet(CENTER, 0x68)
        rc.set_throttle_range(max_throttle=0xA0)                          # re-mapped, still reverse
        assert rc.last_bytes == (CENTER, 0x60)
        time.sleep(0.3)                                                   # commands stopped arriving
        assert rc.watchdog_stops > 0 and sent[-1] == rc.STOP_PACKET
    finally:
        rc.stop()
    assert sent[-1] == rc.STOP_PACKET                                     # stop + center on exit


def test_the_autonomous_loop_path_never_sends_reverse():
    """The driving loop calls send_command(command): even a reverse command becomes 0x80."""
    rc, sent = _rc(heartbeat_hz=1.0, command_timeout_s=5.0)
    try:
        rc.send_command(ControlCommand.reverse(-40.0, 100.0))
        assert rc.last_bytes[1] == THROTTLE_STOP and all(p[10] >= THROTTLE_STOP for p in sent)
    finally:
        rc.stop()


# ------------------------------------------------------------------ the cockpit
@pytest.mark.parametrize("key", ["s", "S", "Down"])
def test_holding_s_or_down_reverses_and_release_stops(key):
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.key_press(key)
    assert car.sent[-1] == ControlCommand.reverse(0.0, 100.0) and car.allowed[-1] is True
    assert cockpit.snapshot().reversing and "reverse" in cockpit.snapshot().held
    cockpit.key_press("d")                                                # steer while reversing
    assert car.sent[-1] == ControlCommand.reverse(100.0, 100.0)
    cockpit.key_release("d")
    cockpit.key_release(key)
    assert car.sent[-1] == ControlCommand.stop() and car.allowed[-1] is False
    assert not cockpit.snapshot().reversing


def test_forward_and_reverse_together_stop():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.key_press("w")
    cockpit.key_press("s")
    assert car.sent[-1] == ControlCommand.stop()
    cockpit.key_release("w")                                              # only S left: reverse
    assert car.sent[-1].reversing
    cockpit.button_press("forward")                                       # button + key: stop again
    assert car.sent[-1] == ControlCommand.stop()


def test_the_down_button_reverses_like_the_key():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.button_press("reverse")
    assert car.sent[-1].reversing and car.allowed[-1]
    cockpit.button_release("reverse")
    assert car.sent[-1] == ControlCommand.stop()


def test_switching_to_auto_while_reversing_stops_at_once_and_auto_never_reverses():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.key_press("s")
    cockpit.set_auto()
    assert car.sent[-1].speed == 0.0 and car.allowed[-1] is False       # stopped NOW, not next frame
    sent = cockpit.drive(ControlCommand(0.0, 60.0))                       # the controller drives
    assert sent.speed == 60.0 and car.allowed[-1] is False
    cockpit.drive(ControlCommand.reverse(0.0, 100.0))                     # even a buggy "reverse" ...
    assert car.sent[-1].speed == 0.0 and car.allowed[-1] is False       # ... is a stop in AUTO
    assert not any(c.speed < 0 for c, allowed in zip(car.sent, car.allowed) if not allowed)
    cockpit.key_release("s")


def test_estop_while_holding_s_stops_and_s_must_be_pressed_again():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.key_press("s")
    cockpit.key_press("space")
    assert cockpit.badge == ESTOP and car.sent[-1] == ControlCommand.stop()
    assert cockpit.drive(ControlCommand(0.0, 50.0)) == ControlCommand.stop()
    cockpit.set_manual()
    assert car.sent[-1] == ControlCommand.stop()                         # S still held: ignored
    cockpit.key_release("s")
    cockpit.key_press("s")                                                # a fresh press reverses
    assert car.sent[-1].reversing


def test_losing_the_window_focus_while_reversing_stops():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.button_press("reverse")
    cockpit.key_press("down")
    cockpit.release_all()
    assert car.sent[-1] == ControlCommand.stop() and not cockpit.snapshot().reversing


def test_s_in_auto_takes_over_like_w():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.set_auto()
    cockpit.key_press("s")
    assert cockpit.mode == MANUAL and car.sent[-1].reversing and car.allowed[-1]


def test_cockpit_reverse_through_the_real_actuator_sends_0x68():
    rc, sent = _rc(heartbeat_hz=20.0, command_timeout_s=5.0)
    cockpit = Cockpit(rc)
    try:
        cockpit.key_press("s")
        assert rc.last_bytes == (CENTER, 0x68) and sent[-1][10] == 0x68
        assert cockpit.snapshot().throttle_byte == 0x68 and cockpit.snapshot().reversing
        cockpit.key_release("s")
        assert rc.last_bytes == (CENTER, THROTTLE_STOP)
        cockpit.key_press("s")
        cockpit.set_auto()
        assert rc.last_bytes[1] == THROTTLE_STOP and cockpit.mode == AUTO
    finally:
        rc.stop()


# ------------------------------------------------------------------ the simulator
def _drive(sim, actuator, command, seconds, allow_reverse=False):
    for _ in range(int(seconds / 0.04)):
        actuator.send_command(command, allow_reverse=allow_reverse)
        sim.step(0.04)


def test_simulator_drives_backward_under_manual_reverse():
    sim = FPVSimulator(Track.oval())
    actuator = ByteMappedSimActuator(sim)                                 # what simulate --gui uses
    x0, y0, yaw0 = sim.state.x, sim.state.y, sim.state.yaw
    _drive(sim, actuator, ControlCommand.reverse(0.0, 100.0), 1.5, allow_reverse=True)
    dx, dy = sim.state.x - x0, sim.state.y - y0
    along = dx * math.cos(yaw0) + dy * math.sin(yaw0)
    assert sim.state.speed < 0.0 and along < -0.1                         # backward along the heading
    assert abs(sim.state.yaw - yaw0) < 1e-6                               # straight wheels: straight back
    assert actuator.last_bytes[1] == REVERSE_FLOOR                        # range 0x80..0xFF -> floor 0x60
    assert sim.stats.progress_m < 0.0
    _drive(sim, actuator, ControlCommand.stop(), 1.0)
    assert abs(sim.state.speed) < 0.01                                    # release: it stops


def test_reverse_steering_turns_the_nose_the_other_way_like_a_real_car():
    turns = {}
    for name, command, allow in (("forward", ControlCommand(100.0, 25.0), False),
                                 ("reverse", ControlCommand.reverse(100.0, 25.0), True)):
        sim = FPVSimulator(Track.oval())
        yaw0 = sim.state.yaw
        _drive(sim, SimActuator(sim), command, 0.5, allow_reverse=allow)
        turns[name] = sim.state.yaw - yaw0
    assert turns["forward"] < 0.0 < turns["reverse"]                     # wheels right: nose right / left


def test_simulator_actuators_refuse_reverse_without_the_opt_in():
    for make in (SimActuator, ByteMappedSimActuator):
        sim = FPVSimulator(Track.oval())
        _drive(sim, make(sim), ControlCommand.reverse(0.0, 100.0), 0.5)
        assert sim.state.speed == pytest.approx(0.0)
    mock = MockActuator()
    mock.send_command(ControlCommand.reverse(0.0, 100.0))
    assert mock.last == ControlCommand(0.0, 0.0)


def test_autopilot_in_the_simulator_is_unchanged():
    """The controller's commands are never negative, so AUTO runs are byte-for-byte the same."""
    sim = FPVSimulator(Track.oval())
    pid = PIDController(live_pid_config())
    for offset in (-1.0, -0.6, 0.0, 0.6, 1.0):
        command = pid.compute_controls(DetectionResult(found=True, offset=offset, lookahead_offset=offset,
                                                       confidence=1.0), 0.04)
        assert command.speed >= 0.0 and not command.manual_reverse
    assert sim.state.speed == 0.0


# ------------------------------------------------------------------ logging
def test_log_csv_stays_valid_while_reversing(tmp_path):
    with DataLogger(str(tmp_path), fps=25.0, save_original=False, save_overlay=False) as logger:
        image = None
        for i, command in enumerate((ControlCommand(0.0, 50.0), ControlCommand.reverse(-20.0, 100.0),
                                     ControlCommand.stop())):
            logger.log(FramePacket(image, i, i / 25), command)
    rows = (tmp_path / "log.csv").read_text(encoding="utf-8").splitlines()
    assert rows == ["time,frame,wheel,speed", "0.000,0,50.0,50.0", "0.040,1,40.0,-100.0", "0.080,2,50.0,0.0"]
