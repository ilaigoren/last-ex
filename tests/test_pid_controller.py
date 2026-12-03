"""Unit tests for the PID steering / adaptive speed controller."""

import pytest

from src.control.pid_controller import PIDConfig, PIDController
from src.models.data_models import ControlCommand, DetectionResult


def seen(offset, lookahead=None, confidence=1.0):
    return DetectionResult(found=True, offset=offset,
                           lookahead_offset=offset if lookahead is None else lookahead,
                           confidence=confidence)


def settle(ctrl, detection, steps=50, dt=0.04):
    cmd = None
    for _ in range(steps):
        cmd = ctrl.compute_controls(detection, dt)
    return cmd


def test_centered_lane_drives_straight_at_max_speed():
    cfg = PIDConfig()
    cmd = settle(PIDController(cfg), seen(0.0))
    assert cmd.wheel == pytest.approx(0.0)
    assert cmd.speed == pytest.approx(cfg.max_speed)


@pytest.mark.parametrize("offset", [-0.5, 0.5])
def test_steers_toward_the_lane(offset):
    cmd = settle(PIDController(), seen(offset))
    assert cmd.wheel * offset > 0


def test_wheel_is_clamped_to_100_percent():
    cmd = settle(PIDController(PIDConfig(kp=1000)), seen(1.0))
    assert cmd.wheel == 100.0
    cmd = settle(PIDController(PIDConfig(kp=1000)), seen(-1.0))
    assert cmd.wheel == -100.0


def test_speed_drops_in_curves_but_stays_in_range():
    cfg = PIDConfig()
    straight = settle(PIDController(cfg), seen(0.0)).speed
    curve = settle(PIDController(cfg), seen(0.8)).speed
    assert cfg.min_speed <= curve < straight <= 100


def test_never_reverses():
    ctrl = PIDController(PIDConfig(max_speed=-50, min_speed=-80, lost_speed=-10))
    for det in (seen(0.0), seen(1.0), DetectionResult.lost()):
        assert ctrl.compute_controls(det, 0.04).speed >= 0.0


def test_command_dataclass_clamps_values():
    cmd = ControlCommand(wheel=250, speed=-30)
    assert cmd.wheel == 100 and cmd.speed == 0


def test_steering_rate_is_limited():
    cfg = PIDConfig(kp=1000, max_wheel_rate=500)
    cmd = PIDController(cfg).compute_controls(seen(1.0), 0.04)
    assert cmd.wheel == pytest.approx(500 * 0.04)


def test_lost_lane_holds_steering_then_stops():
    cfg = PIDConfig(lost_speed=15, lost_timeout_s=0.5)
    ctrl = PIDController(cfg)
    last = settle(ctrl, seen(0.4))
    cmd = ctrl.compute_controls(DetectionResult.lost(), 0.04)
    assert cmd.wheel == pytest.approx(last.wheel)
    assert cmd.speed == cfg.lost_speed
    cmd = settle(ctrl, DetectionResult.lost(), steps=20)
    assert cmd.speed == 0.0


def test_low_confidence_counts_as_lost():
    cfg = PIDConfig(min_confidence=0.5)
    cmd = PIDController(cfg).compute_controls(seen(0.9, confidence=0.1), 0.04)
    assert cmd.wheel == 0.0 and cmd.speed == cfg.lost_speed


def test_closed_loop_error_converges():
    """Toy plant: the lateral offset shrinks proportionally to the steering."""
    ctrl, offset = PIDController(), 0.6
    for _ in range(100):
        cmd = ctrl.compute_controls(seen(offset), 0.04)
        offset -= cmd.wheel / 100 * 0.05
    assert abs(offset) < 0.05


def test_reset_clears_state():
    ctrl = PIDController()
    settle(ctrl, seen(0.8))
    ctrl.reset()
    assert ctrl.compute_controls(DetectionResult.lost(), 0.04).wheel == 0.0


def test_no_derivative_kick_when_the_lane_comes_back():
    """Lost for a while, then re-found at a new angle: the D term must not spike."""
    cfg = PIDConfig(kp=0.0, ki=0.0, kd=20.0, max_wheel_rate=1e6)
    ctrl = PIDController(cfg)
    settle(ctrl, seen(-0.6), steps=5)
    for _ in range(5):
        ctrl.compute_controls(DetectionResult.lost(), 0.04)
    cmd = ctrl.compute_controls(seen(0.6), 0.04)  # without the fix: 20 * 1.2 / 0.04 = 600 -> full lock
    assert cmd.wheel == pytest.approx(0.0)


def test_integral_decays_while_lost():
    ctrl = PIDController(PIDConfig(ki=50.0))
    settle(ctrl, seen(0.5), steps=20)
    before = ctrl._integral
    for _ in range(5):
        ctrl.compute_controls(DetectionResult.lost(), 0.04)
    assert 0 < ctrl._integral < before


def test_wheel_percent_uses_the_assignment_scale():
    """0 % = full left, 50 % = straight, 100 % = full right."""
    assert ControlCommand(wheel=0, speed=0).wheel_percent == 50.0
    assert ControlCommand(wheel=-100, speed=0).wheel_percent == 0.0
    assert ControlCommand(wheel=100, speed=0).wheel_percent == 100.0
    assert ControlCommand(wheel=10, speed=0).wheel_percent == 55.0  # "a bit right of forward"
    assert ControlCommand.from_wheel_percent(55, 60).wheel == pytest.approx(10.0)
