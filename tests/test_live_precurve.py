"""Live mode: slow down for the curve ahead, coast briefly into a sharp curve after a fast
straight, speed up again gradually. The third real run (outputs/live) showed why: the old speeds
(8.5-20 %) all became 0x96-0x98, so the car never slowed for a curve and the steering boost even
made it faster in curves (0x99-0x9A) than on straights."""

import pytest

from src.actuators.actuators import DEFAULT_MAX_THROTTLE, DEFAULT_MIN_THROTTLE, RCConfig, command_to_bytes
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.engine.real_car_check import byte_speed
from src.models.data_models import ControlCommand, DetectionResult

DT = 0.04  # 25 fps


def _seen(offset, lookahead=None):
    return DetectionResult(found=True, offset=offset, lookahead_offset=offset if lookahead is None else lookahead,
                           confidence=1.0)


STRAIGHT = _seen(0.0, 0.0)
SHARP = _seen(0.1, 0.8)  # the lane ahead bends hard; the car is still near the center line


def _run(pid, detections):
    return [pid.compute_controls(d, DT).speed for d in detections]


def _only_curve_slowdown(**extra):
    """No steering-based slowdown (kp 0): only the curve-ahead signal changes the speed."""
    return PIDConfig(kp=0.0, kd=0.0, max_speed=100.0, min_speed=1.0, curve_slow_from=0.2, curve_slow_full=0.6, **extra)


def test_simulator_defaults_keep_the_pre_curve_extras_off():
    cfg = PIDConfig()
    assert (cfg.curve_slow_from, cfg.curve_slow_full, cfg.entry_coast_s, cfg.speed_rise_per_s) == (0.0, 0.0, 0.0, 0.0)
    pid = PIDController(PIDConfig(kp=0.0, kd=0.0))
    assert _run(pid, [STRAIGHT, SHARP, SHARP]) == [85.0, 85.0, 85.0]  # far point ignored for speed


def test_slows_for_the_curve_ahead_before_the_car_is_off_center():
    speed = lambda det: _run(PIDController(_only_curve_slowdown()), [det])[0]  # noqa: E731
    assert speed(_seen(0.0, 0.1)) == 100.0                       # straight: full speed
    assert speed(_seen(0.0, 0.4)) == pytest.approx(100.0 - 99.0 * 0.5)  # halfway into the ramp
    assert speed(_seen(0.0, 0.6)) == pytest.approx(1.0)          # sharp: min speed (never 0x80)
    assert speed(_seen(0.0, -0.9)) == pytest.approx(1.0)         # both directions


def test_a_lane_bending_away_from_the_car_counts_as_a_curve():
    pid = PIDController(_only_curve_slowdown())
    assert _run(pid, [_seen(-0.3, 0.3)]) == [pytest.approx(1.0)]  # |far - near| = 0.6, |far| only 0.3


def test_a_one_frame_curve_spike_does_not_slow_the_car():
    pid = PIDController(_only_curve_slowdown(glitch_filter=True))
    speeds = _run(pid, [STRAIGHT] * 5 + [SHARP] + [STRAIGHT] * 3 + [SHARP] * 3)
    assert speeds[:9] == [100.0] * 9                             # a single bad frame: ignored
    assert speeds[10] == pytest.approx(1.0)                      # a real curve: the 2nd frame slows


def _coast_config(**extra):
    base = dict(max_speed=100.0, min_speed=1.0, curve_slow_from=0.2, curve_slow_full=0.6, entry_coast_s=0.2,
                coast_from_speed=70.0, coast_after_fast_s=0.3, coast_at_slow=0.6)
    base.update(extra)
    return PIDConfig(**base)


def test_entry_coast_fires_once_from_a_fast_straight_into_a_sharp_curve():
    pid = PIDController(_coast_config())
    straight = _run(pid, [STRAIGHT] * 10)
    curve = _run(pid, [SHARP] * 30)
    assert min(straight) > 70.0
    assert curve[:5] == [0.0] * 5                                # 0.2 s at 0x80 to shed momentum ...
    assert all(0.0 < s < 10.0 for s in curve[5:])                # ... then continuous curve throttle


def test_no_entry_coast_from_a_slow_or_short_straight():
    pid = PIDController(_coast_config())
    _run(pid, [STRAIGHT] * 5)                                    # only 0.2 s fast
    assert min(_run(pid, [SHARP] * 10)) > 0.0
    pid = PIDController(_coast_config(max_speed=60.0))           # never fast
    _run(pid, [STRAIGHT] * 20)
    assert min(_run(pid, [SHARP] * 10)) > 0.0
    pid = PIDController(_coast_config())                         # a gentle curve: slows, no coast
    _run(pid, [STRAIGHT] * 20)
    assert min(_run(pid, [_seen(0.0, 0.35)] * 10)) > 0.0


def test_entry_coast_re_arms_only_after_a_fast_stretch():
    pid = PIDController(_coast_config())
    _run(pid, [STRAIGHT] * 10)
    first = _run(pid, [SHARP] * 10)
    _run(pid, [STRAIGHT] * 3)                                    # a short gap in the curve
    again = _run(pid, [SHARP] * 10)
    _run(pid, [STRAIGHT] * 10)                                   # a real straight
    next_curve = _run(pid, [SHARP] * 10)
    assert first.count(0.0) == 5 and again.count(0.0) == 0 and next_curve.count(0.0) == 5


def test_losing_the_lane_cancels_the_coast():
    pid = PIDController(_coast_config(lost_speed=5.0))
    _run(pid, [STRAIGHT] * 10)
    assert _run(pid, [SHARP] * 2) == [0.0, 0.0]
    assert _run(pid, [DetectionResult.lost()] * 2) == [5.0, 5.0]  # the bridging crawl instead
    assert min(_run(pid, [SHARP] * 5)) > 0.0                      # no coast left over


def test_speed_comes_back_gradually_but_drops_at_once():
    pid = PIDController(_coast_config(entry_coast_s=0.0, speed_rise_per_s=150.0))
    _run(pid, [SHARP] * 5)
    back = _run(pid, [STRAIGHT] * 20)
    assert back[0] == pytest.approx(1.0 + 150.0 * DT)            # +6 % per frame
    assert all(b - a <= 150.0 * DT + 1e-9 for a, b in zip(back, back[1:])) and back[-1] == 100.0
    assert _run(pid, [SHARP])[0] == pytest.approx(1.0)            # slowing is never limited


# ------------------------------------------------------------------ live preset, real bytes
def _live_bytes(detections, boost=2):
    pid, rc = PIDController(live_pid_config()), RCConfig(dry_run=True, steer_throttle_boost=boost)
    return [command_to_bytes(pid.compute_controls(d, DT), rc)[1] for d in detections]


def test_live_curves_get_less_throttle_than_straights():
    """Third run: 0x98 on straights, 0x99-0x9A in curves. Now a sharp curve drives at
    --min-throttle (+ the steering boost) and a straight at --max-throttle."""
    th = _live_bytes([STRAIGHT] * 40 + [SHARP] * 40)
    straight, entry, curve = th[30:40], th[40:48], th[60:80]
    assert set(straight) == {DEFAULT_MAX_THROTTLE}
    assert 0x80 in entry                                         # the entry coast
    assert all(DEFAULT_MIN_THROTTLE <= b <= DEFAULT_MIN_THROTTLE + 2 < DEFAULT_MAX_THROTTLE for b in curve)


def test_live_throttle_drops_within_two_frames_of_the_curve_appearing():
    th = _live_bytes([STRAIGHT] * 40 + [SHARP] * 3)
    assert th[39] == DEFAULT_MAX_THROTTLE and th[41] < DEFAULT_MAX_THROTTLE


def test_live_drives_continuously_inside_a_long_curve_after_the_coast():
    th = _live_bytes([STRAIGHT] * 40 + [SHARP] * 100)
    coast = [k for k, b in enumerate(th) if b == 0x80 and k >= 3]  # after the start-confirm frames
    assert len(coast) == 5 and coast == list(range(coast[0], coast[0] + 5))  # one 0.2 s coast
    assert all(b > 0x80 for b in th[coast[-1] + 1:])


def test_live_never_coasts_from_a_standstill_into_a_curve():
    assert 0x80 not in _live_bytes([SHARP] * 60)[3:]  # after the 3 start-confirm frames


# ------------------------------------------------------------------ the byte-level car check
def test_byte_speed_models_the_motor_deadzone_and_the_live_bytes():
    assert byte_speed(0x80) == 0.0 and byte_speed(0x8F) == 0.0     # below the deadzone: stands still
    assert byte_speed(0x90) == 30.0
    assert byte_speed(0x94) < byte_speed(0x96) < byte_speed(0x98)
    assert byte_speed(0x98) == pytest.approx(30.0 + 8 * 4 / 3)
    assert ControlCommand(0, byte_speed(0xFF)).speed <= 100.0
