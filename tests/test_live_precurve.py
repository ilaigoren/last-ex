"""Live mode: slow down for the curve ahead and speed up again gradually. The third real run
showed why: the old speeds (8.5-20 %) all became 0x96-0x98, so the car never slowed for a curve.
The fourth run (outputs/live) showed the limit: the 0x80 entry coast, a far-point-heavy error
and 0x94-0x96 at full lock made it corner WORSE, so the live preset now keeps the throttle up at
full lock (0x99), never coasts at 0x80 and steers by near and far points equally. The coast is
still an opt-in PIDConfig feature (tested below), off in both presets."""

import dataclasses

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
def _live_bytes(detections, boost=4):
    pid, rc = PIDController(live_pid_config()), RCConfig(dry_run=True, steer_throttle_boost=boost)
    return [command_to_bytes(pid.compute_controls(d, DT), rc)[1] for d in detections]


FULL_LOCK = _seen(0.9, 1.0)  # far off center in a hard bend: the wheel goes to full lock
CURVE_FLOOR = DEFAULT_MIN_THROTTLE + 1  # 0x95: a quarter of the 0x94-0x98 range


def test_live_curves_get_less_throttle_than_straights():
    """Without steering a curve ahead drops to the curve floor; a straight runs at --max-throttle."""
    th = _live_bytes([STRAIGHT] * 40 + [SHARP] * 40, boost=0)
    straight, curve = th[30:40], th[50:80]
    assert set(straight) == {DEFAULT_MAX_THROTTLE}
    assert set(curve) == {CURVE_FLOOR} and CURVE_FLOOR < DEFAULT_MAX_THROTTLE


def test_live_throttle_drops_within_two_frames_of_the_curve_appearing():
    th = _live_bytes([STRAIGHT] * 40 + [SHARP] * 3, boost=0)
    assert th[39] == DEFAULT_MAX_THROTTLE and th[41] < DEFAULT_MAX_THROTTLE


def test_live_never_cuts_the_throttle_to_0x80_in_a_curve_the_camera_sees():
    """Fourth run regression: the 0x80 entry coast took away the momentum the car needs at full
    lock. Straight -> sharp curve -> straight, the lane always visible: never 0x80 after the start."""
    th = _live_bytes([STRAIGHT] * 40 + [SHARP] * 100 + [FULL_LOCK] * 40 + [STRAIGHT] * 40)
    assert 0x80 not in th[3:]                     # after the 3 start-confirm frames
    assert live_pid_config().entry_coast_s == 0.0


def test_live_full_lock_gets_the_third_runs_throttle():
    """Fourth run regression: full lock got 0x94-0x96, where the steering load nearly stalls the
    car. The third run (which cornered better) had 0x99 there: floor 0x95 + the default boost 4."""
    th = _live_bytes([STRAIGHT] * 40 + [FULL_LOCK] * 40)
    assert set(th[60:]) == {0x99}
    assert min(th[40:]) >= CURVE_FLOOR            # never below the curve floor while driving


def test_live_still_steers_when_the_car_runs_wide_of_the_curve():
    """Fourth run, 72.9 s: off-center -0.69 while the far point said +0.20. Weighting the far point
    0.63 shrank the error to -0.1 and the wheel went back toward center (it then lost the lane).
    Equal weights keep more than twice the steering."""
    wide = _seen(-0.69, 0.20)
    round4 = dataclasses.replace(live_pid_config(), kp=52.0, near_weight=0.37, far_weight=0.63)
    new, old = PIDController(live_pid_config()), PIDController(round4)
    w_new = [new.compute_controls(wide, DT).wheel for _ in range(10)][-1]
    w_old = [old.compute_controls(wide, DT).wheel for _ in range(10)][-1]
    assert w_new < 0 and w_old < 0               # both steer toward the lane...
    assert abs(w_new) > 2 * abs(w_old)          # ...but the fix more than twice as hard
    assert live_pid_config().near_weight >= 0.5


# ------------------------------------------------------------------ the byte-level car check
def test_byte_speed_models_the_motor_deadzone_and_the_live_bytes():
    assert byte_speed(0x80) == 0.0 and byte_speed(0x8F) == 0.0     # below the deadzone: stands still
    assert byte_speed(0x90) == 30.0
    assert byte_speed(0x94) < byte_speed(0x96) < byte_speed(0x98)
    assert byte_speed(0x98) == pytest.approx(30.0 + 8 * 4 / 3)
    assert ControlCommand(0, byte_speed(0xFF)).speed <= 100.0


def test_steering_load_slows_the_emulated_car_only_when_steering():
    from src.engine.real_car_check import RealCarEmulator

    class Spy:
        def __init__(self):
            self.speeds = []

        def send_command(self, command):
            self.speeds.append(command.speed)

        def stop(self):
            pass

    rc = RCConfig(dry_run=True, min_throttle=0x94, max_throttle=0x98)
    spy = Spy()
    emu = RealCarEmulator(spy, rc=rc, steering_load=9)
    emu.send_command(ControlCommand(0.0, 100.0))    # 0x98 straight: no load
    emu.send_command(ControlCommand(100.0, 0.1))    # 0x94 at full lock: 0x94 - 9 < 0x90 -> stalls
    emu.send_command(ControlCommand(0.0, 0.1))      # 0x94 straight still rolls
    assert spy.speeds == [byte_speed(0x98), 0.0, byte_speed(0x94)]
    assert (emu.driving_frames, emu.stalled_frames) == (3, 1)
    default = RealCarEmulator(Spy(), rc=rc)          # steering_load defaults to 0: unchanged behaviour
    default.send_command(ControlCommand(100.0, 0.1))
    assert default.inner.speeds == [byte_speed(0x94)]


def test_live_preset_never_stalls_under_the_fourth_runs_steering_load():
    """The checker with the measured steering load (~9 bytes at full lock): the round-4 preset
    (coast, far-weighted, +2 boost) stalled in curves; the fixed preset with the CLI's +4 does not."""
    from src.actuators.actuators import SimActuator
    from src.engine.autonomous_loop import AutonomousLoop
    from src.engine.real_car_check import RealCarEmulator
    from src.io.video_sources import SimVideoSource
    from src.simulation.fpv_simulator import FPVSimulator
    from src.simulation.track import Track
    from src.vision.cv_lane_detector import CVLaneDetector

    def drive(pid, boost):
        sim = FPVSimulator(Track.by_name("playmat"))
        emu = RealCarEmulator(SimActuator(sim), 7, 10.0, 20.0, 30.0,
                              RCConfig(dry_run=True, steer_throttle_boost=boost), steering_load=9)
        AutonomousLoop(SimVideoSource(sim, 15.0), CVLaneDetector(), PIDController(pid), emu).run()
        return sim.stats, emu

    round4 = dataclasses.replace(live_pid_config(), kp=52.0, near_weight=0.37, far_weight=0.63,
                                 min_speed=1.0, entry_coast_s=0.2, coast_from_speed=70.0,
                                 coast_after_fast_s=0.3, coast_at_slow=0.6)
    _, old = drive(round4, 2)
    race, new = drive(live_pid_config(), 4)
    assert old.stalled_frames > 0
    assert new.stalled_frames == 0 and race.off_track_events == 0 and race.progress_m > 3.0
