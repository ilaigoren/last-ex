"""Pink live controller, fifteenth run (outputs/runs/2026-12-23_18-38-27, --pid hold.json): every miss
was at a 180-degree RIGHT hairpin, whose exit side is set by its entry side (the car's full-lock circle
is wider than the hairpin). The finger hairpin was entered at the lane center on all four laps: the
car left the right 90 before it on the outside and the offset terms pulled it back to the center.
``setup_*`` keeps the car on the outside of right turns once a right lock lets go, until the next lock
arms; it starts only once the car is back in from the outside, and pauses while it is far out.

The finger approach below is the logged detections (offset, lookahead, curvature) of that run.
"""

import dataclasses

import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import DetectionResult

DT = 0.04  # 25 fps live stream
HOLD = {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}  # the runs' --pid hold.json
# The pink preset no longer uses the setup (Dec 28: straights on the center line); the mechanism is
# tested here with the bias and ramp it was built and driven with.
SETUP = {"setup_bias": 0.15, "setup_ramp_s": 0.4}

# Frames 650-703, lap 2: the second right 90 (lock 654-673, index 4-23; the car leaves it far out, at
# +0.6..+0.9), the straight to the finger (the old controller pulled the car across the center to
# -0.19 and back to -0.06), and the finger hairpin (lock at 701, index 51).
FINGER_APPROACH = [
    (0.162, 0.461, 0.290), (0.166, 0.319, 0.203), (0.174, 0.449, 0.142), (0.194, 0.553, 0.071),
    (0.230, 0.653, 0.149), (0.293, 0.559, 0.104), (0.389, 0.605, 0.239), (0.501, 0.744, 0.810),
    (0.627, 0.885, 0.746), (0.770, 0.948, 0.422), (0.908, 0.973, 0.396), (0.961, 0.985, 0.278),
    (0.982, 0.963, 0.194), (0.956, 0.983, 0.136), (0.941, 0.993, 0.095), (0.910, 0.997, 0.067),
    (0.954, 0.993, 0.047), (0.950, 0.964, 0.033), (0.933, 0.922, 0.023), (0.912, 0.870, 0.016),
    (0.866, 0.787, 0.011), (0.827, 0.715, 0.008), (0.789, 0.653, 0.005), (0.713, 0.608, 0.004),
    (0.614, 0.367, 0.003), (0.539, 0.300, 0.002), (0.467, 0.188, 0.001), (0.394, 0.138, 0.001),
    (0.322, 0.086, 0.001), (0.190, -0.017, 0.000), (0.067, -0.097, 0.000), (-0.029, -0.118, 0.000),
    (-0.080, -0.138, 0.000), (-0.116, -0.151, 0.000), (-0.163, -0.164, 0.000), (-0.179, -0.166, 0.000),
    (-0.186, -0.167, 0.000), (-0.192, -0.159, 0.000), (-0.195, -0.141, 0.000), (-0.185, -0.032, 0.000),
    (-0.166, -0.056, 0.000), (-0.148, -0.053, 0.000), (-0.130, -0.042, 0.000), (-0.112, -0.028, 0.000),
    (-0.095, 0.032, 0.000), (-0.085, 0.093, 0.000), (-0.079, 0.217, 0.150), (-0.069, 0.285, 0.105),
    (-0.063, 0.324, 0.176), (-0.059, 0.370, 0.123), (-0.059, 0.600, 0.086), (-0.055, 0.746, 0.284),
    (-0.050, 0.824, 0.199), (-0.048, 0.818, 0.139),
]
RIGHT_CORNER = [(0.0, 0.6, 0.3)] * 15
RIGHT_LOCK = RIGHT_CORNER + [(0.0, 0.1, 0.0)] * 3  # a right corner, then it lets go
LEFT_LOCK = [(0.0, -0.6, -0.3)] * 15 + [(0.0, -0.1, 0.0)] * 3
CENTER = (0.0, 0.0, 0.0)


def _seen(offset, lookahead, curvature=0.0):
    return DetectionResult(found=True, offset=offset, lookahead_offset=lookahead, confidence=1.0,
                           curvature=curvature)


def _pid(on=True, flip=1, **overrides):
    cfg = dataclasses.replace(main.live_pid_base("pink"), **HOLD, **{**SETUP, **overrides})
    if not on:
        cfg = dataclasses.replace(cfg, setup_dir=0)
    elif flip == -1:
        cfg = dataclasses.replace(cfg, setup_dir=-cfg.setup_dir)
    return PIDController(cfg)


def _drive(pid, rows, flip=1):
    out = []
    for o, a, c in rows:
        out.append(pid.compute_controls(_seen(o * flip, a * flip, c * flip), DT).wheel)
    return out, pid._lock_dir


def _both(rows, flip=1, **overrides):
    """(wheels, lock dirs) with the setup off and on, frame by frame."""
    res = []
    for on in (False, True):
        pid = _pid(on, flip, **overrides)
        wheels, locks = [], []
        for o, a, c in rows:
            wheels.append(pid.compute_controls(_seen(o * flip, a * flip, c * flip), DT).wheel)
            locks.append(pid._lock_dir)
        res.append((wheels, locks))
    return res


def test_the_setup_is_off_outside_the_pink_preset():
    assert PIDConfig().setup_dir == live_pid_config().setup_dir == 0
    assert PIDConfig().setup_bias == live_pid_config().setup_bias == 0.0
    pink = main.live_pid_base("pink")
    assert pink.setup_dir == 1 and pink.setup_bias == 0.0  # no pull: straights on the center line
    for theme in ("dark", "auto", None):
        assert main.live_pid_base(theme) == live_pid_config()
    light = main.live_pid_base("light")  # the white sheet's preset: the corner lock, not this
    assert light.setup_dir == 0 and light.setup_bias == 0.0


def test_nothing_changes_before_a_right_lock():
    rows = [CENTER] * 5 + [(0.2, 0.1, 0.0)] * 10 + [(-0.3, -0.2, 0.0)] * 10 + LEFT_LOCK + [CENTER] * 25
    (off, _), (on, _) = _both(rows)
    assert on == off


@pytest.mark.parametrize("flip", [1, -1])
def test_after_a_right_lock_the_car_keeps_to_the_outside(flip):
    rows = RIGHT_LOCK + [CENTER] * 30
    (off, lock_off), (on, lock_on) = _both(rows, flip)
    assert lock_on == lock_off
    n = len(RIGHT_CORNER) + 1
    assert on[:n] == off[:n]                               # the corner and its release: unchanged
    assert abs(off[-1]) < 2.0                              # the old controller: back to center
    assert on[-1] * flip < -10.0                           # now: steers toward the outside (left)
    extra = [b - a for a, b in zip(off[n:], on[n:])]
    assert max(abs(b - a) for a, b in zip(extra, extra[1:])) < 2.0  # ramped in, no jump


def test_it_waits_until_the_car_is_back_in_from_the_outside():
    # The car leaves the corner far out (offset +0.6): steering back in is not weakened, and the
    # setup starts only once the car is back in.
    out_wide = [(0.6, 0.3, 0.0)] * 12  # the lane ahead under 0.4: the lock lets go on the first
    (off, lock_off), (on, lock_on) = _both(RIGHT_CORNER + out_wide + [CENTER] * 20)
    assert lock_on == lock_off and lock_on[len(RIGHT_CORNER)] == 0
    n = len(RIGHT_CORNER) + len(out_wide)
    assert on[:n] == off[:n]
    assert on[-1] < off[-1] - 10.0


def test_a_car_that_runs_wide_again_steers_back_in_as_before():
    # Started (the car came back in), then it drifts far out again: the offset pauses. The
    # rate-limited wheel catches up within two frames; only the integral of the few frames the
    # offset was on is left.
    rows = RIGHT_LOCK + [CENTER] * 5 + [(0.6, 0.3, 0.0)] * 10
    (off, _), (on, _) = _both(rows)
    n = len(RIGHT_LOCK) + 5
    assert on[n - 1] < off[n - 1] - 2.0                    # it had started
    assert all(abs(a - b) < 1.0 for a, b in zip(on[n + 3:], off[n + 3:]))


def test_a_left_lock_ends_it():
    rows = RIGHT_LOCK + [CENTER] * 20 + LEFT_LOCK + [CENTER] * 30
    (off, lock_off), (on, lock_on) = _both(rows)
    assert lock_on == lock_off
    assert on[len(RIGHT_LOCK) + 19] < off[len(RIGHT_LOCK) + 19] - 5.0   # on before the left
    assert abs(on[-1] - off[-1]) < 1.0                                  # gone after it


def test_a_lane_loss_stop_ends_it():
    # Off the sheet after a right corner, stopped, put back by hand: the car may be anywhere now.
    res = []
    for on in (False, True):
        pid = _pid(on)
        _drive(pid, RIGHT_LOCK + [CENTER] * 10)
        for _ in range(int(pid.config.lost_timeout_s / DT) + 5):
            pid.compute_controls(DetectionResult(found=False), DT)
        res.append(_drive(pid, [CENTER] * 30)[0])
    off, on = res
    assert abs(on[-1] - off[-1]) < 1.0


def test_reset_ends_it():
    pid = _pid()
    _drive(pid, RIGHT_LOCK + [CENTER] * 10)
    pid.reset()
    fresh = _pid()
    assert _drive(pid, [CENTER] * 20)[0] == _drive(fresh, [CENTER] * 20)[0]


def test_no_derivative_kick_when_it_starts():
    # Without a ramp the error steps by setup_bias at once; the D term (on the lane alone) must not
    # turn that step into a kick: only the P term's share is left.
    # The lane straightens slowly after the corner (its own D term small), and the setup starts
    # once the car is back in (lane error <= setup_bias), some frames after the release.
    straightening = [(0.0, 0.38 - 0.01 * k, 0.0) for k in range(20)]
    (off, _), (on, _) = _both(RIGHT_CORNER + straightening, setup_ramp_s=0.0)
    cfg = dataclasses.replace(main.live_pid_base("pink"), **SETUP)
    p_step = cfg.kp * cfg.setup_bias * (1.0 + cfg.progressive_gain * cfg.setup_bias)
    extra = [b - a for a, b in zip(off[len(RIGHT_CORNER):], on[len(RIGHT_CORNER):])]
    assert extra[0] == 0.0 and min(extra) < -5.0          # it started after the release
    assert max(abs(b - a) for a, b in zip(extra, extra[1:])) <= p_step + 1.0


def test_the_finger_approach_of_the_fifteenth_run():
    (off, lock_off), (on, lock_on) = _both(FINGER_APPROACH)
    assert lock_on == lock_off                             # same lock frames: the right 90 and the finger
    assert lock_on[4] == 1 and lock_on[24] == 0 and lock_on[51] == 1
    assert on[:25] == off[:25]                             # the right 90 and its far-out exit: as before
    straight = range(37, 51)                               # frames 687-700: the car on the right half
    assert all(on[i] < off[i] - 5.0 for i in straight)     # steers back out to the left, harder
    assert on[52] == off[52] == 100.0                      # the finger lock is full lock either way
