"""Pink live controller, seventeenth run: the first (finger) hairpin's lock no longer lets go part-way.

Slowed down (turn_throttle_cut), the car reaches the point of the finger hairpin where the far point
dips for a few frames only after the 0.48 s minimum lock, with the car on the inside of the turn, and
the lock let go there (5 of 9 passes, 3 for good). ``corner_lock_hairpin_s`` holds a right lock
(setup_dir) with the car on its inside up to 0.7 s at full lock. Not for a car on the outside (the end
of a 90-degree corner), not for left locks, not without the slow-down, not for a re-arm, not off pink.
"""

import dataclasses

import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import DetectionResult

DT = 0.04  # 25 fps live stream
HOLD = {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}  # the runs' --pid hold.json

TURN_IN = [(0.0, 0.6, 0.3)] * 16        # lock from the 2nd frame: past the 0.48 s minimum lock
DIP_INSIDE = [(-0.45, 0.1, 0.0)] * 3    # the far point dips, the car on the inside of the turn
DIP_OUTSIDE = [(0.2, 0.1, 0.0)] * 3     # the same dip with the car on the outside (a 90's end)
BACK = [(-0.2, 0.7, 0.0)] * 10          # the far point is back: the hairpin goes on
DIP = range(len(TURN_IN), len(TURN_IN) + 3)


def _seen(offset, lookahead, curvature=0.0):
    return DetectionResult(found=True, offset=offset, lookahead_offset=lookahead, confidence=1.0,
                           curvature=curvature)


def _drive(rows, flip=1, **overrides):
    """(lock dirs, seconds at full lock) of the pink controller, frame by frame."""
    pid = PIDController(dataclasses.replace(main.live_pid_base("pink"), **HOLD, **overrides))
    locks, full = [], []
    for o, a, c in rows:
        pid.compute_controls(_seen(o * flip, a * flip, c * flip), DT)
        locks.append(pid._lock_dir)
        full.append(pid._full_time)
    return locks, full


def test_the_hairpin_hold_is_pink_only():
    assert PIDConfig().corner_lock_hairpin_s == live_pid_config().corner_lock_hairpin_s == 0.0
    pink = main.live_pid_base("pink")
    assert pink.corner_lock_hairpin_s == pytest.approx(0.7)
    assert pink.corner_lock_hairpin_inside == pytest.approx(0.3)
    assert pink.setup_dir == 1 and pink.turn_throttle_cut > 0      # what it needs
    for theme in ("dark", "auto", None):
        assert main.live_pid_base(theme) == live_pid_config()
    light = main.live_pid_base("light")  # the white sheet's preset: the corner lock, not this
    assert light.corner_lock_hairpin_s == 0.0


def test_a_dip_with_the_car_inside_no_longer_lets_the_lock_go():
    rows = TURN_IN + DIP_INSIDE + BACK
    before, full = _drive(rows, corner_lock_hairpin_s=0.0)
    assert 0.48 <= full[len(TURN_IN) - 1] < 0.6                   # past the minimum lock
    assert any(before[i] == 0 for i in DIP)                # it let go mid-hairpin
    now, _ = _drive(rows)
    assert all(d == 1 for d in now[1:])                           # held through the dip and on


def test_the_end_of_a_90_with_the_car_outside_lets_go_as_before():
    rows = TURN_IN + DIP_OUTSIDE + BACK
    assert _drive(rows) == _drive(rows, corner_lock_hairpin_s=0.0)
    assert any(d == 0 for d in _drive(rows)[0][len(TURN_IN):len(TURN_IN) + 3])


def test_the_hold_ends_at_0_7_s_at_full_lock():
    rows = TURN_IN + [(-0.45, 0.1, 0.0)] * 15                       # the far point does not come back
    locks, full = _drive(rows)
    out = next(i for i in range(len(TURN_IN), len(rows)) if locks[i] == 0)
    assert 0.7 <= full[out] < 0.7 + DT + 1e-9                     # let go once 0.7 s was reached
    assert all(full[i] < 0.7 for i in range(len(TURN_IN), out))


@pytest.mark.parametrize("overrides", [{"turn_throttle_cut": 0}, {"setup_dir": 0}])
def test_no_hold_without_the_slow_down_or_the_setup_direction(overrides):
    rows = TURN_IN + DIP_INSIDE + BACK
    locks, _ = _drive(rows, **overrides)
    assert locks == _drive(rows, corner_lock_hairpin_s=0.0, **overrides)[0]
    assert any(locks[i] == 0 for i in DIP)


def test_left_locks_are_not_held():
    rows = TURN_IN + DIP_INSIDE + BACK
    locks, _ = _drive(rows, flip=-1)
    assert locks == _drive(rows, flip=-1, corner_lock_hairpin_s=0.0)[0]
    assert any(locks[i] == 0 for i in DIP)


def test_a_re_armed_lock_is_not_held():
    # A lock that lets go (car outside) and re-arms within 0.5 s is not fresh: no minimum lock, no hold.
    rows = TURN_IN + [(0.2, 0.1, 0.0)] * 2 + TURN_IN + DIP_INSIDE
    locks, _ = _drive(rows)
    assert locks == _drive(rows, corner_lock_hairpin_s=0.0)[0]
    second = 2 * len(TURN_IN) + 2
    assert any(locks[i] == 0 for i in range(second, second + 3))
