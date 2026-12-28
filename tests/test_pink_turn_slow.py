"""Pink live controller, sixteenth run: turns 20-25 % slower, straights unchanged.

While a corner lock is held, ``turn_throttle_cut`` takes 3 of the 4 steering-boost bytes away
(full lock 0x95 instead of 0x98 at --min-throttle 0x94 / --steer-throttle-boost 4: the right turns
of run 2026-12-15_21-35-14 yawed 23 % slower at full-lock 0x94 than at 0x97). The full mapping is
back on the frame the lock lets go; a turn never gets less than the straight's byte; and after 3 s
at full lock (a car crawling or stopped at the lower byte) the full boost is back.
"""

import dataclasses

import pytest

import main
from src.actuators.actuators import RCConfig, command_to_bytes
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import ControlCommand, DetectionResult

DT = 0.04  # 25 fps live stream
HOLD = {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}  # the runs' --pid hold.json
LIVE_RC = RCConfig(min_throttle=0x94, max_throttle=0x95, steer_throttle_boost=4, dry_run=True)

CORNER = [(0.0, 0.6, 0.3)] * 25           # 1 s in a right corner (lock from the 2nd frame)
STRAIGHT = [(0.0, 0.1, 0.0)] * 3 + [(0.0, 0.0, 0.0)] * 30   # the lock lets go, then a straight


def _seen(offset, lookahead, curvature=0.0):
    return DetectionResult(found=True, offset=offset, lookahead_offset=lookahead, confidence=1.0,
                           curvature=curvature)


def _drive(rows, flip=1, **overrides):
    """(commands, lock dirs, throttle bytes) of the pink controller over rows."""
    pid = PIDController(dataclasses.replace(main.live_pid_base("pink"), **HOLD, **overrides))
    cmds, locks = [], []
    for o, a, c in rows:
        cmds.append(pid.compute_controls(_seen(o * flip, a * flip, c * flip), DT))
        locks.append(pid._lock_dir)
    return cmds, locks, [command_to_bytes(c, LIVE_RC)[1] for c in cmds]


def test_the_turn_slow_down_is_off_outside_the_pink_preset():
    assert PIDConfig().turn_throttle_cut == live_pid_config().turn_throttle_cut == 0
    pink = main.live_pid_base("pink")
    assert pink.turn_throttle_cut == 3 and pink.turn_throttle_cut_max_s == pytest.approx(3.0)
    for theme in ("dark", "auto", None):
        assert main.live_pid_base(theme) == live_pid_config()
    light = main.live_pid_base("light")  # the white sheet's preset: the corner lock, not this
    assert light.turn_throttle_cut == 0


def test_the_cut_takes_only_steering_boost_bytes():
    def thr(wheel, speed, cut=0):
        return command_to_bytes(ControlCommand(wheel, speed, throttle_cut=cut), LIVE_RC)[1]

    assert thr(100, 25) == 0x98 and thr(-100, 25) == 0x98      # full lock today: 0x94 + 4
    assert thr(100, 25, 3) == thr(-100, 25, 3) == 0x95         # the turn slow-down
    assert thr(100, 25, 4) == thr(100, 25, 30) == 0x94         # never below the straight's byte
    assert thr(0, 100, 3) == thr(0, 100) == 0x95               # a straight is unchanged
    assert thr(100, 0, 3) == 0x80                              # stop is stop
    assert ControlCommand(0, 50).throttle_cut == 0
    assert ControlCommand(0, 50, throttle_cut=-2).throttle_cut == 0
    assert ControlCommand(0, 50, throttle_cut=99).throttle_cut == 0x20


@pytest.mark.parametrize("flip", [1, -1])
def test_a_corner_is_driven_slower_and_the_straight_after_it_is_not(flip):
    rows = CORNER + STRAIGHT
    off, lock_off, bytes_off = _drive(rows, flip, turn_throttle_cut=0)
    on, lock_on, bytes_on = _drive(rows, flip)
    assert lock_on == lock_off and [c.wheel for c in on] == [c.wheel for c in off]   # same steering
    assert [c.speed for c in on] == [c.speed for c in off]
    locked = [i for i, d in enumerate(lock_on) if d and on[i].speed > 0.0]   # (it starts parked)
    assert len(locked) >= 20
    assert all(bytes_off[i] == 0x98 and bytes_on[i] == 0x95 for i in locked if abs(on[i].wheel) == 100.0)
    free = [i for i, d in enumerate(lock_on) if not d]
    assert len(free) >= len(STRAIGHT)                          # the lock let go: the straight
    assert all(on[i].throttle_cut == 0 and bytes_on[i] == bytes_off[i] for i in free)


def test_after_3_s_at_full_lock_the_boost_comes_back():
    # A car stalled (or crawling) in a corner: the lane ahead keeps leaning in, the lock stays.
    cmds, locks, thr = _drive([(0.0, 0.6, 0.3)] * 100)
    locked = [i for i, d in enumerate(locks) if d]
    cut = [i for i in locked if cmds[i].throttle_cut]
    assert 73 <= len(cut) <= 75                                # 3 s at 25 fps
    assert all(thr[i] == 0x95 for i in cut[1:])
    assert all(cmds[i].throttle_cut == 0 and thr[i] == 0x98 for i in locked[-20:])


def test_a_dip_mid_corner_goes_on_with_the_corner_clock_and_a_new_corner_starts_again():
    dip = [(0.0, 0.1, 0.0)] * 2                # the lock lets go for a moment (after its 0.48 s)
    rows = [(0.0, 0.6, 0.3)] * 50 + dip + [(0.0, 0.6, 0.3)] * 40 + STRAIGHT + [(0.0, 0.6, 0.3)] * 25
    cmds, locks, _ = _drive(rows)
    first = range(0, 50 + len(dip) + 40)
    assert any(not locks[i] for i in range(50, 53))            # it did let go
    cut_first = sum(1 for i in first if locks[i] and cmds[i].throttle_cut)
    assert cut_first <= 76                                     # one clock for the whole corner
    assert cmds[50 + len(dip) + 39].throttle_cut == 0          # past 3 s: full boost
    new = range(len(rows) - 25, len(rows))
    assert sum(1 for i in new if locks[i] and cmds[i].throttle_cut == 3) >= 20   # a new corner: cut again


def test_a_short_lane_loss_keeps_the_cut_and_a_stop_ends_it():
    cfg = dataclasses.replace(main.live_pid_base("pink"), **HOLD)
    pid = PIDController(cfg)
    for o, a, c in CORNER[:10]:
        pid.compute_controls(_seen(o, a, c), DT)
    lost = DetectionResult(found=False)
    short = [pid.compute_controls(lost, DT) for _ in range(3)]  # the lane leaves the view mid-corner
    assert all(c.throttle_cut == 3 and c.wheel == 100.0 for c in short)
    for _ in range(int(cfg.lost_timeout_s / DT) + 3):
        last = pid.compute_controls(lost, DT)
    assert last.throttle_cut == 0 and command_to_bytes(last, LIVE_RC)[1] == 0x80
