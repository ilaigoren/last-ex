"""Pink live controller, run 2026-12-28_15-07-45: in the second left before the lobe hairpin the lock let
go as soon as its 0.48 s minimum was over, with the lane still far to the left (near offset -0.79, far
point -0.35): the synced top-down clip shows the car ~20 degrees short of the leg. It drifted to the inside
of the lobe and left the sheet at the exit. ``corner_lock_outside_s`` keeps a left lock while the lane is
still that far to the left, until the lane ahead has crossed over (``corner_lock_cross_release``).

The sequence is the logged detections (offset, lookahead, curvature) of that run.
"""

import dataclasses

import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import DetectionResult

DT = 0.04  # 25 fps live stream
HOLD = {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}  # the run's --pid hold.json

# Frames 516-551. The lock arms at 527; it let go at 540 (index 24), the lane ahead crosses +0.10 at 543.
SECOND_LEFT = [(0.209, -0.34, -0.328), (0.316, -0.3, -0.152), (0.406, -0.182, -0.106), (0.475, -0.108, -0.074),
               (0.528, -0.159, -0.052), (0.577, -0.115, -0.036), (0.584, -0.246, -0.025), (0.559, -0.321, -0.018),
               (0.506, -0.387, -0.012), (0.421, -0.45, -0.009), (0.234, -0.51, 0.188), (0.072, -0.642, 0.132),
               (-0.074, -0.734, 0.092), (-0.228, -0.815, 0.064), (-0.385, -0.895, 0.045), (-0.371, -0.931, -0.089),
               (-0.425, -0.863, -0.062), (-0.693, -0.938, -0.653), (-0.801, -0.938, -0.614), (-0.84, -0.747, -0.43),
               (-0.85, -0.563, -0.301), (-0.846, -0.726, -0.211), (-0.836, -0.665, -0.147), (-0.814, -0.394, -0.103),
               (-0.792, -0.352, -0.072), (-0.747, -0.13, -0.009), (-0.702, 0.013, -0.006), (-0.661, 0.115, 0.127),
               (-0.631, 0.206, 0.089), (-0.583, 0.06, 0.062), (-0.517, 0.236, 0.044), (-0.506, 0.209, 0.031),
               (-0.468, 0.34, 0.021), (-0.398, 0.41, 0.015), (-0.359, 0.37, 0.01), (-0.236, 0.367, 0.007)]
LET_GO, CROSSED = 540 - 516, 543 - 516


def _locks(rows, flip=1, **overrides):
    pid = PIDController(dataclasses.replace(main.live_pid_base("pink"), **HOLD, **overrides))
    out = []
    for o, a, c in rows:
        wheel = pid.compute_controls(DetectionResult(found=True, offset=o * flip, lookahead_offset=a * flip,
                                                     confidence=1.0, curvature=c * flip), DT).wheel
        out.append((pid._lock_dir, wheel))
    return out


def test_outside_hold_is_on_in_the_pink_preset_only():
    assert PIDConfig().corner_lock_outside_s == live_pid_config().corner_lock_outside_s == 0.0
    for theme in ("light", "dark", "auto"):
        assert main.live_pid_base(theme).corner_lock_outside_s == 0.0
    pink = main.live_pid_base("pink")
    assert (pink.corner_lock_outside_s, pink.corner_lock_outside) == pytest.approx((0.75, 0.5))
    assert pink.setup_bias == 0.0  # straights stay centered


def test_a_left_holds_while_the_lane_is_still_far_left_and_ends_when_it_crosses():
    old, new = _locks(SECOND_LEFT, corner_lock_outside_s=0.0), _locks(SECOND_LEFT)
    assert old[LET_GO - 1][0] == -1 and old[LET_GO][0] == 0  # as driven
    assert new[:LET_GO] == old[:LET_GO]
    assert all(lock == (-1, -100.0) for lock in new[LET_GO:CROSSED])
    assert new[CROSSED][0] == 0 and new[CROSSED][1] > -100.0


def test_near_the_line_the_lock_lets_go_as_before():
    rows = SECOND_LEFT[:LET_GO] + [(-0.45, a, c) for _, a, c in SECOND_LEFT[LET_GO:]]
    assert _locks(rows) == _locks(rows, corner_lock_outside_s=0.0)


def test_the_hold_ends_after_its_maximum():
    rows = SECOND_LEFT[:LET_GO] + [(-0.79, -0.35, 0.0)] * 25  # the lane never comes back
    held = [lock for lock, _ in _locks(rows)]
    start = held.index(-1)
    seconds = held[start:].index(0) * DT
    assert 0.75 <= seconds <= 0.75 + 3 * DT


def test_right_turns_and_tracks_without_a_hairpin_side_are_unchanged():
    assert _locks(SECOND_LEFT, flip=-1) == _locks(SECOND_LEFT, flip=-1, corner_lock_outside_s=0.0)
    assert (_locks(SECOND_LEFT, setup_dir=0)
            == _locks(SECOND_LEFT, setup_dir=0, corner_lock_outside_s=0.0))
