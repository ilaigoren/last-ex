"""Pink live controller, run 2026-12-28_13-27-51: in the second left before the lobe hairpin the 0.48 s
minimum lock kept full left until the lane ahead already pointed 0.28 to the RIGHT, and the car
over-rotated and lost the lane. ``corner_lock_cross_release`` ends the minimum lock of a left as soon as
the lane ahead has crossed over; right turns (the hairpins, whose far point swings across for a few
frames mid-turn) keep it.

The sequence is the logged detections (offset, lookahead, curvature) of that run.
"""

import dataclasses

import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import DetectionResult

DT = 0.04  # 25 fps live stream
HOLD = {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}  # the run's --pid hold.json

# Frames 380-412. The lock arms at 394; the lookahead is +0.024 at 405 (index 25) and +0.106 at 406.
SECOND_LEFT = [(0.56, -0.121, -0.2), (0.67, -0.05, -0.31), (0.76, -0.094, -0.29), (0.85, -0.104, -0.21),
               (0.95, -0.066, -0.14), (0.98, -0.069, -0.1), (0.99, -0.084, -0.07), (0.97, -0.111, -0.05),
               (0.9, -0.136, -0.04), (0.71, -0.18, -0.02), (0.52, -0.252, -0.02), (0.37, -0.33, -0.07),
               (0.23, -0.374, -0.05), (0.05, -0.468, -0.03), (-0.0, -0.574, -0.02), (-0.13, -0.621, 0.12),
               (-0.29, -0.612, 0.09), (-0.43, -0.691, 0.28), (-0.56, -0.557, 0.32), (-0.72, -0.469, 0.34),
               (-0.81, -0.441, 0.35), (-0.85, -0.359, 0.35), (-0.85, -0.262, 0.35), (-0.85, -0.165, 0.35),
               (-0.83, -0.062, 0.17), (-0.81, 0.024, 0.3), (-0.78, 0.106, 0.29), (-0.74, 0.192, 0.2),
               (-0.69, 0.284, 0.14), (-0.58, 0.326, 0.1), (-0.48, 0.377, 0.07), (-0.38, 0.27, 0.05),
               (-0.27, 0.262, 0.15)]
CROSSED = 26  # index of the first lookahead >= +0.10


def _wheels(rows, flip=1, **overrides):
    pid = PIDController(dataclasses.replace(main.live_pid_base("pink"), **HOLD, **overrides))
    return [pid.compute_controls(DetectionResult(found=True, offset=o * flip, lookahead_offset=a * flip,
                                                 confidence=1.0, curvature=c * flip), DT).wheel
            for o, a, c in rows]


def test_early_release_is_on_in_the_pink_preset_only():
    assert PIDConfig().corner_lock_cross_release == live_pid_config().corner_lock_cross_release == 0.0
    assert main.live_pid_base("light").corner_lock_cross_release == 0.0
    assert main.live_pid_base("pink").corner_lock_cross_release == pytest.approx(0.10)


def test_a_left_lets_go_once_the_lane_ahead_points_right():
    old, new = _wheels(SECOND_LEFT, corner_lock_cross_release=0.0), _wheels(SECOND_LEFT)
    assert old[CROSSED] == -100.0               # the minimum lock held on
    assert new[:CROSSED] == old[:CROSSED]       # nothing changes before the lane has crossed over
    assert new[CROSSED - 1] == -100.0           # +0.024 is not enough
    assert new[CROSSED] > -100.0


def test_the_same_turn_to_the_right_keeps_its_minimum_lock():
    old = _wheels(SECOND_LEFT, flip=-1, corner_lock_cross_release=0.0)
    assert _wheels(SECOND_LEFT, flip=-1) == old
    assert old[CROSSED] == 100.0


def test_without_a_hairpin_side_it_does_nothing():
    off = _wheels(SECOND_LEFT, setup_dir=0, corner_lock_cross_release=0.0)
    assert _wheels(SECOND_LEFT, setup_dir=0) == off
