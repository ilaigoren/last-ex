"""Pink live controller, run 2026-12-28_15-59-26 (synced with the top-down clip): 0 of 4 lobe hairpins.

1. The second left before the lobe started too late and let go with the lane still left of the car (near
   offset -0.47..-0.68), so the car entered the lobe on its inside and could not turn tightly enough to
   stay on the sheet. ``corner_lock_arm_level`` starts it sooner, ``corner_lock_second_inside`` holds it
   until the car is back near the line.
2. Half-way round two hairpins a doubtful sighting ended the lock and the car went straight off.
   ``corner_lock_sure`` keeps the lock through sightings below that confidence.

The sequences are the logged detections (offset, lookahead, curvature, confidence).
"""

import dataclasses

import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import DetectionResult

DT = 0.04  # 25 fps live stream
HOLD = {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}  # the run's --pid hold.json
AS_DRIVEN = {"corner_lock_arm_from_s": 0.3, "corner_lock_arm_level": 0.0, "corner_lock_second_inside": 0.0,
             "corner_lock_sure": 0.0}
LOST = None

LEFTS_1_FIRST = 311
# Attempt 1: first left, short leg, second left (it armed at 351 and let go at 370, near offset -0.56).
LEFTS_1 = [(0.261, -0.589, 0.036, 0.96), (0.261, -0.655, -0.097, 0.86), (0.227, -0.728, -0.068, 1.0),
           (0.2, -0.772, -0.047, 1.0), (0.142, -0.733, -0.033, 0.89), (0.09, -0.642, -0.023, 0.71),
           (-0.039, -0.818, -0.016, 0.88), (-0.205, -0.913, -0.011, 0.78), (-0.348, -0.937, -0.008, 0.86),
           (-0.436, -0.944, -0.006, 0.92), (-0.5, -0.93, -0.004, 1.0), (-0.536, -0.969, -0.003, 1.0),
           (-0.582, -0.939, -0.002, 1.0), (-0.609, -0.913, -0.001, 1.0), (-0.594, -0.876, -0.001, 1.0),
           (-0.61, -0.881, -0.001, 1.0), (-0.616, -0.825, -0.0, 1.0), (-0.622, -0.919, -0.0, 1.0),
           (-0.617, -0.958, -0.0, 1.0), (-0.601, -0.957, -0.0, 1.0), (-0.583, -0.897, -0.087, 1.0),
           (-0.567, -0.749, -0.061, 1.0), (-0.528, -0.691, -0.042, 1.0), (-0.492, -0.762, -0.03, 1.0),
           (-0.457, -0.645, -0.021, 1.0), (-0.418, -0.756, -0.015, 1.0), (-0.376, -0.774, -0.01, 1.0),
           (-0.298, -0.728, -0.007, 1.0), (-0.227, -0.636, -0.005, 1.0), (-0.143, -0.591, -0.056, 1.0),
           (-0.067, -0.536, -0.275, 1.0), (0.009, -0.315, -0.329, 1.0), (0.142, -0.355, -0.282, 1.0),
           (0.263, -0.357, -0.197, 1.0), (0.373, -0.183, -0.31, 1.0), (0.487, -0.157, -0.279, 1.0),
           (0.593, -0.188, -0.332, 1.0), (0.74, -0.192, -0.233, 1.0), (0.817, -0.2, -0.163, 1.0),
           (0.847, -0.238, -0.114, 1.0), (0.891, -0.245, -0.08, 1.0), (0.732, -0.304, -0.056, 1.0),
           (0.742, -0.445, -0.039, 0.68), (0.672, -0.51, -0.027, 1.0), (0.283, -0.581, -0.019, 1.0),
           (0.134, -0.627, -0.013, 1.0), (-0.5, -0.832, -0.009, 0.9), (-0.44, -0.809, -0.007, 1.0),
           (-0.519, -0.836, -0.005, 1.0), (-0.589, -0.787, -0.003, 1.0), (-0.581, -0.65, -0.002, 0.92),
           (-0.563, -0.728, -0.002, 1.0), (-0.663, -0.686, -0.001, 1.0), (-0.693, -0.521, 0.052, 1.0),
           (-0.69, -0.343, 0.036, 1.0), (-0.682, -0.195, 0.272, 1.0), (-0.669, -0.074, 0.19, 1.0),
           (-0.628, 0.032, 0.133, 1.0), (-0.592, 0.086, 0.093, 1.0), (-0.557, 0.136, 0.065, 1.0),
           (-0.505, 0.257, 0.046, 1.0), (-0.454, 0.359, 0.032, 1.0), (-0.307, 0.376, 0.022, 1.0),
           (-0.168, 0.245, 0.103, 1.0), (-0.039, 0.315, 0.072, 1.0), (0.092, 0.447, 0.05, 1.0),
           (0.202, 0.658, 0.193, 1.0)]

LEFTS_6_FIRST = 1525
# Attempt 6: the same pair (armed at 1563, let go at 1580).
LEFTS_6 = [(0.085, -0.402, 0.114, 1.0), (0.096, -0.278, 0.08, 1.0), (-0.01, -0.384, -0.06, 1.0),
           (0.073, -0.435, -0.126, 1.0), (0.103, -0.456, -0.088, 1.0), (0.125, -0.485, -0.202, 1.0),
           (0.123, -0.599, -0.142, 1.0), (0.096, -0.518, -0.099, 0.82), (-0.008, -0.697, -0.069, 1.0),
           (-0.136, -0.815, -0.049, 1.0), (-0.275, -0.884, -0.034, 0.94), (-0.378, -0.801, -0.024, 0.79),
           (-0.436, -0.304, -0.017, 1.0), (-0.485, 0.061, -0.012, 1.0), (-0.515, -0.031, -0.008, 1.0),
           (-0.523, -0.435, -0.134, 1.0), (-0.508, -0.593, -0.094, 1.0), (-0.51, -0.804, -0.066, 1.0),
           (-0.491, -0.851, -0.046, 1.0), (-0.472, -0.85, -0.032, 1.0), (-0.458, -0.831, -0.023, 1.0),
           (-0.455, -0.807, -0.016, 1.0), (-0.472, -0.776, -0.011, 1.0), (-0.62, -0.67, -0.008, 1.0),
           (-0.397, -0.626, -0.059, 1.0), (-0.293, -0.451, -0.231, 1.0), (-0.224, -0.35, -0.162, 1.0),
           (-0.16, -0.325, -0.231, 1.0), (-0.051, -0.239, -0.301, 1.0), (0.017, -0.285, -0.283, 1.0),
           (0.108, -0.342, -0.198, 1.0), (0.194, -0.241, -0.139, 1.0), (0.28, -0.274, -0.097, 1.0),
           (0.327, -0.317, -0.287, 1.0), (0.349, -0.348, -0.334, 1.0), (0.369, -0.311, -0.314, 1.0),
           (0.373, -0.2, -0.341, 1.0), (0.374, -0.368, -0.239, 1.0), (0.356, -0.443, -0.167, 1.0),
           (0.308, -0.426, 0.108, 1.0), (0.282, -0.461, 0.076, 1.0), (0.147, -0.52, 0.053, 1.0),
           (-0.536, -0.784, 0.037, 1.0), (-0.487, -0.667, 0.026, 0.19), (-0.487, -0.85, 0.156, 0.79),
           (-0.402, -0.933, 0.11, 1.0), (-0.356, -0.91, 0.077, 1.0), (-0.416, -0.822, 0.054, 1.0),
           (-0.505, -0.866, 0.038, 1.0), (-0.533, -0.87, 0.026, 1.0), (-0.537, -0.809, 0.018, 1.0),
           (-0.542, -0.846, 0.013, 1.0), (-0.546, -0.682, 0.009, 1.0), (-0.53, -0.612, 0.006, 1.0),
           (-0.513, -0.546, 0.129, 1.0), (-0.492, -0.303, 0.232, 1.0), (-0.458, -0.252, 0.162, 1.0),
           (-0.424, -0.028, 0.113, 1.0), (-0.337, -0.026, 0.079, 1.0), (-0.277, 0.262, 0.056, 1.0),
           (-0.214, 0.438, 0.276, 1.0), (-0.168, 0.568, 0.193, 1.0), (-0.137, 0.518, 0.135, 1.0)]

FINGER_FIRST = 630
# Attempt 2: the finger hairpin; the lane was read on the bare floor from 651, the lock let go at 659.
FINGER = [(0.122, 0.578, 0.112, 1.0), (0.142, 0.427, 0.078, 1.0), (0.148, 0.353, 0.147, 1.0),
          (0.117, 0.272, 0.103, 1.0), (0.089, 0.205, 0.072, 1.0), (0.063, 0.23, 0.05, 1.0), (0.033, 0.217, 0.035, 1.0),
          (0.002, 0.187, 0.025, 1.0), (-0.018, 0.24, 0.017, 1.0), (-0.011, 0.262, 0.175, 1.0),
          (0.03, 0.298, 0.123, 1.0), (0.108, 0.444, 0.325, 1.0), (0.143, 0.279, 0.427, 0.94),
          (0.199, 0.346, 0.401, 1.0), (0.501, 0.673, 0.281, 1.0), (0.344, 0.853, 0.197, 1.0),
          (0.359, 0.934, 0.138, 0.96), (0.455, 0.97, 0.096, 0.88), (0.507, 0.987, 0.067, 0.79),
          (0.319, 0.78, 0.047, 0.83), (0.218, 0.688, 0.033, 0.65), (-0.251, 0.519, 0.023, 0.29),
          (-0.201, 0.43, 0.016, 1.0), (-0.064, 0.492, 0.011, 0.88), (-0.042, 0.521, 0.008, 1.0),
          (-0.026, 0.351, 0.006, 0.97), (-0.091, 0.402, 0.004, 1.0), (0.041, 0.263, -0.124, 0.85),
          (0.083, 0.191, -0.087, 0.85), (-0.064, 0.305, -0.061, 0.75), (-0.147, 0.302, -0.043, 0.71),
          (-0.202, 0.246, -0.03, 0.67), (-0.235, 0.422, 0.027, 0.67), (-0.284, 0.498, 0.019, 0.75),
          (-0.309, 0.321, 0.013, 0.62), (-0.295, 0.412, 0.009, 0.67), (-0.234, 0.454, 0.007, 0.62),
          (-0.139, 0.466, 0.005, 0.58)]

LOBE_FIRST = 795
# Attempt 3: the lobe hairpin; the lock let go at 822.
LOBE = [(-0.368, 0.287, 0.159, 1.0), (-0.374, 0.358, 0.111, 1.0), (-0.295, 0.431, 0.078, 1.0),
        (-0.199, 0.381, 0.055, 1.0), (-0.095, 0.271, 0.038, 1.0), (0.047, 0.346, 0.027, 0.9),
        (0.247, 0.697, 0.019, 0.9), (0.298, 0.779, 0.013, 0.69), (0.273, 0.722, 0.009, 0.21),
        (0.209, 0.875, 0.006, 0.5), (-0.273, 0.756, -0.122, 0.6), (-0.273, 0.756, -0.122, 0.42),
        (-0.543, 0.357, -0.668, 0.74), (-0.492, 0.306, -0.805, 0.81), (-0.099, 0.38, -0.756, 0.86),
        (0.134, 0.455, -0.529, 1.0), (0.241, 0.703, -0.6, 0.25), (0.734, 0.786, -0.564, 0.22), LOST,
        (0.65, 0.771, -0.395, 0.88), (0.289, 0.71, -0.276, 0.69), (0.193, 0.685, -0.193, 0.71),
        (0.161, 0.645, -0.135, 0.62), (0.162, 0.579, -0.095, 0.74), (0.212, 0.524, -0.066, 0.81),
        (0.205, 0.473, -0.046, 0.76), (0.219, 0.465, -0.033, 0.68), (0.248, 0.384, -0.023, 0.74),
        (0.231, 0.245, -0.016, 0.64), (0.186, 0.198, -0.011, 0.56), (0.12, 0.135, -0.008, 0.42), LOST, LOST]


def _run(rows, flip=1, theme="pink", **overrides):
    """(lock direction, wheel, stopped) per frame."""
    pid = PIDController(dataclasses.replace(main.live_pid_base(theme), **{**HOLD, **overrides}))
    out = []
    for row in rows:
        o, a, c, sure = row or (0.0, 0.0, 0.0, 0.0)
        cmd = pid.compute_controls(DetectionResult(found=row is not LOST, offset=o * flip, lookahead_offset=a * flip,
                                                   confidence=sure, curvature=c * flip), DT)
        out.append((pid._lock_dir, cmd.wheel, cmd.speed == 0))
    return out


def _locks(rows, **kw):
    return [lock for lock, _, _ in _run(rows, **kw)]


def test_the_new_settings_are_on_in_the_pink_preset_only():
    names = ("corner_lock_arm_level", "corner_lock_second_inside", "corner_lock_sure")
    others = [PIDConfig(), live_pid_config()] + [main.live_pid_base(t) for t in ("light", "dark", "auto")]
    assert all(getattr(cfg, name) == 0.0 for cfg in others for name in names)
    pink = main.live_pid_base("pink")
    assert [getattr(pink, name) for name in names] == pytest.approx([0.3, 0.3, 0.8])
    assert pink.setup_bias == 0.0  # straights stay centered


@pytest.mark.parametrize("rows, first, armed, let_go, sooner, longer", [
    (LEFTS_1, LEFTS_1_FIRST, 351, 370, 5, 3),
    (LEFTS_6, LEFTS_6_FIRST, 1563, 1580, 7, 4),
])
def test_the_second_left_starts_sooner_and_brings_the_car_back_to_the_line(rows, first, armed, let_go, sooner,
                                                                           longer):
    old, new = _locks(rows, **AS_DRIVEN), _locks(rows)
    armed, let_go = armed - first, let_go - first
    assert old[armed - 1] == 0 and old[armed:let_go] == [-1] * (let_go - armed) and old[let_go] == 0  # as driven
    start, end = armed - sooner, let_go + longer
    assert new[:start] == old[:start]                    # the first left is untouched
    assert new[start:end] == [-1] * (end - start)        # one lock, without a gap
    assert new[end] == 0 and new[end:] == old[end:]      # the lobe's own lock comes when it did
    assert rows[let_go][0] < -0.45 and rows[end][0] > -0.32


@pytest.mark.parametrize("rows, first, let_go", [(FINGER, FINGER_FIRST, 659), (LOBE, LOBE_FIRST, 822)])
def test_a_doubtful_sighting_does_not_end_a_hairpin(rows, first, let_go):
    old, new = _run(rows, **AS_DRIVEN), _run(rows)
    let_go -= first
    assert old[let_go - 1][0] == 1 and old[let_go][0] == 0 and old[let_go][1] < 100.0  # as driven
    assert new[:let_go] == old[:let_go]
    assert all(lock == 1 and wheel == 100.0 for lock, wheel, _ in new[let_go:])


ENTRY = [(0.0, 0.9, 0.3, 1.0)] * 20  # 0.8 s of a right corner, past its minimum lock


def test_a_sure_sighting_ends_the_hairpin_as_before():
    rows = ENTRY + [(0.0, 0.0, 0.0, 0.8)] * 10
    new = _locks(rows)
    assert new == _locks(rows, **AS_DRIVEN) and new[-1] == 0


def test_doubt_holds_the_lock_for_two_seconds_at_most():
    locks = _locks(ENTRY + [(0.0, 0.0, 0.0, 0.5)] * 60)
    held = locks[locks.index(1):].index(0) * DT
    assert 2.0 <= held <= 2.0 + 3 * DT


def test_a_lost_lane_still_stops_the_car_in_the_hairpin():
    rows = ENTRY + [LOST] * 15
    old, new = _run(rows, **AS_DRIVEN), _run(rows)
    assert [s for _, _, s in new] == [s for _, _, s in old]
    assert new[-1][2] and new[-1][0] == 0


def test_doubt_neither_starts_a_lock_nor_holds_a_left():
    straight = [(0.0, 0.1, 0.0, 0.5)] * 30
    assert set(_locks(straight)) == {0}
    left = [(o, -a, -c, sure) for o, a, c, sure in ENTRY] + [(0.0, 0.0, 0.0, 0.5)] * 20
    assert _locks(left) == _locks(left, **AS_DRIVEN)


def test_a_straight_after_a_left_does_not_arm_on_the_lower_level():
    first = [(0.0, -0.8, -0.3, 1.0)] * 20
    for leg in ((0.0, -0.1, 0.0, 1.0), (0.4, -0.12, 0.0, 1.0), (0.3, 0.1, 0.0, 1.0)):
        assert _locks(first + [leg] * 40)[-30:] == [0] * 30


@pytest.mark.parametrize("rows", [LEFTS_1, LEFTS_6])
def test_mirrored_turns_and_tracks_without_a_hairpin_side_are_unchanged(rows):
    assert _run(rows, flip=-1) == _run(rows, flip=-1, **{**AS_DRIVEN, "corner_lock_sure": 0.8})
    assert _run(rows, setup_dir=0) == _run(rows, setup_dir=0, **AS_DRIVEN)


@pytest.mark.parametrize("theme", ["light", "dark", "auto"])
def test_other_themes_drive_the_failure_frames_as_before(theme):
    for rows in (LEFTS_1, LEFTS_6, FINGER, LOBE):
        assert _run(rows, theme=theme) == _run(rows, theme=theme, **AS_DRIVEN)
