"""Pink live controller, run 2026-12-28_15-27-56: on all three tries the car left the sheet at the lobe
hairpin. It came out of the first left near the left border, the inside of the second left; that shifts
the far point to the right, so the second left locked late and ran wide to the inside of the lobe.
``corner_lock_arm_inside`` counts a share of the inside near offset in the arming test of a left that
follows a real left, as ``corner_lock_inside`` already does in the release test.

The sequence is the logged detections (offset, lookahead, curvature) of the second try.
"""

import dataclasses

import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import DetectionResult

DT = 0.04  # 25 fps live stream
HOLD = {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}  # the run's --pid hold.json

# Frames 790-863: the first left, the short leg, the second left (it armed at 844).
FIRST = 790
LEFTS = [(0.41, -0.194, -0.018), (0.406, -0.213, -0.013), (0.397, -0.214, -0.009), (0.382, -0.195, 0.148),
         (0.354, -0.368, 0.253), (0.345, -0.525, 0.177), (0.334, -0.594, 0.124), (0.303, -0.537, -0.022),
         (0.099, -0.633, -0.015), (0.225, -0.718, -0.011), (0.257, -0.75, -0.008), (0.251, -0.705, -0.156),
         (0.224, -0.589, -0.789), (0.193, -0.695, -0.742), (0.09, -0.761, -0.519), (-0.006, -0.791, -0.363),
         (-0.099, -0.686, -0.254), (-0.188, -0.709, -0.178), (-0.271, -0.775, -0.125), (-0.349, -0.847, -0.087),
         (-0.393, -0.867, -0.061), (-0.419, -0.88, -0.043), (-0.442, -0.864, -0.03), (-0.463, -0.877, -0.021),
         (-0.471, -0.91, -0.145), (-0.475, -0.955, -0.071), (-0.475, -0.912, -0.05), (-0.484, -0.698, -0.035),
         (-0.476, -0.708, -0.024), (-0.595, -0.516, -0.017), (-0.632, -0.396, -0.012), (-0.482, -0.523, -0.008),
         (-0.415, -0.623, -0.006), (-0.371, -0.579, 0.126), (-0.307, -0.513, 0.055), (-0.263, -0.629, -0.114),
         (-0.232, -0.598, -0.234), (-0.231, -0.673, -0.321), (-0.227, -0.713, -0.343), (-0.176, -0.657, -0.322),
         (-0.129, -0.398, -0.226), (-0.076, -0.222, -0.158), (-0.011, -0.14, -0.111), (0.06, -0.286, -0.077),
         (0.188, -0.28, -0.013), (0.288, -0.232, -0.009), (0.359, -0.103, -0.006), (0.401, -0.173, -0.058),
         (0.414, -0.214, -0.041), (0.394, -0.382, -0.028), (0.394, -0.339, -0.02), (0.356, -0.323, -0.014),
         (0.261, -0.388, -0.01), (0.14, -0.595, -0.007), (-0.034, -0.573, 0.148), (-0.21, -0.784, 0.104),
         (-0.37, -0.895, 0.21), (-0.519, -0.816, 0.147), (-0.664, -0.917, 0.103), (-0.843, -0.963, 0.072),
         (-0.934, -0.983, 0.05), (-0.967, -0.992, 0.035), (-0.982, -0.964, 0.025), (-0.986, -0.878, 0.017),
         (-0.972, -0.725, 0.012), (-0.958, -0.832, 0.008), (-0.951, -0.857, 0.006), (-0.93, -0.77, 0.004),
         (-0.909, -0.352, 0.056), (-0.862, -0.104, 0.277), (-0.816, -0.258, 0.194), (-0.772, -0.015, 0.135),
         (-0.742, 0.123, 0.296), (-0.699, 0.205, 0.207)]
# What this file is about, without the later additions (tests/test_pink_hairpin_entry.py):
ALONE = {"corner_lock_arm_from_s": 0.3, "corner_lock_arm_level": 0.0, "corner_lock_second_inside": 0.0,
         "corner_lock_sure": 0.0}
OFF = {**ALONE, "corner_lock_arm_inside": 0.0}

# Run 2026-12-28_15-44-14, frames 908-975: the second left armed at 955, 0.40 s after the first let go, and
# let go again at 959 with the lane still to the left. The lane ahead crosses +0.10 at 967.
SHORT_FIRST = 908
SHORT = [(0.059, -0.224, -0.032), (0.118, -0.229, -0.022), (0.122, -0.318, -0.147), (0.111, -0.468, -0.103),
         (0.0, -0.611, -0.072), (-0.114, -0.73, -0.05), (-0.239, -0.741, -0.035), (-0.181, -0.871, -0.025),
         (-0.235, -0.791, -0.017), (-0.277, -0.906, -0.012), (-0.456, -0.958, -0.008), (-0.673, -0.981, -0.006),
         (-0.599, -0.882, -0.004), (-0.651, -0.947, -0.003), (-0.51, -0.894, -0.002), (-0.572, -0.907, -0.001),
         (-0.825, -0.901, -0.001), (-0.906, -0.871, -0.001), (-0.93, -0.861, -0.0), (-0.925, -0.695, -0.0),
         (-0.905, -0.675, -0.0), (-0.876, -0.67, -0.0), (-0.849, -0.616, -0.0), (-0.819, -0.458, -0.0),
         (-0.754, -0.337, -0.0), (-0.7, -0.401, -0.128), (-0.643, -0.396, -0.089), (-0.581, -0.369, -0.193),
         (-0.511, -0.525, -0.198), (-0.371, -0.34, -0.22), (-0.294, -0.468, -0.256), (-0.227, -0.476, -0.239),
         (-0.18, -0.507, -0.227), (-0.145, -0.53, -0.257), (-0.074, -0.553, -0.18), (-0.003, -0.542, -0.308),
         (0.046, -0.393, -0.289), (0.064, -0.378, -0.202), (0.074, -0.444, -0.142), (0.165, -0.522, -0.099),
         (0.243, -0.416, -0.069), (0.304, -0.341, -0.049), (0.361, -0.263, -0.034), (0.421, -0.291, -0.024),
         (0.463, -0.259, -0.017), (0.46, -0.299, -0.012), (0.422, -0.327, -0.008), (0.36, -0.341, -0.006),
         (0.293, -0.352, -0.004), (0.129, -0.376, 0.149), (-0.018, -0.439, 0.165), (-0.146, -0.359, 0.115),
         (-0.269, -0.287, 0.081), (-0.398, -0.237, 0.057), (-0.553, -0.363, 0.24), (-0.604, -0.195, 0.232),
         (-0.612, -0.279, 0.162), (-0.606, -0.238, 0.303), (-0.576, -0.027, 0.285), (-0.569, 0.131, 0.199),
         (-0.569, -0.035, 0.14), (-0.551, 0.123, 0.098), (-0.522, 0.17, 0.208), (-0.502, 0.056, 0.146),
         (-0.349, 0.223, 0.192), (-0.245, 0.043, 0.134), (-0.136, 0.147, 0.094), (0.008, 0.578, 0.066)]
LOST = None


def _pid(**overrides):
    return PIDController(dataclasses.replace(main.live_pid_base("pink"), **HOLD, **overrides))


def _locks(rows, flip=1, pid=None, **overrides):
    pid = pid or _pid(**overrides)
    out = []
    for row in rows:
        o, a, c = row or (0.0, 0.0, 0.0)
        pid.compute_controls(DetectionResult(found=row is not LOST, offset=o * flip, lookahead_offset=a * flip,
                                             confidence=1.0 if row else 0.0, curvature=c * flip), DT)
        out.append(pid._lock_dir)
    return out


def _leg(seconds):
    """Centered on the leg after a left, for this long."""
    return [(0.0, 0.0, 0.0)] * round(seconds / DT)


REAL_LEFT = [(0.0, -0.8, -0.3)] * 20              # 0.8 s: a real turn
INSIDE = [(0.6, -0.3, 0.0)] * 4                   # inside of the next left: 0.3 + 0.33 * 0.6 >= 0.45


def test_second_turn_arming_is_on_in_the_pink_preset_only():
    assert PIDConfig().corner_lock_arm_inside == live_pid_config().corner_lock_arm_inside == 0.0
    for theme in ("light", "dark", "auto"):
        assert main.live_pid_base(theme).corner_lock_arm_inside == 0.0
    pink = main.live_pid_base("pink")
    assert (pink.corner_lock_arm_inside, pink.corner_lock_arm_from_s,
            pink.corner_lock_arm_to_s) == pytest.approx((0.33, 0.12, 1.2))
    assert pink.setup_bias == 0.0


def test_the_second_left_locks_earlier_and_the_first_is_unchanged():
    old, new = _locks(LEFTS, **OFF), _locks(LEFTS, **ALONE)
    armed = 844 - FIRST
    assert old[armed - 1] == 0 and old[armed] == -1            # as driven
    first = next(i for i in range(len(old)) if old[i] != new[i])
    assert 840 - FIRST <= first <= armed - 2                   # at least two frames sooner
    assert new[first:armed + 1] == [-1] * (armed + 1 - first)  # and it stays locked


def _as_driven():
    """The controller of that run: no lock within 0.5 s of the last release was a new turn."""
    pid = _pid(**ALONE)
    arming = pid._arming_lean
    second = pid._second_turn

    def lean(lookahead, offset):
        pid._second_turn = second
        out = arming(lookahead, offset)
        pid._second_turn = lambda d, offset: False
        return out
    pid._arming_lean = lean
    return pid


def test_the_second_left_holds_until_the_lane_ahead_crosses_over():
    old, new = _locks(SHORT, pid=_as_driven()), _locks(SHORT, **ALONE)
    # at the fixed DT it arms one frame before the car did (955), as the window opens a frame earlier
    armed, let_go, crossed = (f - SHORT_FIRST for f in (954, 959, 967))
    assert old[armed - 1] == 0 and old[armed:let_go] == [-1] * 5 and old[let_go] == 0  # as driven
    assert new[:let_go] == old[:let_go]
    assert new[let_go:crossed] == [-1] * (crossed - let_go)
    assert new[crossed] == 0


def _hold(tail, pid=None, frames=30):
    """How long (s) a second left that arms 0.4 s after a real one lasts when ``tail`` is all it sees next."""
    rows = REAL_LEFT + _leg(0.36) + INSIDE
    locks = _locks(rows + [tail] * frames, pid=pid or _pid(**ALONE))
    start = next(i for i in range(len(REAL_LEFT) + 5, len(locks)) if locks[i] == -1)
    assert start <= len(rows)
    return next((i for i in range(start, len(locks)) if locks[i] == 0), len(locks)) - start


def test_the_second_left_gets_the_minimum_lock_and_the_outside_hold():
    dip = (-0.2, -0.2, 0.0)                                    # the far point dips: nearly straight
    assert _hold(dip, _as_driven()) * DT < 0.25
    assert 0.48 <= _hold(dip) * DT <= 0.48 + 3 * DT            # minimum lock, and no longer
    wide = (-0.7, -0.2, 0.0)                                   # ... with the lane still far to the left
    assert 0.75 <= _hold(wide) * DT <= 0.75 + 3 * DT           # outside hold, up to its cap
    assert _hold((-0.7, 0.15, 0.0)) * DT < 0.25                # the lane ahead points right: ends at once


def test_a_re_arm_off_the_inside_is_not_a_new_turn():
    pid = _pid()
    _locks(REAL_LEFT + _leg(0.4) + [(-0.2, -0.6, -0.3)] * 2, pid=pid)
    assert pid._lock_dir == -1 and not pid._lock_fresh


def test_it_needs_the_window_after_a_real_left():
    def arms(rows):
        return -1 in _locks(rows + INSIDE)[len(rows):]
    settled = REAL_LEFT + _leg(0.6)
    assert arms(settled) and -1 not in _locks(settled + INSIDE, **OFF)[len(settled):]
    assert not arms(_leg(1.0))                                 # no left before: a straight
    assert not arms(REAL_LEFT + _leg(1.6))                     # too long ago
    assert not arms([(0.0, -0.5, -0.3)] * 2 + _leg(0.6))       # a two-frame lock was no turn


def test_the_far_point_itself_must_lean_left():
    rows = REAL_LEFT + _leg(0.6) + [(1.0, -0.12, 0.0)] * 6     # near the left border of a straight
    assert -1 not in _locks(rows)[-6:]


def test_a_lane_loss_stop_closes_the_window():
    pid = _pid()
    _locks(REAL_LEFT + _leg(0.4) + [LOST] * 15, pid=pid)       # stopped, picked up and put back
    assert -1 not in _locks(INSIDE, pid=pid)


def test_right_turns_and_tracks_without_a_hairpin_side_are_unchanged():
    for rows in (LEFTS, SHORT):
        assert _locks(rows, flip=-1) == _locks(rows, flip=-1, **OFF)
        assert _locks(rows, setup_dir=0) == _locks(rows, setup_dir=0, **OFF)


@pytest.mark.parametrize("theme", ["light", "dark", "auto"])
def test_other_themes_never_see_a_second_turn(theme):
    pid = PIDController(dataclasses.replace(main.live_pid_base(theme), **HOLD))
    pid._release_age[-1] = pid._turn_age[-1] = 0.4
    assert not pid._second_turn(-1, 0.6) and pid._arming_lean(-0.3, 0.6) == -0.3
