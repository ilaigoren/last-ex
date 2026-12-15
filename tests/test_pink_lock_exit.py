"""Pink live controller, thirteenth run (two archived pink runs with --pid hold.json + top-down clips):
every exit happened at a 180-degree right hairpin entered on the INSIDE of the lane, put there by

* over-rotation out of the corner before it: when the corner lock let go, the turn hold re-armed from
  the detector's lingering turn signal and kept full lock, and the wheel unwound at only 600 %/s
  (``corner_lock_clean_exit``);
* turn signals that steered against the lane itself, e.g. a false hard LEFT with the lane ahead to the
  right (``turn_veto_side`` / ``turn_veto_bend``).

The sequences below are the logged detections (offset, lookahead, curvature) of those runs.
"""

import dataclasses

import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import DetectionResult

DT = 0.035  # the live stream's frame interval in these runs
HOLD = {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}  # the runs' --pid hold.json
NEW = {"corner_lock_clean_exit": True, "turn_veto_side": 0.35, "turn_veto_bend": 0.3}
OLD = {"corner_lock_clean_exit": False, "turn_veto_side": 0.0, "turn_veto_bend": 0.0}


def _seen(offset, lookahead, curvature=0.0):
    return DetectionResult(found=True, offset=offset, lookahead_offset=lookahead, confidence=1.0,
                           curvature=curvature)


def _cfg(**kw):
    return dataclasses.replace(main.live_pid_base("pink"), **{**HOLD, **kw})


def _wheels(cfg, rows, flip=1):
    pid = PIDController(cfg)
    return [pid.compute_controls(_seen(o * flip, a * flip, c * flip), DT).wheel for o, a, c in rows]


# Run 2, frames 1606-1637: the 90-degree right corner before the hairpin the car later ran wide in.
# Lock from 1610; the lane ahead is straight again at 1629 (lookahead 0.36 < 0.4) while the detector's
# own hairpin hold still reports 0.411; from 1630 the signal is gone and the car is on the inside.
CORNER = [(0.07, 0.11, 0.16), (0.07, 0.15, 0.11), (0.08, 0.36, 0.04), (0.08, 0.46, 0.09),
          (0.09, 0.54, 0.28), (0.10, 0.47, 0.33), (0.11, 0.55, 0.41), (0.13, 0.50, 0.41),
          (0.15, 0.55, 0.74), (0.17, 0.60, 0.69), (0.17, 0.53, 0.49), (0.15, 0.36, 0.56),
          (0.11, 0.41, 0.53), (0.10, 0.65, 0.60), (0.11, 0.73, 0.56), (0.14, 0.75, 0.411),
          (0.15, 0.75, 0.411), (0.17, 0.71, 0.411), (0.19, 0.68, 0.411), (0.20, 0.62, 0.411),
          (0.20, 0.56, 0.411), (0.18, 0.54, 0.411), (0.13, 0.44, 0.411), (0.08, 0.36, 0.411),
          (0.02, 0.29, 0.07), (-0.02, 0.22, 0.05), (-0.08, 0.15, 0.04), (-0.18, 0.05, 0.03),
          (-0.26, -0.03, 0.02), (-0.33, -0.09, 0.01), (-0.40, -0.15, 0.01), (-0.49, -0.19, 0.01)]
RELEASE = 23  # index of frame 1629


def test_new_fields_are_off_outside_the_pink_preset():
    for cfg in (PIDConfig(), live_pid_config()):
        assert (cfg.corner_lock_clean_exit, cfg.turn_veto_side, cfg.turn_veto_bend) == (False, 0.0, 0.0)
    pink = main.live_pid_base("pink")
    assert pink.corner_lock_clean_exit and pink.turn_veto_side > 0.0 and pink.turn_veto_bend > 0.0


@pytest.mark.parametrize("flip", [1, -1])
def test_a_released_lock_no_longer_holds_full_lock(flip):
    old = _wheels(_cfg(**OLD), CORNER, flip)
    new = _wheels(_cfg(**NEW), CORNER, flip)
    assert all(w * flip == 100.0 for w in old[RELEASE + 1:RELEASE + 4])  # the hold kept full lock
    assert new[:RELEASE + 1] == old[:RELEASE + 1]                         # the corner itself is unchanged
    assert all(w * flip == 100.0 for w in new[RELEASE - 8:RELEASE])
    assert all(w * flip < 0.0 for w in new[RELEASE + 1:RELEASE + 4])     # back toward the lane at once
    assert sum(w * flip >= 60.0 for w in new[RELEASE:]) == 1              # only the release frame commits


@pytest.mark.parametrize("flip", [1, -1])
def test_the_wheel_unwinds_from_lock_at_the_commit_rate(flip):
    rows = [(0.0, 0.6, 0.0)] * 4 + [(0.0, 0.0, 0.0)] * 3  # lock, then the lane is straight ahead
    cfg = _cfg(**NEW, turn_hold_s=0.0, corner_lock_min_s=0.0)  # a 3-frame lock: no minimum here
    new = _wheels(cfg, rows, flip)
    old = _wheels(dataclasses.replace(cfg, corner_lock_clean_exit=False), rows, flip)
    assert new[3] * flip == old[3] * flip == 100.0
    assert old[4] * flip == pytest.approx(100.0 - 600.0 * DT)  # the normal 600 %/s
    assert new[4] * flip == pytest.approx(100.0 - 2000.0 * DT)   # 2000 %/s, as fast as it went in


def test_a_lock_that_lets_go_mid_corner_still_commits():
    # Run 1 frames 450-453: a one-frame lock, then the turn signal still rises (0.82): the corner goes on.
    rows = [(0.45, 0.60, 0.77), (0.47, 0.58, 0.72), (0.41, 0.39, 0.82), (0.14, 0.34, 0.57)]
    new = _wheels(_cfg(**NEW), [(0.0, 0.0, 0.0)] * 3 + [(0.46, 0.60, 0.77)] + rows)
    assert all(w >= 90.0 for w in new[-3:])


@pytest.mark.parametrize("flip", [1, -1])
def test_a_turn_signal_against_the_lane_does_not_commit(flip):
    # Run 2 frames 700-709: out of a left corner, the right hairpin ahead (lookahead to the right) -
    # the detector reported a hard LEFT turn and the old controller went to full left.
    rows = [(-0.30, -0.58, 0.05), (-0.32, -0.29, 0.04), (-0.39, -0.37, 0.03), (-0.62, -0.26, -0.11),
            (-0.67, -0.19, -0.07), (-0.61, 0.43, -0.66), (-0.52, 0.39, -0.62), (-0.41, 0.22, -0.43),
            (-0.35, 0.28, -0.30), (-0.04, 0.20, -0.21)]
    old = _wheels(_cfg(**OLD), rows, flip)
    new = _wheels(_cfg(**NEW), rows, flip)
    assert min(w * flip for w in old[5:8]) <= -99.0
    assert min(w * flip for w in new[5:]) > -50.0


def test_a_turn_signal_with_the_lane_far_the_other_way_does_not_commit():
    # Run 1 frames 1078-1081: past a left corner, lane 0.74-0.99 to the RIGHT, turn signal still left.
    rows = [(0.47, -0.26, -0.35), (0.56, -0.18, -0.33), (0.65, -0.13, -0.39), (0.74, -0.04, -0.73),
            (0.90, 0.12, -0.50), (0.96, 0.14, -0.47), (0.99, 0.29, -0.33)]
    old = _wheels(_cfg(**OLD), rows)
    new = _wheels(_cfg(**NEW), rows)
    assert min(old[3:]) < -70.0
    assert min(new[4:]) > 0.0


@pytest.mark.parametrize("flip", [1, -1])
def test_a_genuine_corner_still_commits(flip):
    # Lane centred or leaning into the turn, car on its outside: the veto must not touch it.
    for off in (0.0, 0.2, -0.3):
        rows = [(0.0, 0.0, 0.0)] * 3 + [(off, 0.3, 0.7)] * 3
        assert _wheels(_cfg(**NEW), rows, flip)[-1] * flip == 100.0


def test_a_vetoed_turn_ends_its_hold():
    # A real right commit arms the hold; then the near lane lies well to the LEFT while the far point
    # still leans right (the old hold's own exit test passes): the veto ends the hold.
    rows = [(0.0, 0.0, 0.0)] * 3 + [(0.0, 0.3, 0.7), (-0.6, 0.2, 0.0), (-0.6, 0.2, 0.0)]
    cfg = _cfg(**NEW, corner_lock_on=0.0)  # the hold alone
    pid = PIDController(cfg)
    wheels = [pid.compute_controls(_seen(*r), DT).wheel for r in rows]
    old = _wheels(dataclasses.replace(cfg, **OLD), rows)
    assert wheels[3] == old[3] >= 60.0
    assert pid._hold_left == 0.0 and old[-1] >= 90.0 and wheels[-1] < 30.0
