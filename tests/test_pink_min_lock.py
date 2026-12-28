"""Pink live controller, fourteenth run (two more archived pink runs with --pid hold.json + top-down
clips): at the finger hairpin the corner lock let go 3-11 frames in on every lap - the far point dips
while the hairpin's outer border runs across the view - and the wheel went back toward center until
the lock re-armed, or (lap 3) never did. ``corner_lock_min_s`` keeps a fresh lock until the wheel has
been at full lock that way for that long; a re-arm at a corner's end and a 90-degree exit are not held.

The sequences are the logged detections (offset, lookahead, curvature) of those runs.
"""

import dataclasses

import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import DetectionResult

DT = 0.04  # 25 fps live stream
HOLD = {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}  # the runs' --pid hold.json

# Run 4 (15-09-11) frames 366-395: lap 1 into the finger hairpin. Lock at 373; the lookahead dips to
# 0.10-0.24 at 386-388 (index 20-22) and leans in again from 389.
FINGER_L1 = [(0.04, 0.21, 0.0), (0.06, 0.19, 0.0), (0.08, 0.26, 0.13), (0.11, 0.25, 0.16), (0.12, 0.25, 0.11),
             (0.12, 0.19, 0.08), (0.11, 0.25, 0.06), (0.12, 0.6, 0.16), (0.12, 0.75, 0.23), (0.13, 0.83, 0.25),
             (0.13, 0.77, 0.17), (0.13, 0.73, 0.31), (0.15, 0.73, 0.34), (0.17, 0.82, 0.32), (0.18, 0.81, 0.22),
             (0.16, 0.81, 0.32), (0.11, 0.74, 0.34), (0.01, 0.69, 0.43), (-0.05, 0.57, 0.4), (-0.1, 0.42, 0.28),
             (-0.14, 0.1, 0.2), (-0.15, 0.16, 0.14), (-0.16, 0.24, 0.1), (-0.15, 0.45, 0.07), (-0.14, 0.35, 0.05),
             (-0.15, 0.42, 0.03), (-0.15, 0.38, 0.02), (-0.12, 0.64, 0.02), (-0.06, 0.77, 0.01), (0.02, 0.84, 0.01)]
# Run 4 frames 1040-1066: lap 3, the same hairpin. Lock at 1048; at 1059 (index 19) the trace jumps
# to the line at the sheet's edge and the old controller counter-steered to 9 % - off the sheet.
FINGER_L3 = [(0.14, 0.25, 0.25), (0.13, 0.3, 0.17), (0.12, 0.14, 0.12), (0.12, 0.1, 0.08), (0.14, 0.04, 0.06),
             (0.16, 0.12, -0.0), (0.17, 0.1, 0.21), (0.19, 0.53, 0.33), (0.26, 0.7, 0.31), (0.33, 0.82, 0.39),
             (0.39, 0.89, 0.37), (0.47, 0.94, 0.26), (0.57, 0.88, 0.18), (0.54, 0.94, 0.13), (0.55, 0.97, 0.09),
             (0.45, 0.84, 0.06), (0.52, 0.93, 0.04), (0.83, 0.97, 0.03), (0.59, 0.75, 0.02), (-0.3, -0.08, 0.01),
             (-0.73, -0.53, 0.01), (-0.84, -0.48, 0.01), (-0.91, -0.14, 0.01), (-0.87, 0.06, 0.0)]
# Run 2 (14-14-27) frames 1128-1156: a 90-degree LEFT. The commit has the wheel at full left from 1135,
# the lock arms at 1140 and lets go at 1150 (index 22) as the lane straightens.
LEFT_90 = [(0.1, -0.15, -0.06), (0.17, -0.1, -0.04), (0.2, -0.01, -0.03), (0.21, 0.0, -0.08), (0.22, -0.04, -0.28),
           (0.22, -0.08, -0.53), (0.22, -0.17, -0.57), (0.21, -0.13, -0.71), (0.19, -0.21, -0.67),
           (0.17, -0.25, -0.47), (0.11, -0.41, -0.33), (0.08, -0.47, -0.23), (0.07, -0.55, -0.16),
           (0.05, -0.6, -0.11), (0.02, -0.5, -0.08), (0.02, -0.53, -0.06), (0.0, -0.56, -0.04),
           (-0.05, -0.57, -0.03), (-0.05, -0.58, -0.02), (-0.05, -0.6, -0.01), (-0.01, -0.55, -0.01),
           (0.01, -0.44, -0.01), (0.05, -0.36, -0.01), (0.05, -0.29, -0.0), (0.09, -0.22, -0.0),
           (0.16, -0.13, -0.0), (0.22, -0.04, -0.0), (0.29, 0.04, -0.0), (0.36, 0.12, -0.0)]


def _seen(offset, lookahead, curvature=0.0):
    return DetectionResult(found=True, offset=offset, lookahead_offset=lookahead, confidence=1.0,
                           curvature=curvature)


def _wheels(min_s, rows, flip=1):
    # The minimum lock alone: the seventeenth run's hairpin hold (which also holds an inside lock) is off.
    pid = PIDController(dataclasses.replace(main.live_pid_base("pink"), **HOLD, corner_lock_min_s=min_s,
                                            corner_lock_hairpin_s=0.0))
    return [pid.compute_controls(_seen(o * flip, a * flip, c * flip), DT).wheel for o, a, c in rows]


def test_min_lock_is_off_outside_the_pink_preset():
    assert PIDConfig().corner_lock_min_s == live_pid_config().corner_lock_min_s == 0.0
    assert main.live_pid_base("pink").corner_lock_min_s == pytest.approx(0.48)


@pytest.mark.parametrize("flip", [1, -1])
def test_a_mid_hairpin_dip_keeps_the_lock(flip):
    old, new = _wheels(0.0, FINGER_L1, flip), _wheels(0.48, FINGER_L1, flip)
    assert min(w * flip for w in old[20:23]) < 0.0  # the old wheel went back past center
    assert all(w * flip == 100.0 for w in new[9:24])  # full lock through the dip (386-389)


def test_a_jump_to_the_sheet_edge_does_not_counter_steer():
    old, new = _wheels(0.0, FINGER_L3), _wheels(0.48, FINGER_L3)
    assert min(old[19:]) < -80.0  # 9 %: hard left in a right hairpin
    assert all(w == 100.0 for w in new[19:22])
    assert min(new[19:]) > -10.0


def test_a_90_degree_exit_is_held_two_frames_at_most():
    # The wheel left full lock for a frame mid-corner (-75 %), which restarts the full-lock clock.
    old, new = _wheels(0.0, LEFT_90), _wheels(0.48, LEFT_90)
    held = sum(1 for o, n in zip(old, new) if n == -100.0 and o > -100.0)
    assert held <= 2
    assert new[-1] == pytest.approx(old[-1], abs=1.0)


def test_a_re_arm_at_a_corner_end_is_not_held():
    # A lock that let go and re-arms the same way within 0.5 s (a corner's tail) may let go again at once.
    rows = [(0.0, 0.6, 0.3)] * 20 + [(0.0, 0.2, 0.0)] * 2 + [(0.0, 0.6, 0.0)] * 3 + [(0.0, 0.1, 0.0)] * 2
    new = _wheels(0.48, rows)
    assert new[24] == 100.0 and new[25] < 100.0


def test_a_false_short_lock_is_not_held():
    # Armed for two frames only (not yet confirmed), then the lane is straight: released as before.
    rows = [(0.0, 0.0, 0.0)] * 3 + [(0.0, 0.6, 0.3)] * 2 + [(0.0, 0.0, 0.0)] * 3
    assert _wheels(0.48, rows) == _wheels(0.0, rows)


def _lost():
    return DetectionResult(found=False)


def test_a_stop_after_a_lost_lane_ends_the_corner_lock():
    # Run 21-04-32 frames 1089-1161: locked right, then off the sheet (lane lost 2.4 s, the car stopped)
    # and put back by hand on a straight. The kept lock (guarded as fresh) held full right for 12 more
    # frames on a lane that lay straight ahead. A short loss (< lost_timeout_s) still keeps the lock.
    cfg = dataclasses.replace(main.live_pid_base("pink"), **HOLD)
    lock = [(0.3, 0.7, 0.3)] * 6
    back = [(0.76, 0.37, 0.0), (0.71, 0.42, 0.0), (0.45, 0.36, 0.0), (0.04, 0.37, 0.0), (-0.14, 0.10, 0.0),
            (-0.22, -0.04, 0.0), (-0.23, -0.11, 0.0), (-0.20, -0.12, 0.0)]

    def drive(n_lost):
        pid = PIDController(cfg)
        for row in lock:
            pid.compute_controls(_seen(*row), DT)
        assert pid.compute_controls(_seen(*lock[-1]), DT).wheel == 100.0
        for _ in range(n_lost):
            pid.compute_controls(_lost(), DT)
        return [pid.compute_controls(_seen(*row), DT).wheel for row in back]

    assert drive(3)[0] == 100.0                    # 0.12 s gap: the lane left the view, keep turning
    after_stop = drive(int(cfg.lost_timeout_s / DT) + 5)
    assert after_stop[0] < 100.0 and min(after_stop[-4:]) < 0.0  # steers by the lane it sees
