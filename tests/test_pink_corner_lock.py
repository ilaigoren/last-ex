"""Pink live controller (tenth run, outputs/live): every corner of the pink sheet is tighter than
the car's tightest turn, so a corner must be driven at FULL lock from turn-in to exit. The car ran
wide off both hairpins because the wheel sat at full lock on only about half of the corner frames
(D-term kicks and the near offset pulled it back), and the integral, wound up in every corner,
steered the following straight. Slowing down does not help: the turning circle is set by the
steering stops. These extras are opt-in PIDConfig fields, switched on for --track-theme pink only.
"""

import dataclasses

import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.models.data_models import DetectionResult

DT = 0.04  # 25 fps


def _seen(offset, lookahead, curvature=0.0):
    return DetectionResult(found=True, offset=offset, lookahead_offset=lookahead, confidence=1.0,
                           curvature=curvature)


LOST = DetectionResult(found=False)


def _pink():
    return main.live_pid_base("pink")


def _wheels(cfg, detections):
    pid = PIDController(cfg)
    return [pid.compute_controls(d, DT).wheel for d in detections]


def test_extras_are_off_for_the_simulator_and_for_light_dark_and_auto():
    for cfg in (PIDConfig(), live_pid_config()):
        assert (cfg.corner_lock_on, cfg.integral_zone, cfg.derivative_limit) == (0.0, 0.0, 0.0)
    for theme in ("light", "dark", "auto", None):
        assert main.live_pid_base(theme) == live_pid_config()
    pink = _pink()
    assert pink == dataclasses.replace(live_pid_config(), **main.PINK_LIVE_PID)
    assert pink.corner_lock_on > 0.0 and pink.corner_lock_cue > 0.0


def test_pid_json_still_applies_on_top_of_the_pink_preset(tmp_path):
    path = tmp_path / "hold.json"
    path.write_text('{"turn_hold_s": 0.2, "corner_lock_off": 0.3}', encoding="utf-8")
    cfg = main.load_pid(str(path), main.live_pid_base("pink"))
    assert cfg.turn_hold_s == 0.2 and cfg.corner_lock_off == 0.3
    assert cfg.corner_lock_on == main.PINK_LIVE_PID["corner_lock_on"]


@pytest.mark.parametrize("direction", [1, -1])
def test_seen_corner_locks_full_and_holds_through_offset_noise(direction):
    d = direction
    approach = [_seen(0.0, 0.0)] * 5 + [_seen(0.0, 0.2 * d, 0.3 * d)]
    # In the corner: the turn signal flickers out, the near offset jumps around (the trace hops
    # between lines) - before the fix this pulled the wheel to 14-60 % mid-corner.
    corner = [_seen(0.0, 0.55 * d, 0.3 * d), _seen(0.1 * d, 0.6 * d, 0.0)]
    corner += [_seen(o * d, 0.6 * d, 0.0) for o in (-0.5, 0.3, -0.7, 0.4, -0.6, 0.0, -0.4, 0.5)]
    wheels = _wheels(_pink(), approach + corner)
    assert all(w * d == 100.0 for w in wheels[len(approach) + 1:])
    before = _wheels(live_pid_config(), approach + corner)
    assert min(w * d for w in before[len(approach) + 1:]) < 60.0  # the old controller dipped


@pytest.mark.parametrize("direction", [1, -1])
def test_lock_ends_when_the_lane_ahead_straightens(direction):
    d = direction
    seq = [_seen(0.0, 0.6 * d, 0.3 * d)] * 4 + [_seen(0.0, 0.1 * d)] * 6
    pid = PIDController(_pink())
    wheels = [pid.compute_controls(x, DT).wheel for x in seq]
    assert wheels[3] * d == 100.0
    assert pid._lock_dir == 0 and abs(wheels[-1]) < 60.0


def test_no_lock_without_a_corner_cue():
    """A car recovering at an angle on a straight leans the lookahead just as far, but the detector
    shows no corner: no full lock."""
    wheels = _wheels(_pink(), [_seen(0.0, 0.6, 0.0)] * 15)
    assert max(wheels) < 60.0


def test_a_stale_cue_does_not_arm_the_lock():
    cfg = _pink()
    stale = int(cfg.corner_lock_memory_s / DT) + 3
    seq = [_seen(0.0, 0.0, 0.3)] + [_seen(0.0, 0.0)] * stale + [_seen(0.0, 0.6)] * 5
    assert max(_wheels(cfg, seq)) < 60.0


def test_a_single_frame_lead_does_not_lock():
    seq = [_seen(0.0, 0.0, 0.3), _seen(0.0, 0.6, 0.3), _seen(0.0, 0.0)] * 4
    assert max(_wheels(_pink(), seq)) < 100.0


def test_s_bend_switches_the_lock_to_the_other_side():
    seq = [_seen(0.0, 0.6, 0.3)] * 4 + [_seen(0.0, -0.6, -0.3)] * 4
    wheels = _wheels(_pink(), seq)
    assert wheels[3] == 100.0 and wheels[-1] == -100.0


def test_lock_is_kept_while_the_lane_is_lost():
    pid = PIDController(_pink())
    for x in [_seen(0.0, 0.6, 0.3)] * 3:
        pid.compute_controls(x, DT)
    assert all(pid.compute_controls(LOST, DT).wheel == 100.0 for _ in range(8))


def test_integral_does_not_wind_up_in_a_corner_and_steer_the_next_straight():
    corner = [_seen(0.6, 0.6, 0.3)] * 50  # 2 s in a right-hand corner, well off the line
    straight = [_seen(0.0, 0.0)] * 12  # car on the line: the wheel should settle at straight
    old = _wheels(live_pid_config(), corner + straight)[-1]
    new = _wheels(_pink(), corner + straight)[-1]
    assert old > 12.0       # the old integral (14.5 % of lock) still pulls right on the straight
    assert abs(new) < 1.0


def test_integral_still_trims_a_steady_pull_near_the_line():
    pid = PIDController(_pink())
    for _ in range(50):
        pid.compute_controls(_seen(0.1, 0.1), DT)
    assert pid._integral > 0.15


def test_derivative_term_is_capped():
    cfg = PIDConfig(kp=0.0, ki=0.0, kd=25.0, derivative_alpha=1.0, max_wheel_rate=1e6, derivative_limit=30.0)
    jump = [_seen(0.0, 0.0), _seen(0.8, 0.8)]
    assert _wheels(cfg, jump)[-1] == pytest.approx(30.0)
    assert _wheels(dataclasses.replace(cfg, derivative_limit=0.0), jump)[-1] == 100.0


def test_simulator_controller_is_unchanged_by_the_new_fields():
    """All extras off (the defaults): the same wheel and speed as a config without them."""
    seq = [_seen(0.0, 0.6, 0.3)] * 5 + [LOST] * 3 + [_seen(0.4, -0.2)] * 5
    a = PIDController(PIDConfig())
    b = PIDController(dataclasses.replace(PIDConfig(), corner_lock_off=0.4, corner_lock_cue=0.15,
                                          integral_bleed_s=0.5))  # inert while on / zone are 0
    for x in seq:
        ca, cb = a.compute_controls(x, DT), b.compute_controls(x, DT)
        assert (ca.wheel, ca.speed) == (cb.wheel, cb.speed)
