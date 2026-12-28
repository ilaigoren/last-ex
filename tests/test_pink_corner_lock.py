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


def test_extras_are_off_for_the_simulator_and_for_dark_and_auto():
    for cfg in (PIDConfig(), live_pid_config()):
        assert (cfg.corner_lock_on, cfg.integral_zone, cfg.derivative_limit, cfg.corner_lock_bend,
                cfg.corner_lock_inside) == (0.0,) * 5
    for theme in ("dark", "auto", None):
        assert main.live_pid_base(theme) == live_pid_config()
    # the white sheet shares the corner-lock family (see test_light_live.py)
    assert main.live_pid_base("light") == dataclasses.replace(live_pid_config(), **main.LIGHT_LIVE_PID)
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
    seq = [_seen(0.0, 0.6 * d, 0.3 * d)] * 4 + [_seen(0.0, 0.1 * d)] * 16  # past corner_lock_min_s
    pid = PIDController(_pink())
    wheels = [pid.compute_controls(x, DT).wheel for x in seq]
    assert wheels[3] * d == 100.0
    assert pid._lock_dir == 0 and abs(wheels[-1]) < 60.0


def test_no_lock_without_a_corner_cue():
    """A car recovering at an angle on a straight leans the lookahead just as far, but the detector
    shows no corner - and a yaw shifts the near and far points alike (no bend): no full lock."""
    wheels = _wheels(_pink(), [_seen(0.5, 0.6, 0.0)] * 15)
    assert max(wheels) < 100.0 and not any(w == 100.0 for w in wheels)
    pid = PIDController(_pink())
    for x in [_seen(0.5, 0.6, 0.0)] * 15:
        pid.compute_controls(x, DT)
    assert pid._lock_dir == 0
    # Without the bend cue only the turn signal arms the lock, whatever the lane looks like.
    no_bend = dataclasses.replace(_pink(), corner_lock_bend=0.0)
    assert max(_wheels(no_bend, [_seen(0.0, 0.6, 0.0)] * 15)) < 60.0


# Eleventh run (outputs/live, f697-f709): the final 180-degree right hairpin, seen from the inside of
# the lane. The island's tip passes at the bottom right and the outer border runs ACROSS the view, so
# the turn signal stays at 0 (slightly negative); only the lookahead, bent far past the near offset,
# shows the U-turn. Live: the wheel peaked at 69 % of right lock and the car drove off the sheet.
HAIRPIN = [(-0.418, 0.433, -0.034), (-0.463, 0.726, -0.024), (-0.366, 0.779, -0.016), (-0.273, 0.721, -0.012),
           (-0.168, 0.740, -0.008), (-0.082, 0.861, -0.006), (0.495, 0.931, -0.004)]


@pytest.mark.parametrize("direction", [1, -1])
def test_a_bent_lane_arms_the_lock_without_a_turn_signal(direction):
    d = direction
    seq = [_seen(-0.15 * d, -0.1 * d)] * 5 + [_seen(o * d, la * d, c * d) for o, la, c in HAIRPIN]
    wheels = _wheels(_pink(), seq)
    assert all(w * d == 100.0 for w in wheels[5 + 3:])      # full lock from the 2nd lead frame on
    old = _wheels(dataclasses.replace(_pink(), corner_lock_bend=0.0), seq)
    assert max(w * d for w in old[5:]) < 80.0                # the old cue never came: partial lock


def test_a_bend_the_other_way_does_not_arm_the_lock():
    """The far point leans right, but LESS than the near one (the car is left of a lane that comes
    back straight): no bend toward the lean, no lock."""
    pid = PIDController(_pink())
    for x in [_seen(0.9, 0.6, 0.0)] * 10:
        pid.compute_controls(x, DT)
    assert pid._lock_dir == 0


def test_a_small_bend_does_not_arm_the_lock():
    cfg = _pink()
    pid = PIDController(cfg)
    for x in [_seen(0.6 - cfg.corner_lock_bend + 0.05, 0.6, 0.0)] * 10:
        pid.compute_controls(x, DT)
    assert pid._lock_dir == 0


def test_a_stale_cue_does_not_arm_the_lock():
    cfg = _pink()
    stale = int(cfg.corner_lock_memory_s / DT) + 3
    # The lead: the car yawed (near and far alike, no bend), so only the stale turn signal could arm it.
    seq = [_seen(0.0, 0.0, 0.3)] + [_seen(0.0, 0.0)] * stale + [_seen(0.5, 0.6)] * 5
    pid = PIDController(cfg)
    for x in seq:
        pid.compute_controls(x, DT)
    assert pid._lock_dir == 0


def test_a_single_frame_lead_does_not_lock():
    seq = [_seen(0.0, 0.0, 0.3), _seen(0.0, 0.6, 0.3), _seen(0.0, 0.0)] * 4
    assert max(_wheels(_pink(), seq)) < 100.0


def test_s_bend_switches_the_lock_to_the_other_side():
    seq = [_seen(0.0, 0.6, 0.3)] * 4 + [_seen(0.0, -0.6, -0.3)] * 4
    wheels = _wheels(_pink(), seq)
    assert wheels[3] == 100.0 and wheels[-1] == -100.0


# Twelfth run (outputs/live, f1278-f1299, lap 3): the 90-degree left before the bottom-left hairpin. The
# car cuts to the inside (near offset rising to +0.73) while the lookahead falls back toward straight:
# live, the lock let go at f1289 (lookahead -0.31) with the car 35 degrees short of the next leg (top-down
# video); it crossed that leg diagonally and left the sheet at the hairpin after it. Lap 2 (f855): same.
LEFT_CUT_INSIDE = [(-0.51, -0.5, 0.0), (-0.46, -0.56, -0.05), (-0.35, -0.64, -0.03), (-0.26, -0.72, -0.24),
                   (-0.17, -0.73, -0.29), (-0.09, -0.72, -0.34), (0.0, -0.62, -0.32), (0.12, -0.62, -0.22),
                   (0.21, -0.58, -0.15), (0.28, -0.47, -0.11), (0.37, -0.41, -0.22), (0.45, -0.31, -0.15),
                   (0.56, -0.34, -0.11), (0.65, -0.32, -0.07), (0.69, -0.33, -0.05), (0.67, -0.31, -0.04),
                   (0.68, -0.27, -0.03), (0.73, -0.22, -0.02), (0.72, -0.11, 0.14), (0.69, -0.09, 0.1),
                   (0.67, -0.07, 0.07), (0.64, -0.01, 0.17)]
OLD_RELEASE, NEW_RELEASE = 11, 18  # f1289 (live), f1296


def _locks(cfg, detections):
    pid = PIDController(cfg)
    out = []
    for x in detections:
        pid.compute_controls(x, DT)
        out.append(pid._lock_dir)
    return out


@pytest.mark.parametrize("direction", [-1, 1])
def test_lock_holds_while_the_car_has_cut_inside_the_turn(direction):
    s = -direction  # the fixture is a LEFT turn; mirrored for a right one
    seq = [_seen(o * s, la * s, c * s) for o, la, c in LEFT_CUT_INSIDE]
    pink = dataclasses.replace(_pink(), corner_lock_min_s=0.0, corner_lock_hairpin_s=0.0)  # the inside share alone
    new = _locks(pink, seq)
    old = _locks(dataclasses.replace(pink, corner_lock_inside=0.0), seq)
    lock = direction
    assert old.index(lock) == new.index(lock)          # arming is unchanged
    assert old[OLD_RELEASE - 1] == lock and old[OLD_RELEASE] == 0
    assert all(x == lock for x in new[new.index(lock):NEW_RELEASE]) and new[NEW_RELEASE] == 0
    wheels = _wheels(pink, seq)
    assert all(w == 100.0 * lock for w in wheels[OLD_RELEASE:NEW_RELEASE])


@pytest.mark.parametrize("direction", [-1, 1])
def test_an_outside_offset_releases_the_lock_as_before(direction):
    """The same lane ahead with the car on the OUTSIDE of the turn: the far point is not hiding any
    turn still to make, so nothing changes (the lock is never released later - or sooner)."""
    s = -direction
    seq = [_seen(abs(o) * direction, la * s, c * s) for o, la, c in LEFT_CUT_INSIDE]
    assert _wheels(_pink(), seq) == _wheels(dataclasses.replace(_pink(), corner_lock_inside=0.0), seq)


@pytest.mark.parametrize("direction", [-1, 1])
def test_an_inside_offset_never_arms_a_lock(direction):
    """Only the release counts the inside offset: a car deep on the inside of a lane that leans less
    than corner_lock_on (lap 1's first left, f484-f491: offset +1.0 at the inner border) gets no
    earlier full lock - turning in there would cut across the inner border."""
    d = direction
    seq = [_seen(-1.0 * d, 0.3 * d, 0.3 * d)] * 15
    assert set(_locks(_pink(), seq)) == {0}


def test_lock_is_kept_while_the_lane_is_lost():
    pid = PIDController(_pink())
    for x in [_seen(0.0, 0.6, 0.3)] * 3:
        pid.compute_controls(x, DT)
    assert all(pid.compute_controls(LOST, DT).wheel == 100.0 for _ in range(8))


def test_integral_does_not_wind_up_in_a_corner_and_steer_the_next_straight():
    corner = [_seen(0.6, 0.6, 0.3)] * 50  # 2 s in a right-hand corner, well off the line
    straight = [_seen(0.0, 0.0)] * 12  # car on the line: the wheel should settle at straight
    old = _wheels(live_pid_config(), corner + straight)[-1]
    # Without the outside setup, which after a right corner aims left of the line on purpose
    # (tests/test_pink_setup.py): here only the integral is under test.
    new = _wheels(dataclasses.replace(_pink(), setup_dir=0), corner + straight)[-1]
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
                                          corner_lock_bend=0.3, corner_lock_inside=0.33,
                                          integral_bleed_s=0.5))  # inert while on / zone are 0
    for x in seq:
        ca, cb = a.compute_controls(x, DT), b.compute_controls(x, DT)
        assert (ca.wheel, ca.speed) == (cb.wheel, cb.speed)


# ---------------------------------------------------------------- steering lock balance (live)
def _rc(**kw):
    return main.RCConfig(dry_run=True, **kw)


def test_steering_note_flags_a_trim_that_shortens_one_lock():
    """Eleventh run: --steer-center-byte 0x75 left full left (0x40) 53 bytes from straight and full
    right (0xC0) 75 - left turns measured 30-40 % wider. The note gives the symmetric byte."""
    note = main.steering_balance_note(_rc(steer_center=0x75))
    assert note is not None and "left" in note and "--steer-left-byte 0x2a" in note
    note = main.steering_balance_note(_rc(steer_center=0x8B))
    assert note is not None and "--steer-right-byte 0xd6" in note


def test_steering_note_is_quiet_for_balanced_or_slightly_trimmed_locks():
    assert main.steering_balance_note(_rc()) is None                     # defaults 0x40 / 0x80 / 0xC0
    assert main.steering_balance_note(_rc(steer_center=0x7C)) is None    # 60 vs 68 bytes: within 15 %
    assert main.steering_balance_note(_rc(steer_left=0x2A, steer_center=0x75)) is None


def test_live_prints_the_steering_note_with_the_hardware_test(monkeypatch, capsys):
    monkeypatch.setattr(main, "run_hardware_test", lambda actuator: actuator.stop())
    assert main.main(["live", "--test-hardware", "--dry-run", "--steer-center-byte", "0x75"]) == 0
    assert "--steer-left-byte 0x2a" in capsys.readouterr().out
    assert main.main(["live", "--test-hardware", "--dry-run"]) == 0
    assert "note" not in capsys.readouterr().out
