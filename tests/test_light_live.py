"""The white track (white sheet, black lines) in ``live``: the adaptive white sheet, the sheet-share
gate at the sheet's edge, auto's lane votes, and the light / auto live controller preset.

Everything here is switched on by main.LIVE_CAMERA / LIGHT_LIVE_PID only: the defaults (offline
video-overlay, the simulator) keep the old behaviour, which the other test files pin down."""

import dataclasses
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, ThemePresetController, live_pid_config
from src.models.data_models import DetectionResult
from src.runs.archive import LiveRunRecorder, read_meta
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig
from tests.test_corridor_tracker import corner, hairpin, run, straight
from tests.test_pink_track import narrow_sheet
from tests.test_run_archive import _Args

ROOT = Path(__file__).resolve().parents[1]
LIVE_FRAMES = ROOT / "tests" / "data"
WHITE_TRACK = ROOT / "videos" / "white_track.mp4"
DARK_COURSE = ROOT / "videos" / "2026110811243200.mp4"
DT = 0.04


def _live(theme="light", **overrides) -> CVLaneDetector:
    return CVLaneDetector(LaneDetectorConfig(**{**main.LIVE_CAMERA, **overrides}).with_theme(theme))


def _frame(name: str) -> np.ndarray:
    frame = cv2.imdecode(np.fromfile(LIVE_FRAMES / name, np.uint8), cv2.IMREAD_COLOR)  # non-ASCII paths
    assert frame is not None, name
    return frame


def _dim(frame: np.ndarray, gain: float = 0.62) -> np.ndarray:
    """The same view 38 % darker (the white sheet at V ~100-105, below the absolute 110)."""
    return np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def _hsv_rows(*bands, width=320):
    """An HSV ROI built from (rows, H, S, V) bands, top to bottom."""
    return np.vstack([np.tile(np.array(hsv, np.uint8), (rows, width, 1)) for rows, *hsv in bands])


def _video(path: Path, start: int, stop: int, transform=lambda f: f):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(start, stop):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(transform(frame))
    cap.release()
    return frames


# ------------------------------------------------------------------ presets
def test_the_white_track_options_are_off_by_default_and_on_in_the_live_preset():
    default = LaneDetectorConfig()
    assert (default.light_adaptive_sheet, default.light_min_sheet_fraction, default.light_fresh_both_borders,
            default.auto_lane_vote) == (False, 0.0, False, False)
    live = LaneDetectorConfig(**main.LIVE_CAMERA)
    assert live.light_adaptive_sheet and live.light_fresh_both_borders and live.auto_lane_vote
    assert 0.0 < live.light_min_sheet_fraction < live.light_min_road_fraction


def test_the_light_live_preset_is_the_proven_corner_lock_family_without_the_pink_only_extras():
    light = main.live_pid_base("light")
    assert light == dataclasses.replace(live_pid_config(), **main.LIGHT_LIVE_PID)
    assert main.LIGHT_LIVE_PID == main.SHEET_LIVE_PID
    # corner lock, clean exit, minimum lock, veto, integral anti-windup, D-term cap
    assert light.corner_lock_on > 0.0 and light.corner_lock_clean_exit and light.corner_lock_min_s > 0.0
    assert light.turn_veto_side > 0.0 and light.integral_zone > 0.0 and light.derivative_limit > 0.0
    # tuned on the pink track's geometry only: the outside setup, the turn slow-down, the hairpin hold
    assert (light.setup_dir, light.turn_throttle_cut, light.corner_lock_hairpin_s) == (0, 0, 0.0)
    # pink = the same family + its own extras, unchanged
    pink = main.live_pid_base("pink")
    assert all(getattr(pink, k) == v for k, v in main.SHEET_LIVE_PID.items())
    assert pink.setup_dir == 1 and pink.turn_throttle_cut == 3 and pink.corner_lock_hairpin_s > 0.0
    # dark (and the simulator's PIDConfig) keep their settings
    assert main.live_pid_base("dark") == live_pid_config()
    assert PIDConfig().corner_lock_on == 0.0


def test_live_controller_is_a_plain_pid_for_a_fixed_theme():
    for theme in ("light", "pink", "dark"):
        ctl = main.live_controller(_live(theme), None)
        assert type(ctl) is PIDController and ctl.config == main.live_pid_base(theme)


def test_auto_live_controller_follows_the_theme_auto_settles_on():
    det = _live("auto")
    ctl = main.live_controller(det, None)
    assert isinstance(ctl, ThemePresetController)
    assert ctl.config == main.live_pid_base(det.theme)
    for _ in range(3):
        det.detect(_frame("live_straight.jpg"))        # votes light
    assert det.theme == "light"
    ctl.compute_controls(DetectionResult(found=True), DT)
    assert ctl.config == main.live_pid_base("light") and ctl.config.corner_lock_on > 0.0


def test_theme_preset_controller_swaps_the_settings_not_the_state():
    dark, light = live_pid_config(), dataclasses.replace(live_pid_config(), kp=1.0)
    theme = ["dark"]
    ctl = ThemePresetController(lambda: theme[0], {"dark": dark, "light": light}, initial="dark")
    seen = DetectionResult(found=True, offset=0.3, lookahead_offset=0.3, confidence=1.0)
    ctl.compute_controls(seen, DT)
    pid = ctl.pid
    theme[0] = "light"
    ctl.compute_controls(seen, DT)
    assert ctl.pid is pid and ctl.config is light
    theme[0] = "pink"                                   # no preset for it: keeps the current one
    ctl.compute_controls(seen, DT)
    assert ctl.config is light
    with pytest.raises(ValueError):
        ThemePresetController(lambda: "dark", {})


def test_the_recorder_keeps_the_settings_auto_switched_to(tmp_path):
    rec = LiveRunRecorder(tmp_path / "run", "r", _Args(), git={})
    rec.start(theme="auto", pid_config={"kp": 1.0}, video_fps=25.0)
    meta = rec.finish("finished", theme_summary="light (auto)", pid_config=main.live_pid_base("light"))
    assert meta["resolved"]["pid_config"]["corner_lock_on"] == main.SHEET_LIVE_PID["corner_lock_on"]
    assert read_meta(tmp_path / "run")["resolved"]["pid_config"]["corner_lock_on"] > 0.0
    rec2 = LiveRunRecorder(tmp_path / "run2", "r2", _Args(), git={})
    rec2.start(theme="pink", pid_config={"kp": 1.0}, video_fps=25.0)
    assert rec2.finish("finished")["resolved"]["pid_config"] == {"kp": 1.0}  # unchanged: kept


# ------------------------------------------------------------------ the adaptive white sheet
def test_the_white_sheet_follows_the_exposure():
    """Sheet V 170 and the same scene 38 % darker (V 105): sheet both times, and the line image
    puts the sheet at the same level - while the absolute range (V >= 110) loses the dim one."""
    for gain in (1.0, 0.62):
        hsv = _hsv_rows((40, 75, 10, int(170 * gain)), (20, 0, 0, int(30 * gain)))  # sheet / a black line
        sheet, lines = _live()._sheet_and_lines(hsv)
        assert sheet[2:38].all() and not sheet[42:].any()
        assert abs(int(np.median(lines[:40])) - LaneDetectorConfig().light_line_level) <= 2
    dim = _hsv_rows((40, 75, 10, 105), (20, 0, 0, 20))
    assert not _live(light_adaptive_sheet=False)._sheet_and_lines(dim)[0].any()


def test_a_light_grey_floor_is_not_the_white_sheet():
    """A floor at 0.74 x the sheet's brightness, S 22 (the hard case): not sheet."""
    hsv = _hsv_rows((30, 75, 10, 170), (30, 20, 22, 126))
    sheet, _ = _live()._sheet_and_lines(hsv)
    assert sheet[2:28].all() and not sheet[32:].any()


def test_ceiling_light_glare_does_not_raise_the_sheet_level():
    """Blown-out glare over a fifth of the ROI: the rest of the sheet stays sheet."""
    hsv = _hsv_rows((48, 75, 10, 160), (12, 0, 0, 255))
    sheet, _ = _live()._sheet_and_lines(hsv)
    assert sheet[2:46].all()


def test_no_white_sheet_when_the_neutral_surface_is_not_the_brightest():
    """Beside the pink sheet (H 169 S 118 V 204) the bluish grey floor (H 95 S 29 V 99) is the most
    neutral surface, but far darker than the sheet: there is no white sheet in view."""
    hsv = _hsv_rows((36, 169, 118, 204), (36, 95, 29, 99))
    assert not _live()._sheet_and_lines(hsv)[0].any()
    assert _live(light_sheet_brightest=0.0)._sheet_and_lines(hsv)[0][40:].any()  # the guard at work


def test_the_live_light_track_frames_are_found_dim_too():
    for name in ("live_straight.jpg", "live_curve_entry.jpg", "live_hairpin_left.jpg", "live_long_right_curve.jpg"):
        frame = _dim(_frame(name))
        assert all(r.found for r in run(_live(), [frame] * 3)), name
        assert not any(r.found for r in run(_live(light_adaptive_sheet=False), [frame] * 3)), name


def test_off_mat_live_frames_stay_lost():
    for name in ("live_start_offmat.jpg", "live_mat_edge.jpg", "live_ceiling.png", "live_mat_border.png"):
        for theme in ("light", "auto"):
            assert not any(r.found for r in run(_live(theme), [_frame(name)] * 4)), (name, theme)


def test_synthetic_white_track_straight_corners_and_hairpins_are_found():
    for frames in ([straight()] * 3, [corner(1)] * 3, [corner(-1)] * 3, [hairpin(1)] * 3, [hairpin(-1)] * 3,
                   [_dim(straight())] * 3):
        assert all(r.found for r in run(_live(), frames))


# ------------------------------------------------------------------ the corridor's gates
def test_the_lane_along_the_sheet_edge_is_kept():
    """The outer border close to the sheet's edge: the sheet fills ~31 % of the ROI, the lines are
    in plain view (every outer corner). The old 0.45 gate stopped the car there."""
    frame = narrow_sheet(0.05, 40.0)
    assert all(r.found for r in run(_live(), [frame] * 4))
    assert not any(r.found for r in run(_live(light_min_sheet_fraction=0.0), [frame] * 4))


def test_a_fresh_start_on_one_dash_needs_both_borders_or_one_all_along():
    """live_mat_border.png: one sideways dash plus the mat border's pieces (6 + 2 rows of 11)."""
    frame = _frame("live_mat_border.png")
    assert not any(r.found for r in run(_live(), [frame] * 3))
    assert any(r.found for r in run(_live(light_fresh_both_borders=False), [frame] * 3))


# ------------------------------------------------------------------ auto: lane votes
def test_auto_stays_lost_and_unvoted_until_it_sees_a_lane():
    """The car on the floor before the run, or facing off the mat: no lane, no vote."""
    for name in ("live_start_offmat.jpg", "live_mat_edge.jpg"):
        det = _live("auto")
        assert not any(r.found for r in run(det, [_frame(name)] * 5))
        assert not any(det._theme_votes)


def test_auto_votes_light_for_a_dim_white_sheet():
    det = _live("auto")
    frames = [_dim(_frame("live_straight.jpg"))] * LaneDetectorConfig().auto_theme_frames
    results = run(det, frames)
    assert det.theme == "light" and det.theme_locked and results[-1].found


def test_auto_never_votes_for_the_bluish_grey_floor():
    """The current room's floor (H 95 S 29 V 99): inside the navy range (the colour vote said dark),
    and the brightest surface when it fills the view (a "white sheet" by its own level) - but it
    carries no lane: its noise specks are not ink (auto_light_dash_ratio)."""
    rng = np.random.default_rng(3)
    hsv = np.dstack([np.full((180, 320), 95), np.clip(29 + rng.normal(0, 4, (180, 320)), 0, 255),
                     np.clip(99 + rng.normal(0, 8, (180, 320)), 0, 255)]).astype(np.uint8)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    det = _live("auto")
    assert not any(r.found for r in run(det, [frame] * 10))
    assert not any(det._theme_votes)
    loose = _live("auto", auto_light_dash_ratio=1.0)
    run(loose, [frame] * 3)
    assert loose._theme_votes[1] > 0                      # the guard at work


@pytest.mark.skipif(not DARK_COURSE.exists(), reason="videos/2026110811243200.mp4 not present")
def test_auto_still_locks_dark_on_the_dark_course():
    det = _live("auto")
    results = run(det, _video(DARK_COURSE, 0, 40))
    assert det.theme == "dark" and det.theme_locked
    assert np.mean([r.found for r in results[25:]]) > 0.9


# ------------------------------------------------------------------ the early white-track video
@pytest.mark.skipif(not WHITE_TRACK.exists(), reason="videos/white_track.mp4 not present")
@pytest.mark.parametrize("theme", ["light", "auto"])
@pytest.mark.parametrize("gain", [1.0, 0.62])
def test_white_track_video_is_read_in_live(theme, gain):
    det = _live(theme)
    found = [r.found for r in run(det, _video(WHITE_TRACK, 0, 381, lambda f: _dim(f, gain)))]
    assert np.mean(found) > 0.95
    assert det.theme == "light"


@pytest.mark.skipif(not WHITE_TRACK.exists(), reason="videos/white_track.mp4 not present")
def test_white_track_video_hand_held_section_is_lost_in_live():
    det = _live()
    run(det, _video(WHITE_TRACK, 600, 695))             # on the lane until it is picked up
    assert np.mean([r.found for r in run(det, _video(WHITE_TRACK, 695, 766))]) < 0.05


def test_light_live_vision_is_fast():
    det = _live()
    frames = [straight(), corner(1), hairpin(-1), _dim(straight()), _frame("live_straight.jpg")] * 4
    det.detect(frames[0])
    times = []
    for f in frames:
        t0 = time.perf_counter()
        det.detect(f)
        times.append(time.perf_counter() - t0)
    assert np.median(times) < 0.012  # < 12 ms a frame (typically ~3-5 ms)
