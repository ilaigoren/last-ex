"""The pink track: a PINK sheet with thin WHITE lines (left / right border + dashed center), on a
light grey tiled floor; the car's blue underbody LEDs tint the sheet in front of it.

The same three-line corridor tracker as the light track (white sheet, black lines) runs on it -
straight centering, inner-wall guard, turn commit, hairpin - only the step that tells sheet from
lines differs (``track_theme="pink"``: colour instead of brightness). The scenes are the corridor
tests' own geometry drawn in the pink track's colours (measured on outputs/live/pink_track.jpg:
sheet BGR ~(161, 134, 238), HSV hue 172 / S ~112; grey tiles BGR ~(171, 182, 189), S ~25).
The reference photo's lines are black marker, so black ink on pink is covered too.
"""

import time

import cv2
import numpy as np
import pytest

from main import LIVE_CAMERA, build_parser, load_vision
from src.control.pid_controller import PIDController, live_pid_config
from src.vision.calibrator import config_from_sliders, sliders_from_config
from src.vision.corridor_tracker import AMBIGUOUS, DASH, SOLID, demote_cut_dashes, extract_thin_lines
from src.vision.cv_lane_detector import THEMES, CVLaneDetector, LaneDetectorConfig
from tests.test_corridor_tracker import (H, HALF, LIGHT_PALETTE, W, Scene, corner, hairpin, live_detector, run,
                                         straight)

PINK_SHEET = (161, 134, 238)   # BGR
TILE_FLOOR = (171, 182, 189)   # light grey tiles (V ~190: as bright as a white sheet in shade)
WHITE_INK = (250, 250, 250)
BLACK_INK = (25, 25, 25)
PINK_PALETTE = {"sheet": PINK_SHEET, "floor": TILE_FLOOR, "ink": WHITE_INK, "wall": (205, 205, 210)}


@pytest.fixture(autouse=True)
def pink_scenes(monkeypatch):
    """Every scene in this module is drawn as the pink track (white lines)."""
    monkeypatch.setattr(Scene, "palette", PINK_PALETTE)


def black_ink(monkeypatch):
    monkeypatch.setattr(Scene, "palette", {**PINK_PALETTE, "ink": BLACK_INK})


def pink_detector(**overrides) -> CVLaneDetector:
    return live_detector(track_theme="pink", **overrides)


def grout(sc: Scene, sheet_half: float, color=(118, 124, 128)):
    """Tile joints on the floor beside the sheet: long thin dark lines, along and across."""
    def ground_line(xa, za, xb, zb):
        t = np.linspace(0.0, 1.0, 300)
        p = sc._pts(xa + (xb - xa) * t, za + (zb - za) * t)
        if len(p) >= 2:
            cv2.polylines(sc.img, [np.round(p).astype(np.int32)], False, color, 2, cv2.LINE_AA)
    for x in (3.0, 5.0, 7.0, 9.0):
        for s in (-1, 1):
            ground_line(s * x, 0.3, s * x, 40.0)
    for z in np.arange(1.0, 30.0, 2.0):
        for s in (-1, 1):
            ground_line(s * (sheet_half + 0.05), z, s * 12.0, z)


def tiled_straight(cam_x=0.0, seed=0, sheet_half=2.0):
    """A straight on a narrow pink sheet, the tiled floor (with its joints) in view on both sides."""
    sc = Scene(cam_x, sheet=((-sheet_half, sheet_half), (0.3, 40.0)), seed=seed)
    grout(sc, sheet_half)
    sc.line(-HALF, 0.3, -HALF, 40.0)
    sc.line(HALF, 0.3, HALF, 40.0)
    sc.dashes(0.0, 0.3, 0.0, 40.0)
    return sc.img


def lit(img, k=0, shadow=0.45, led=(140.0, 35.0, 0.0)):
    """A soft hand / phone shadow drifting across the view and the car's blue LED glow at the bottom."""
    out = img.astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = 140 + 25 * k, 250 + 5 * k
    shade = np.exp(-(((xx - cx) / 120.0) ** 2 + ((yy - cy) / 45.0) ** 2))
    out *= (1.0 - shadow * shade)[..., None]
    glow = np.exp(-(((xx - W / 2) / 90.0) ** 2 + ((yy - H) / 30.0) ** 2))
    out += glow[..., None] * np.array(led)
    return np.clip(out, 0, 255).astype(np.uint8)


def line_mask(det: CVLaneDetector, frame: np.ndarray):
    hsv = det._prepare(frame)[0]
    sheet, lines = det._sheet_and_lines(hsv)
    cfg = det.config
    mask, _ = extract_thin_lines(lines, det._line_kernel, cfg.corridor_min_contrast, cfg.corridor_rel_contrast,
                                 cfg.corridor_sheet_fraction)
    return sheet, mask


# ------------------------------------------------------------------ sheet vs. lines vs. floor
@pytest.mark.parametrize("ink", ["white", "black"])
def test_lines_on_pink_are_extracted_and_the_bright_tiled_floor_is_not(ink, monkeypatch):
    if ink == "black":
        black_ink(monkeypatch)
    det = pink_detector()
    sheet, mask = line_mask(det, tiled_straight())
    near_sheet = cv2.dilate(sheet, np.ones((9, 9), np.uint8)) > 0
    assert mask[~near_sheet].mean() < 0.002            # the floor and its tile joints: nothing
    rows = mask[30:]                                    # the near rows: border, dash and border on each
    assert (rows.sum(axis=1) > 0).mean() > 0.95
    left, right = rows[:, :160].any(axis=1).mean(), rows[:, 161:].any(axis=1).mean()
    assert left > 0.95 and right > 0.95


def test_white_ink_reads_as_a_line_although_it_is_as_bright_as_the_sheet():
    """Brightness alone cannot see white on pink (V 250 vs 238): the light theme's own line image
    (brightness) shows no stroke at all where the pink theme's shows a deep one."""
    frame = straight()
    hsv = pink_detector()._prepare(frame)[0]
    _, pink_lines = pink_detector()._sheet_and_lines(hsv)
    v = hsv[..., 2].astype(int)
    for r in range(60, 72):                                          # near rows: on each, the white ink
        col = int(np.argmin(pink_lines[r]))
        assert np.median(pink_lines[r]) - pink_lines[r, col] > 90    # ...is a deep dark stroke
        assert abs(v[r, col] - np.median(v[r])) < 20                 # ...invisible in brightness


def test_the_light_theme_still_reads_brightness(monkeypatch):
    """Regression: the light theme's sheet and line image are exactly what they were (the absolute
    HSV sheet; the live preset's adaptive white sheet is tested in test_light_live.py)."""
    monkeypatch.setattr(Scene, "palette", LIGHT_PALETTE)
    det = live_detector(light_adaptive_sheet=False)
    hsv = det._prepare(straight())[0]
    sheet, lines = det._sheet_and_lines(hsv)
    assert np.array_equal(lines, hsv[..., 2])
    cfg = det.config
    lower = np.array(cfg.light_lower)
    lower[2] = max(int(lower[2]), int(cfg.light_relative_value * np.percentile(hsv[..., 2], 90)))
    expect = cv2.morphologyEx(cv2.inRange(hsv, lower, np.array(cfg.light_upper)), cv2.MORPH_OPEN,
                              np.ones((3, 3), np.uint8))
    assert np.array_equal(sheet, expect)


# ------------------------------------------------------------------ straights
@pytest.mark.parametrize("ink", ["white", "black"])
def test_straight_lane_on_pink_is_centered_with_both_rails(ink, monkeypatch):
    if ink == "black":
        black_ink(monkeypatch)
    r = run(pink_detector(), [straight()] * 3)[-1]
    assert r.found and r.confidence > 0.5
    assert abs(r.offset) < 0.06 and abs(r.lookahead_offset) < 0.06 and abs(r.curvature) < 0.05
    assert len(r.left_points) >= 5 and len(r.right_points) >= 5


def test_straight_beside_the_tiled_floor_is_centered():
    rs = run(pink_detector(), [tiled_straight(seed=k) for k in range(6)])
    assert all(r.found for r in rs)
    assert max(abs(r.offset) for r in rs) < 0.06 and max(abs(r.curvature) for r in rs) < 0.05


@pytest.mark.parametrize("cam_x", [-0.5, 0.5])
def test_lateral_drift_on_pink_is_reported(cam_x):
    small = run(pink_detector(), [straight(cam_x=cam_x * 0.5)] * 3)[-1]
    big = run(pink_detector(), [straight(cam_x=cam_x)] * 3)[-1]
    assert small.found and big.found
    assert np.sign(big.offset) == -np.sign(cam_x)
    assert abs(big.offset) > abs(small.offset) + 0.05


def test_dash_gap_on_pink_is_bridged_from_the_borders():
    det = pink_detector()
    run(det, [straight()] * 3)
    gap = run(det, [straight(skip=lambda x, z: z < 6.0)] * 4)
    assert all(r.found for r in gap)
    assert all(abs(r.offset) < 0.08 for r in gap)


def test_fresh_start_on_pink_needs_dashes_not_just_two_lines():
    assert not pink_detector().detect(straight(skip=lambda x, z: True)).found


def test_far_edge_of_the_pink_sheet_is_not_a_turn():
    rs = run(pink_detector(), [straight(sheet=((-6.0, 6.0), (0.3, 7.0)))] * 5)
    assert all(r.found for r in rs)
    assert max(abs(r.curvature) for r in rs) < 0.1


# ------------------------------------------------------------------ shadows and the LED glow
def test_soft_shadows_and_blue_led_tint_on_pink_give_no_turn():
    rs = run(pink_detector(), [lit(straight(seed=k), k) for k in range(10)])
    assert all(r.found for r in rs)
    assert max(abs(r.curvature) for r in rs) < 0.1
    assert max(abs(r.offset) for r in rs) < 0.1


def test_strong_blue_led_tint_keeps_the_sheet_and_its_lines():
    """Pink lit by the blue LEDs turns purple (hue ~150): still the sheet, the white lines still lines."""
    frame = lit(straight(), shadow=0.0, led=(220.0, 40.0, 0.0))
    det = pink_detector()
    hsv = det._prepare(frame)[0]
    sheet, mask = line_mask(det, frame)
    bottom = slice(hsv.shape[0] - 8, hsv.shape[0])
    assert np.median(hsv[bottom, 150:170, 0]) < 160              # the glow did shift the hue
    assert (sheet[bottom, 100:220] > 0).mean() > 0.8             # ...and it is still the sheet
    assert mask[bottom].any(axis=1).all()                         # the lines are still seen there
    r = run(pink_detector(), [frame] * 3)[-1]
    assert r.found and abs(r.offset) < 0.08 and abs(r.curvature) < 0.1


# ------------------------------------------------------------------ off the sheet
def test_bright_tiled_floor_alone_is_lost():
    sc = Scene(sheet=((30.0, 31.0), (30.0, 31.0)))  # no sheet in view
    grout(sc, 0.0)
    det = pink_detector()
    assert not any(r.found for r in run(det, [sc.img] * 4))


def test_a_white_sheet_with_black_lines_is_not_the_pink_track(monkeypatch):
    """The light track lying next to the pink one (as in the reference photo) is not a lane here."""
    monkeypatch.setattr(Scene, "palette", LIGHT_PALETTE)
    assert not any(r.found for r in run(pink_detector(), [straight()] * 4))


# ------------------------------------------------------------------ corners and hairpins
@pytest.mark.parametrize("ink", ["white", "black"])
@pytest.mark.parametrize("direction", [1, -1])
def test_90_degree_turn_on_pink_is_seen_early_and_turned_at_its_apex(direction, ink, monkeypatch):
    if ink == "black":
        black_ink(monkeypatch)
    commit = live_pid_config().turn_commit
    far = run(pink_detector(), [corner(direction)] * 4)[-1]
    assert far.found and 0.2 <= direction * far.curvature < commit
    results = run(pink_detector(), [corner(direction, zc=3.5)] * 4)
    assert direction * results[-1].curvature > 0.8
    pid = PIDController(live_pid_config())
    for res in results:
        wheel = pid.compute_controls(res, 0.04).wheel
    assert direction * wheel > 90.0


@pytest.mark.parametrize("scene", [corner, hairpin])
@pytest.mark.parametrize("direction", [1, -1])
def test_inner_wall_guard_on_pink_waits_for_the_apex(scene, direction):
    commit = live_pid_config().turn_commit
    det = pink_detector()
    approach = [det.detect(scene(direction, zc=zc)) for zc in np.arange(6.0, 4.2, -0.25) for _ in range(2)]
    assert all(r.found for r in approach)
    assert max(direction * r.curvature for r in approach) < commit
    r = run(det, [scene(direction, zc=3.75)] * 2)[-1]
    assert direction * r.curvature >= commit


@pytest.mark.parametrize("direction", [1, -1])
def test_180_degree_hairpin_on_pink_turns_the_right_way(direction):
    far = run(pink_detector(), [hairpin(direction)] * 4)[-1]
    assert far.found and 0.2 <= direction * far.curvature < live_pid_config().turn_commit
    r = run(pink_detector(), [hairpin(direction, zc=3.5)] * 4)[-1]
    assert r.found and direction * r.curvature > 0.8


@pytest.mark.parametrize("scene", [corner, hairpin])
@pytest.mark.parametrize("direction", [1, -1])
def test_pink_track_drives_like_the_light_track(scene, direction, monkeypatch):
    """Same geometry, the other colours: every control value matches the light track's frame by
    frame through a whole approach and turn (centering, guard, commit, hairpin hold all shared)."""
    zcs = [zc for zc in np.arange(7.0, 2.9, -0.25) for _ in range(2)]
    pink = run(pink_detector(), [scene(direction, zc=zc) for zc in zcs])
    monkeypatch.setattr(Scene, "palette", LIGHT_PALETTE)
    light = run(live_detector(), [scene(direction, zc=zc) for zc in zcs])
    assert all(p.found == q.found for p, q in zip(pink, light))
    assert max(abs(p.offset - q.offset) for p, q in zip(pink, light)) < 0.05
    assert max(abs(p.lookahead_offset - q.lookahead_offset) for p, q in zip(pink, light)) < 0.08
    assert max(abs(p.curvature - q.curvature) for p, q in zip(pink, light)) < 0.1


# ------------------------------------------------------------------ pink run 1 (real car, Dec 2026)
def sheet_share(det: CVLaneDetector, frame: np.ndarray) -> float:
    sheet, _ = det._sheet_and_lines(det._prepare(frame)[0])
    return cv2.countNonZero(sheet) / sheet.size


def narrow_sheet(margin=0.1, far=40.0, half=HALF, seed=0):
    """The outer border runs close to the sheet's edge: beyond it, the floor fills most of the view
    (every outer corner of the real pink track)."""
    sc = Scene(seed=seed, sheet=((-half - margin, half + margin), (0.3, far)))
    sc.line(-half, 0.3, -half, far)
    sc.line(half, 0.3, half, far)
    sc.dashes(0.0, 0.3, 0.0, far, start=0.4 * (seed % 2))
    return sc.img


def wide_lane(k=0, scale=1.3):
    """A lane wider than the camera prior (the real pink track's lane is 1.2-1.6x the prior)."""
    sc = Scene(seed=k)
    hw = HALF * scale
    sc.line(-hw, 0.3, -hw, 40.0)
    sc.line(hw, 0.3, hw, 40.0)
    sc.dashes(0.0, 0.3, 0.0, 40.0, start=0.4 * (k % 2))
    return sc.img


def hue_graded(img: np.ndarray, amp: int) -> np.ndarray:
    """The same picture with its hue swept +-amp across the view: skin (a hand at the lens) passes
    the pink hue range but is no single colour."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int)
    hsv[..., 0] = (hsv[..., 0] + np.linspace(-amp, amp, img.shape[1]).astype(int)[None, :]) % 180
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def test_new_pink_defaults():
    cfg = LaneDetectorConfig(track_theme="pink")
    assert cfg.color_min_sheet_fraction == 0.1 and cfg.light_min_road_fraction == 0.45
    assert cfg.color_max_hue_spread == 14.0 and cfg.color_cut_blobs_not_dashes


@pytest.mark.parametrize("margin,far", [(0.05, 40.0), (0.1, 6.0), (0.05, 4.0), (0.3, 4.0)])
def test_outer_corner_with_the_floor_filling_the_view_is_still_tracked(margin, far):
    """Run 1 lost the lane at four outer corners (sheet share 0.14-0.3 < 0.45), the lines in plain
    view; the car stopped with its wheel held and ran off at the last one."""
    frame = narrow_sheet(margin, far)
    assert 0.1 < sheet_share(pink_detector(), frame) < 0.45
    rs = run(pink_detector(), [frame] * 4)
    assert all(r.found for r in rs) and abs(rs[-1].offset) < 0.05
    assert not run(pink_detector(color_min_sheet_fraction=0.45), [frame] * 4)[-1].found  # the old gate


def test_lane_wider_than_the_prior_is_learned_and_both_borders_traced():
    """Run 1: gap-row centers come from the half-widths, so with the prior 1.2-1.6x too narrow the
    line never looked straight and the widths never learned (gap rows 20 px off the dashes)."""
    det = pink_detector()
    det.detect(wide_lane(0))
    prior = det._corridor.geometry.hr(71)
    rs = run(det, [wide_lane(k) for k in range(40)])
    g, trace, r = det._corridor.geometry, det.corridor_debug["trace"], rs[-1]
    assert g.hl(71) / prior > 1.15 and g.hr(71) / prior > 1.15
    assert abs(g.hl(71) - g.hr(71)) < 3
    assert r.found and abs(r.offset) < 0.03
    assert trace.n_left >= 30 and trace.n_right >= 30


def test_widths_are_not_learned_from_a_view_mostly_of_the_floor():
    """Tracked on little sheet (outer corners, the sheet's edge), learned only on a full view."""
    hw = HALF * 1.3
    det = pink_detector()
    det.detect(wide_lane(0))
    prior = det._corridor.geometry.hr(71)
    frames = [narrow_sheet(0.1, half=hw, seed=k) for k in range(40)]
    assert sheet_share(det, frames[0]) < det.config.light_min_road_fraction
    assert all(r.found for r in run(det, frames))
    assert det._corridor.geometry.hr(71) == pytest.approx(prior, abs=1.0)


@pytest.mark.parametrize("amp", [20, 25])
def test_many_coloured_skin_in_the_pink_range_is_not_the_sheet(amp):
    """A hand at the lens (run 1: a lane on 74 of 111 such frames)."""
    frame = hue_graded(straight(), amp)
    assert not any(r.found for r in run(pink_detector(), [frame] * 4))
    assert run(pink_detector(color_max_hue_spread=0.0), [frame] * 4)[-1].found  # only the check stops it


@pytest.mark.parametrize("make", [straight, lambda: hue_graded(straight(), 10), tiled_straight,
                                  lambda: lit(straight(), shadow=0.0, led=(220.0, 40.0, 0.0))],
                         ids=["plain", "hue-10", "tiled", "led"])
def test_the_one_coloured_sheet_passes_the_hue_check(make):
    frame = make()  # drawn here, in the pink palette
    det = pink_detector()
    hsv = det._prepare(frame)[0]
    sheet, _ = det._sheet_and_lines(hsv)
    assert det._hue_spread(hsv, sheet) < det.config.color_max_hue_spread
    assert run(det, [frame] * 3)[-1].found


def test_a_dash_cut_by_the_image_edge_is_not_trusted():
    """Run 1, hairpin 2: the island's curved tip, cut by the image edge, measured dash-sized."""
    w = 320
    stats = np.array([[0, 0, w, 72, 9999],            # background
                      [0, 40, 12, 10, 60],            # cut by the left edge
                      [w - 9, 30, 9, 12, 50],         # cut by the right edge
                      [150, 40, 6, 12, 50],           # a dash in the open
                      [0, 10, 40, 60, 300]], np.int32)  # a cut border: stays SOLID
    kinds = np.array([0, DASH, DASH, DASH, SOLID], np.int8)
    out = demote_cut_dashes(kinds.copy(), stats, w)
    assert list(out[1:]) == [AMBIGUOUS, AMBIGUOUS, DASH, SOLID]


def test_the_light_theme_keeps_its_gates_and_its_dashes(monkeypatch):
    """None of the pink-only rules touch the light track: its own sheet-share gate still applies -
    light_min_road_fraction (0.45), or the live preset's light_min_sheet_fraction."""
    monkeypatch.setattr(Scene, "palette", LIGHT_PALETTE)
    frame = narrow_sheet(0.05, 40.0)
    det = live_detector(light_min_sheet_fraction=0.0)
    sheet, _ = det._sheet_and_lines(det._prepare(frame)[0])
    share = cv2.countNonZero(sheet) / sheet.size
    assert share < 0.45
    assert not any(r.found for r in run(det, [frame] * 4))
    assert not any(r.found for r in run(live_detector(light_min_sheet_fraction=share + 0.02), [frame] * 4))


# ------------------------------------------------------------------ speed
def test_pink_vision_is_fast():
    det = pink_detector()
    frames = [lit(corner(1), 1), tiled_straight(), lit(hairpin(-1), 2), straight()] * 5
    det.detect(frames[0])
    times = []
    for f in frames:
        t0 = time.perf_counter()
        det.detect(f)
        times.append(time.perf_counter() - t0)
    assert np.median(times) < 0.012  # < 12 ms a frame (typically ~3-4 ms)


# ------------------------------------------------------------------ CLI, calibration, auto
def test_pink_is_a_theme_that_auto_never_picks():
    assert "pink" in THEMES
    det = CVLaneDetector(LaneDetectorConfig(track_theme="auto", auto_theme_frames=5, **LIVE_CAMERA))
    for _ in range(10):
        det.detect(straight())
    assert det.theme != "pink"  # set it explicitly: --track-theme pink


@pytest.mark.parametrize("mode", ["video-overlay", "live", "calibrate"])
def test_cli_track_theme_pink(mode):
    extra = ["--input", "x.mp4"] if mode == "video-overlay" else []
    args = build_parser().parse_args([mode, *extra, "--track-theme", "pink"])
    assert load_vision(args).track_theme == "pink"
    live = load_vision(args, base=LaneDetectorConfig(**LIVE_CAMERA))  # what 'live' / --live-preset build
    assert live.track_theme == "pink" and live.corridor_wall_q == LIVE_CAMERA["corridor_wall_q"]


def test_pink_sliders_edit_the_sheet_range():
    base = LaneDetectorConfig(track_theme="pink")
    assert sliders_from_config(base) == (*base.color_sheet_lower, *base.color_sheet_upper, 55)
    cfg = config_from_sliders(base, (150, 60, 70, 5, 255, 250, 60))
    assert cfg.color_sheet_lower == (150, 60, 70) and cfg.color_sheet_upper == (5, 255, 250)
    assert cfg.light_lower == base.light_lower and cfg.asphalt_lower == base.asphalt_lower
