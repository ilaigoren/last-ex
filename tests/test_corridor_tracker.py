"""Light-track corridor tracker (src/vision/corridor_tracker.py and its use in the detector):
thin-line extraction against a dark textured floor, three-line tracking (gap bridging from the
borders, the turn signal from a border running sideways in 90 / 180 degree turns), temporal
smoothing, and the controller / overlay ends of it.

Frames are drawn by a small pinhole camera over a flat floor, with the real car's live camera
preset (main.LIVE_CAMERA: horizon at 55.5 % of the height, lane 2.4 x the depth below it).
"""

import dataclasses

import cv2
import numpy as np
import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.io.overlay_renderer import OverlayRenderer
from src.models.data_models import ControlCommand, DetectionResult
from src.vision.corridor_tracker import (DASH, SOLID, CorridorGeometry, CorridorTracker, SignalFilter, Sweep,
                                         Trace, TraceRow, extract_thin_lines)
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig

W, H = 640, 360
HORIZON = 0.555 * H
F = 260.0          # focal length (px); camera height = 1 ground unit
HALF = 1.2         # lane half-width: the live preset's 2.4 x depth
SHEET = (205, 210, 212)
FLOOR = (70, 78, 84)
INK = (25, 25, 25)


def project(x, z, cam_x=0.0, yaw=0.0):
    """Ground point (x right, z ahead) -> pixel, for a camera at (cam_x, 0) turned ``yaw`` rad right."""
    dx = np.asarray(x, float) - cam_x
    z = np.asarray(z, float)
    c, s = np.cos(yaw), np.sin(yaw)
    xc, zc = c * dx - s * z, s * dx + c * z
    return np.column_stack([W / 2 + F * xc / zc, HORIZON + F / zc])


LIGHT_PALETTE = {"sheet": SHEET, "floor": FLOOR, "ink": INK, "wall": (160, 165, 170)}


class Scene:
    """A white sheet on a dark textured floor; black lines drawn on the ground. ``Scene.palette``
    sets the colours (BGR) - the pink-track tests swap it for every scene they draw."""

    palette = LIGHT_PALETTE

    def __init__(self, cam_x=0.0, yaw=0.0, sheet=((-6.0, 12.0), (0.3, 40.0)), seed=0):
        self.cam_x, self.yaw = cam_x, yaw
        rng = np.random.default_rng(seed)
        self.img = np.empty((H, W, 3), np.uint8)
        self.img[:] = self.palette["floor"]
        noise = rng.integers(-25, 26, (H, W, 1))  # carpet texture
        self.img = np.clip(self.img.astype(int) + noise, 0, 255).astype(np.uint8)
        self.img[: int(HORIZON)] = self.palette["wall"]
        (x0, x1), (z0, z1) = sheet
        self.polygon([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], self.palette["sheet"])

    def _pts(self, xs, zs):
        p = project(xs, zs, self.cam_x, self.yaw)
        keep = np.isfinite(p).all(axis=1) & (p[:, 1] > HORIZON + 1)
        return p[keep]

    def polygon(self, corners, color):
        xs, zs = [], []
        for (xa, za), (xb, zb) in zip(corners, corners[1:] + corners[:1]):
            t = np.linspace(0.0, 1.0, 200)
            xs.extend(xa + (xb - xa) * t)
            zs.extend(za + (zb - za) * t)
        p = self._pts(np.array(xs), np.array(zs))
        p[:, 1] = np.maximum(p[:, 1], HORIZON + 1)
        cv2.fillPoly(self.img, [np.round(p).astype(np.int32)], color)

    def line(self, xa, za, xb, zb, thick=3):
        t = np.linspace(0.0, 1.0, 300)
        p = self._pts(xa + (xb - xa) * t, za + (zb - za) * t)
        if len(p) >= 2:
            cv2.polylines(self.img, [np.round(p).astype(np.int32)], False, self.palette["ink"], thick,
                          cv2.LINE_AA)

    def dashes(self, xa, za, xb, zb, start=0.0, dash=0.8, gap=0.8, skip=lambda x, z: False):
        length = float(np.hypot(xb - xa, zb - za))
        ux, uz = (xb - xa) / length, (zb - za) / length
        s = start
        while s < length:
            e = min(s + dash, length)
            mx, mz = xa + ux * (s + e) / 2, za + uz * (s + e) / 2
            if not skip(mx, mz):
                self.line(xa + ux * s, za + uz * s, xa + ux * e, za + uz * e, thick=4)
            s += dash + gap


def straight(cam_x=0.0, yaw=0.0, skip=lambda x, z: False, sheet=None, seed=0):
    sc = Scene(cam_x, yaw, seed=seed) if sheet is None else Scene(cam_x, yaw, sheet=sheet, seed=seed)
    far = 40.0 if sheet is None else sheet[1][1]
    sc.line(-HALF, 0.3, -HALF, far)
    sc.line(HALF, 0.3, HALF, far)
    sc.dashes(0.0, 0.3, 0.0, far, skip=skip)
    return sc.img


def corner(direction=1, zc=5.0, cam_x=0.0):
    """A 90-degree turn (direction +1 = right) with its center line at z = zc."""
    sc = Scene(cam_x, sheet=((-14.0, 14.0), (0.3, 40.0)))
    d = direction
    sc.line(-d * HALF, 0.3, -d * HALF, zc + HALF)          # outer border, then across the end
    sc.line(-d * HALF, zc + HALF, d * 12.0, zc + HALF)
    sc.line(d * HALF, 0.3, d * HALF, zc - HALF)            # inner border, then sideways
    sc.line(d * HALF, zc - HALF, d * 12.0, zc - HALF)
    sc.dashes(0.0, 0.3, 0.0, zc)
    sc.dashes(0.0, zc, d * 12.0, zc, start=0.25)
    return sc.img


def hairpin(direction=1, zc=5.0):
    """A 180-degree turn: the lane comes back beside itself, 2 lane widths over."""
    sc = Scene(sheet=((-14.0, 14.0), (0.3, 40.0)))
    d = direction
    back = d * 4 * HALF  # centre of the returning lane
    sc.line(-d * HALF, 0.3, -d * HALF, zc + HALF)
    sc.line(-d * HALF, zc + HALF, back + d * HALF, zc + HALF)
    sc.line(back + d * HALF, zc + HALF, back + d * HALF, 0.3)
    sc.line(d * HALF, 0.3, d * HALF, zc - HALF)
    sc.line(d * HALF, zc - HALF, back - d * HALF, zc - HALF)
    sc.line(back - d * HALF, zc - HALF, back - d * HALF, 0.3)
    sc.dashes(0.0, 0.3, 0.0, zc)
    sc.dashes(0.0, zc, back, zc, start=0.25)
    sc.dashes(back, zc, back, 0.3, start=0.25)
    return sc.img


def live_detector(**overrides) -> CVLaneDetector:
    cfg = LaneDetectorConfig(track_theme="light", **main.LIVE_CAMERA)
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return CVLaneDetector(cfg)


def run(det, frames):
    return [det.detect(f) for f in frames]


# ------------------------------------------------------------------ thin-line extraction
def test_thin_lines_are_extracted_and_the_dark_textured_floor_is_not():
    gray = np.full((120, 320), 70, np.uint8)
    rng = np.random.default_rng(1)
    gray = np.clip(gray.astype(int) + rng.integers(-25, 26, gray.shape), 0, 255).astype(np.uint8)
    gray[:, 100:] = 205                      # the sheet, right of a wide stretch of floor
    cv2.line(gray, (150, 0), (150, 119), 30, 2)   # a border line
    cv2.line(gray, (220, 20), (220, 40), 30, 3)   # a dash
    mask, depth = extract_thin_lines(gray, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)),
                                     18, 0.22, 0.55)
    assert mask[:, 148:153].any(axis=1).mean() > 0.95       # the line, on every row
    assert mask[20:41, 218:223].any(axis=1).mean() > 0.9    # the dash
    assert mask[:, :92].mean() < 0.01                        # the floor: nothing
    assert depth[:, :92].max() == 0                          # not the sheet: no response at all
    assert mask[:, 160:210].mean() < 0.01 and mask[:, 230:].mean() < 0.01  # plain sheet


def test_the_sheet_edge_against_the_floor_is_not_a_thin_line():
    gray = np.full((80, 200), 205, np.uint8)
    gray[:, :60] = 70  # floor on the left: a step edge, not a line
    mask, _ = extract_thin_lines(gray, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)), 18, 0.22, 0.55)
    assert mask[:, 55:70].mean() < 0.05


# ------------------------------------------------------------------ three-line tracking
def test_straight_lane_is_centered_with_both_rails():
    r = live_detector().detect(straight())
    assert r.found and r.confidence > 0.5
    assert abs(r.offset) < 0.06 and abs(r.lookahead_offset) < 0.06
    assert abs(r.curvature) < 0.05
    assert len(r.left_points) >= 5 and len(r.right_points) >= 5
    y = max(p[1] for p in r.left_points)  # the rails lie left / right of the center line
    assert min(p[0] for p in r.left_points if p[1] == y) < W / 2 < max(p[0] for p in r.right_points if p[1] == y)


@pytest.mark.parametrize("cam_x", [-0.5, 0.5])
def test_lateral_drift_is_reported_not_masked(cam_x):
    """The car off-center (no anchoring of the line to the car): offset has the right sign and grows."""
    det_small, det_big = live_detector(), live_detector()
    small = run(det_small, [straight(cam_x=cam_x * 0.5)] * 3)[-1]
    big = run(det_big, [straight(cam_x=cam_x)] * 3)[-1]
    assert small.found and big.found
    assert np.sign(big.offset) == -np.sign(cam_x)  # car right of the lane -> lane center left
    assert abs(big.offset) > abs(small.offset) + 0.05


def test_dash_gap_is_bridged_from_the_borders():
    det = live_detector()
    run(det, [straight()] * 3)
    gap = run(det, [straight(skip=lambda x, z: z < 6.0)] * 4)  # no dashes on the near half
    assert all(r.found for r in gap)
    assert all(abs(r.offset) < 0.08 for r in gap)


def test_fresh_start_needs_dashes_not_just_two_lines():
    two_lines = straight(skip=lambda x, z: True)
    assert not live_detector().detect(two_lines).found


@pytest.mark.parametrize("direction", [1, -1])
def test_90_degree_turn_is_seen_early_and_turned_at_its_apex_the_right_way(direction):
    """Seen from afar (the turn signal slows the car, the right way), turned into at the apex."""
    far = run(live_detector(), [corner(direction)] * 4)[-1]
    assert far.found
    assert 0.2 <= direction * far.curvature < live_pid_config().turn_commit
    results = run(live_detector(), [corner(direction, zc=3.5)] * 4)
    near = results[-1]
    assert direction * near.curvature > 0.8
    # Near, the lookahead point (taken along the path) swings into the turn as well.
    assert direction * (near.lookahead_offset - near.offset) > 0.1
    # The live controller steers hard into it.
    pid = PIDController(live_pid_config())
    for res in results:
        wheel = pid.compute_controls(res, 0.04).wheel
    assert direction * wheel > 90.0


def test_turn_signal_is_stronger_the_nearer_the_corner():
    far = run(live_detector(), [corner(1, zc=9.0)] * 4)[-1]
    mid = run(live_detector(), [corner(1, zc=5.0)] * 4)[-1]
    near = run(live_detector(), [corner(1, zc=3.5)] * 4)[-1]
    assert near.found and mid.found and far.found
    commit = live_pid_config().turn_commit
    assert 0.19 <= far.curvature <= mid.curvature < commit < near.curvature  # seen early, turned when near


def test_90_degree_turn_with_only_the_outer_border_left():
    """In the corner the inner border has left the view: the outer one running across says 'turn'."""
    sc = Scene(sheet=((-14.0, 14.0), (0.3, 40.0)))
    zc = 4.0
    sc.line(-HALF, 0.3, -HALF, zc + HALF)
    sc.line(-HALF, zc + HALF, 12.0, zc + HALF)
    sc.dashes(0.0, 0.3, 0.0, zc)
    sc.dashes(0.0, zc, 12.0, zc, start=0.25)
    det = live_detector()
    r = run(det, [corner(1)] * 3 + [sc.img] * 3)[-1]
    assert r.found
    assert r.curvature > 0.35


@pytest.mark.parametrize("direction", [1, -1])
def test_180_degree_hairpin_turns_the_right_way(direction):
    far = run(live_detector(), [hairpin(direction)] * 4)[-1]
    assert far.found
    assert 0.2 <= direction * far.curvature < live_pid_config().turn_commit
    r = run(live_detector(), [hairpin(direction, zc=3.5)] * 4)[-1]
    assert r.found
    assert direction * r.curvature > 0.8


def test_far_edge_of_the_sheet_is_not_a_turn():
    """The sheet ends ahead (floor beyond): a long sideways dark edge, but no lane line."""
    det = live_detector()
    rs = run(det, [straight(sheet=((-6.0, 6.0), (0.3, 7.0)))] * 5)
    assert all(r.found for r in rs)
    assert max(abs(r.curvature) for r in rs) < 0.1


# ------------------------------------------------------------------ false turns on straights (live run 6)
# Live run 6 (Dec 2026, light track + a top-down video): twice the car dived LEFT mid-straight. The
# outer border, motion-blurred far ahead, dropped out of the line mask while still running on;
# the faint-corner search then took the paper's own edge (converging on that border, 7-21 rows
# above where the trace lost it) for the border turning left. These build the tracker's inputs
# directly: a straight corridor seen at process resolution (horizon 5 rows above the ROI).
RH, PW, HOR_ROW, CX = 72, 320, -5.0, 160.0


def _half(r):
    return 1.2 * (r - HOR_ROW)


def corridor_sweeps(left_until=21, left_line_to=0, ridges=(), right_until=9, dash_until=9):
    """Sweeps of a straight corridor whose LEFT border the scanline trace saw down to row
    ``left_until`` while its line runs on in the black-hat up to ``left_line_to``; ``ridges``:
    faint polylines (black-hat 12, the faint level is 6)."""
    depth = np.zeros((RH, PW), np.uint8)
    labels = np.zeros((RH, PW), np.int32)
    trace = Trace()
    for r in range(RH - 1, dash_until - 1, -2):
        lft, rgt = r >= left_until, r >= right_until
        trace.rows.append(TraceRow(row=float(r), center=CX, dash=CX, dash_kind=DASH, dash_label=3,
                                   left=CX - _half(r) if lft else None, left_kind=SOLID if lft else 0,
                                   left_label=1 if lft else 0,
                                   right=CX + _half(r) if rgt else None, right_kind=SOLID if rgt else 0,
                                   right_label=2 if rgt else 0))
    for r in range(RH):
        xl, xr = int(round(CX - _half(r))), int(round(CX + _half(r)))
        if r >= left_line_to and 0 <= xl < PW:
            depth[r, xl] = 30
            labels[r, xl] = 1 if r >= left_until else 0
        if r >= right_until and 0 <= xr < PW:
            depth[r, xr], labels[r, xr] = 30, 2
        if r >= dash_until:
            depth[r, int(CX)] = 40
    for pts in ridges:
        cv2.polylines(depth, [np.round(np.array(pts)).astype(np.int32)], False, 12, 1)
    kinds = np.array([0, SOLID, SOLID, DASH], np.int8)
    tracker = CorridorTracker(CorridorGeometry.prior(2.4, HOR_ROW))
    return tracker.sweeps(trace, labels, kinds, depth=depth, faint_level=6.0)


def test_paper_edge_beside_a_border_that_runs_on_is_not_a_turn():
    """The live run's false 'turn left': the border runs on (faint) past where it was traced, and a
    faint line (the paper edge) passes 9 rows above that point, running outward."""
    x_end = CX - _half(21)
    paper_edge = [(x_end - 4, 12), (x_end - 30, 18.5)]
    assert corridor_sweeps(ridges=[paper_edge]) == []


def test_faint_inner_corner_still_turns():
    """The border really ENDS (no line above) and bends sideways from its end: an inner corner."""
    x_end = CX - _half(21)
    sweeps = corridor_sweeps(left_line_to=21, ridges=[[(x_end - 2, 21), (x_end - 40, 22)]])
    assert [(s.side, s.direction, s.faint) for s in sweeps] == [("left", -1, True)]


def test_line_crossing_past_the_border_end_is_not_a_turn():
    """A T, not an L: a line running off both ways from the border's end does not say which way."""
    x_end = CX - _half(21)
    assert corridor_sweeps(left_line_to=21, ridges=[[(x_end + 40, 21), (x_end - 40, 22)]]) == []


def test_outer_border_bending_across_the_lane_turns_toward_it():
    """Live run 6's real corner: the outer (left) border ran on past the dashes, then bent ACROSS
    the lane in front of the car, too faint for the line mask: a right turn."""
    x_end = CX - _half(15)
    sweeps = corridor_sweeps(left_until=15, left_line_to=15, ridges=[[(x_end + 2, 15), (x_end + 60, 14)]],
                             dash_until=21, right_until=25)
    assert [(s.side, s.direction, s.faint) for s in sweeps] == [("left", 1, True)]


def shadowed_straight(k):
    """A straight with a soft hand / phone shadow drifting across it and the car's blue LED glow
    at the bottom of the view."""
    img = straight(seed=k).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = 140 + 25 * k, 250 + 5 * k
    shade = np.exp(-(((xx - cx) / 120.0) ** 2 + ((yy - cy) / 45.0) ** 2))
    img *= (1.0 - 0.45 * shade)[..., None]                          # soft shadow, no hard edge
    glow = np.exp(-(((xx - W / 2) / 90.0) ** 2 + ((yy - H) / 30.0) ** 2))
    img += glow[..., None] * np.array([90.0, 20.0, 0.0])            # blue (BGR) LED glow
    return np.clip(img, 0, 255).astype(np.uint8)


def test_soft_shadows_and_led_glow_on_a_straight_give_no_turn():
    det = live_detector()
    rs = run(det, [shadowed_straight(k) for k in range(10)])
    assert all(r.found for r in rs)
    assert max(abs(r.curvature) for r in rs) < 0.1
    assert max(abs(r.offset) for r in rs) < 0.1


def test_single_stray_turn_frame_does_not_swerve_the_live_car():
    """Evidence on one frame only (the detector's filter keeps it <= 0.16): no turn commit, the
    car keeps its line on the straight."""
    pid = PIDController(live_pid_config())
    seen = lambda c: DetectionResult(found=True, offset=0.0, lookahead_offset=0.0, confidence=1.0, curvature=c)
    wheels = [pid.compute_controls(seen(c), 0.04).wheel for c in [0.0] * 5 + [0.16] + [0.0] * 5]
    assert max(abs(w) for w in wheels) < 20.0


# ------------------------------------------------------------------ tight-corner commit (live run 6)
def faint_outer_corner(direction=1, zc=4.0):
    """In the corner: the outer border, then its sideways part ACROSS the lane - thin and light
    (far, motion-blurred), below the line mask's contrast - and the dashes up to the turn."""
    sc = Scene(sheet=((-14.0, 14.0), (0.3, 40.0)))
    d = direction
    sc.line(-d * HALF, 0.3, -d * HALF, zc + HALF)
    t = np.linspace(0.0, 1.0, 300)
    p = sc._pts(-d * HALF + d * (12.0 + HALF) * t, np.full_like(t, zc + HALF))
    cv2.polylines(sc.img, [np.round(p).astype(np.int32)], False, (170, 170, 170), 1, cv2.LINE_AA)
    sc.dashes(0.0, 0.3, 0.0, zc - 0.4)
    return sc.img


@pytest.mark.parametrize("direction", [1, -1])
def test_faint_outer_bend_commits_a_full_lock_turn_within_three_frames(direction):
    # zc 3.75: the inner apex 2.55 camera heights ahead, just inside the live preset's turn-in
    # point (2.8, live run 7); the outer border running across the lane is a lane width beyond it.
    det = live_detector()
    pid = PIDController(live_pid_config())
    results = run(det, [faint_outer_corner(direction, zc=3.75)] * 3)
    assert direction * results[1].curvature >= live_pid_config().turn_commit  # confirmed on frame 2
    for r in results:
        wheel = pid.compute_controls(r, 0.04).wheel
    assert direction * wheel >= 90.0


def test_committed_turn_reaches_full_lock_even_in_a_burst_of_frames():
    """Live run 6: after a 0.38 s video freeze the frames came 10 ms apart, and at 600 %/s the wheel
    moved ~6 % a frame. A committed turn steers to lock at once, and the car riding on the inside
    of the straight (turned in early) does not steer back out against it."""
    def wheels(cfg):
        pid = PIDController(cfg)
        for _ in range(5):
            pid.compute_controls(DetectionResult(found=True, confidence=1.0), 0.04)
        turn = DetectionResult(found=True, offset=-0.3, lookahead_offset=-0.1, confidence=1.0, curvature=0.6)
        return [pid.compute_controls(turn, 0.01).wheel for _ in range(6)]
    new = wheels(live_pid_config())
    old = wheels(dataclasses.replace(live_pid_config(), turn_commit=0.0))
    assert new[4] >= 90.0                 # full lock within 5 frames (50 ms)
    assert old[-1] < 40.0                 # the old rate limit: still far from lock after 60 ms
    assert PIDConfig().turn_commit == 0.0  # simulator / benchmark controller unchanged


# ------------------------------------------------------------------ live run 7: turn in at the apex, hold the lane
# Live run 7 (Dec 2026, two top-down clips): the car rode toward the inner border on the short
# straights before the corners and turned in at full lock 2-3 car lengths early - across the inner
# border into the blank middle of the sheet. A corner gave a turn signal >= 0.35 as soon as it was
# in view (feed-forward toward the inside all along the straight) and committed full lock with its
# inner apex 1.6-2 lane widths ahead, while the inner border still ran on beside the car.
OLD_TURN = {"corridor_turn_apex": False, "corridor_turn_far": 0.12, "corridor_turn_near": 0.45,
            "corridor_turn_min": 0.35, "corridor_wall_q": 0.0}


@pytest.mark.parametrize("scene", [corner, hairpin])
@pytest.mark.parametrize("direction", [1, -1])
def test_no_full_lock_while_the_inner_border_still_runs_beside_the_car(scene, direction):
    """A short straight with a 90 / 180 degree corner ahead: while the inner border runs on past the
    near zone the live car neither commits nor gets pulled to the inside; at the apex it locks."""
    commit = live_pid_config().turn_commit
    old = run(live_detector(**OLD_TURN), [scene(direction, zc=5.0)] * 3)[-1]
    assert direction * old.curvature >= commit  # the old preset: full lock with the apex 3.8 ahead
    det = live_detector()
    pid = PIDController(live_pid_config())
    approach = []
    for zc in np.arange(6.0, 4.2, -0.25):  # inner apex 4.8 .. 3.05 camera heights ahead
        for _ in range(2):
            r = det.detect(scene(direction, zc=zc))
            approach.append((r, pid.compute_controls(r, 0.04).wheel))
    assert all(r.found for r, _ in approach)
    assert det._corridor.inner_wall(det.corridor_debug["trace"], direction, 72, det.config.corridor_wall_q)
    assert max(direction * r.curvature for r, _ in approach) < commit
    assert max(direction * w for _, w in approach) < 30.0
    for _ in range(2):
        r = det.detect(scene(direction, zc=3.75))  # apex 2.55 ahead: inside the near zone
        wheel = pid.compute_controls(r, 0.04).wheel
    assert direction * r.curvature >= commit
    assert direction * wheel >= 90.0


def test_inner_wall_is_the_inner_border_running_on_past_the_near_zone():
    geo = CorridorGeometry.prior(2.4, -8.1)  # live preset: depth ratio 0.6 at ROI row ~39
    tracker = CorridorTracker(geo)

    def trace(right_from, right_to=71):
        rows = []
        for r in range(71, 8, -2):
            c = 160.0
            rows.append(TraceRow(row=float(r), center=c, left=c - geo.hl(r), dash=c, dash_kind=DASH,
                                 right=c + geo.hr(r) if right_to >= r >= right_from else None))
        return Trace(rows)

    assert tracker.inner_wall(trace(21), 1, 72, 0.6)            # apex far ahead: wall
    assert not tracker.inner_wall(trace(43), 1, 72, 0.6)        # apex inside the near zone
    assert not tracker.inner_wall(trace(21, right_to=45), 1, 72, 0.6)  # not beside the car
    assert tracker.inner_wall(trace(21), -1, 72, 0.6)           # the left border runs on too


@pytest.mark.parametrize("direction", [1, -1])
def test_car_near_the_inner_border_with_the_next_corner_in_view_steers_back_into_its_lane(direction):
    """Corner exit onto a short straight: the car ends near the INNER border of the next corner (the
    right border before a right turn), that corner already in view. The offset reports it off-center
    toward that border - proportional to how far out it really is, ~0 when centered, no bias - and
    the live controller steers back toward the dashes; the old preset's feed-forward for the far
    corner steered it further in (live run 7)."""
    d = direction
    offsets = [run(live_detector(), [corner(d, zc=6.0, cam_x=d * k * HALF)] * 3)[-1].offset
               for k in (0.0, 0.4, 0.8)]
    assert abs(offsets[0]) < 0.06
    assert -d * offsets[2] > -d * offsets[1] > 0.1  # off-center toward the inner border: lane center the other way
    assert offsets[2] == pytest.approx(2.0 * offsets[1], rel=0.25)

    frames = [corner(d, zc=6.0, cam_x=d * 0.8 * HALF)] * 6

    def wheel(det, cfg):
        pid = PIDController(cfg)
        for res in run(det, frames):
            w = pid.compute_controls(res, 0.04).wheel
        return w

    old = wheel(live_detector(**OLD_TURN), dataclasses.replace(live_pid_config(), curve_feed_from=0.0))
    new = wheel(live_detector(), live_pid_config())
    assert d * old > 0.0     # the old preset: pulled further toward the inner border
    assert -d * new > 15.0   # now: steers back toward the dashes


# ------------------------------------------------------------------ temporal smoothing
def test_signal_filter_ignores_a_single_frame_glitch_and_follows_a_real_change():
    f = SignalFilter(alpha=0.65, gate=0.35)
    for _ in range(5):
        f.update(0.0)
    assert abs(f.update(0.9)) < 0.15           # one wild frame: barely moves
    assert abs(f.update(0.0)) < 0.1
    f.update(0.6)
    assert f.update(0.6) > 0.35                  # confirmed: followed at full weight


def test_signal_filter_damps_an_opposite_spike_right_after_a_real_change():
    f = SignalFilter(alpha=0.75, gate=0.3, release=0.3)
    for x in (0.0, 0.0, 0.8, 0.8, 0.8):
        v = f.update(x)
    assert v > 0.6
    assert f.update(-0.7) > 0.3                  # the wrong-way spike does not flip it


def test_signal_filter_holds_evidence_seen_every_other_frame():
    f = SignalFilter(alpha=0.75, gate=0.3, release=0.3)
    values = [f.update(x) for x in [0.0, 0.0] + [0.8, 0.0] * 5]
    assert min(values[5:]) > 0.4                 # attack fast, release slowly


def test_offset_is_steady_on_a_noisy_straight():
    """Camera noise frame to frame: the reported offset and the drawn line barely move."""
    det = live_detector()
    rs = run(det, [straight(seed=k) for k in range(12)])
    assert all(r.found for r in rs)
    offs = np.array([r.offset for r in rs[2:]])
    assert np.abs(np.diff(offs)).max() < 0.02
    ys = 0.8 * H
    xs = []
    for r in rs[2:]:
        p = np.array(r.center_points, float)
        o = np.argsort(p[:, 1])
        xs.append(np.interp(ys, p[o, 1], p[o, 0]))
    assert np.abs(np.diff(xs)).max() < 0.01 * W


def test_corridor_vision_is_fast():
    import time
    det = live_detector()
    frames = [corner(1), straight(), hairpin(-1)] * 5
    det.detect(frames[0])
    t0 = time.perf_counter()
    for f in frames:
        det.detect(f)
    assert (time.perf_counter() - t0) / len(frames) < 0.012  # < 12 ms a frame (typically ~3 ms)


# ------------------------------------------------------------------ controller and overlay
def test_curve_gain_is_off_by_default_and_on_for_the_live_car():
    assert PIDConfig().curve_gain == 0.0
    assert live_pid_config().curve_gain > 0.0
    turn = DetectionResult(found=True, offset=0.0, lookahead_offset=0.0, confidence=1.0, curvature=0.9)
    assert PIDController(PIDConfig()).compute_controls(turn, 0.04).wheel == 0.0
    pid = PIDController(live_pid_config())
    for _ in range(5):
        wheel = pid.compute_controls(turn, 0.04).wheel
    assert wheel > 80.0


def test_curve_feed_forward_does_not_hide_drift():
    """A turn signal adds steering; the drift term still counts (it is not replaced). Once the turn
    is committed (live preset: |curvature| >= 0.4) the wheel turns at least 1.6 x the feed-forward;
    drift to the OUTSIDE still adds to that, but the inside offset of an early turn-in can no
    longer steer back out against the turn."""
    def wheel(offset, curvature):
        pid = PIDController(live_pid_config())
        det = DetectionResult(found=True, offset=offset, lookahead_offset=offset, confidence=1.0,
                              curvature=curvature)
        for _ in range(5):
            w = pid.compute_controls(det, 0.04).wheel
        return w
    assert wheel(-0.4, 0.3) < wheel(0.0, 0.3) < wheel(0.4, 0.3)
    assert wheel(-0.4, 0.45) == wheel(0.0, 0.45) == pytest.approx(1.6 * 100.0 * 0.45)
    assert wheel(0.4, 0.45) > wheel(0.0, 0.45)
    # Below the commit (a corner still far ahead) the signal only slows the car: no feed-forward
    # pulls it toward the inner border (live run 7), so the drift terms alone steer.
    assert wheel(0.0, 0.35) == pytest.approx(0.0, abs=1e-6)
    assert wheel(-0.4, 0.35) == pytest.approx(wheel(-0.4, 0.0))
    assert PIDConfig().curve_feed_from == 0.0  # simulator / benchmark controller unchanged


def test_overlay_draws_rails_only_when_the_detector_reports_them():
    frame = straight()
    command = ControlCommand(wheel=0.0, speed=50.0)
    plain = DetectionResult(found=True, center_points=((320, 360), (320, 250)), roi_top=216)
    railed = DetectionResult(found=True, center_points=plain.center_points, roi_top=216,
                             left_points=((100, 360), (250, 250)), right_points=((540, 360), (390, 250)))
    a = OverlayRenderer().render(frame, plain, command)
    b = OverlayRenderer(show_rails=False).render(frame, plain, command)
    c = OverlayRenderer().render(frame, railed, command)
    assert np.array_equal(a, b)                 # no borders: drawn exactly as before
    assert not np.array_equal(a, c)
    assert np.abs(c[300, 180].astype(int) - a[300, 180].astype(int)).sum() > 0  # the lane fill


def test_detector_reports_rails_in_full_frame_pixels():
    r = live_detector().detect(straight())
    for pts in (r.left_points, r.right_points, r.center_points):
        arr = np.array(pts)
        assert (arr[:, 0] >= 0).all() and (arr[:, 0] < W).all()
        assert (arr[:, 1] >= r.roi_top - 1).all() and (arr[:, 1] <= H).all()


def test_lane_is_found_again_after_a_long_loss_even_if_the_learned_widths_no_longer_fit():
    """Round 8 (closed-loop model of the hand-drawn white track): the half-widths learned on one
    part of the track (the lane is 2-4 camera heights wide there and the dashes are off-center) made
    a fresh start on a narrower part fail every frame, and nothing is learned while lost: the lane
    stayed lost for good. After a long loss the detector now starts again from the preset widths."""
    det = live_detector()
    for _ in range(5):
        det.detect(straight())
    geo = det._corridor.geometry
    geo.pl, geo.ql, geo.pr, geo.qr = geo.pl * 1.4, geo.ql * 1.4, geo.pr * 0.68, geo.qr * 0.68
    carpet = np.clip(np.full((H, W, 3), FLOOR, int) + np.random.default_rng(1).integers(-25, 26, (H, W, 1)),
                     0, 255).astype(np.uint8)
    assert not any(det.detect(carpet).found for _ in range(12))  # off the sheet (held up, carried)
    found = [det.detect(straight(cam_x=0.1)).found for _ in range(4)]
    assert all(found), found


def _hold_wheels(cfg, frames):
    """Wheel per frame for (curvature, lookahead) inputs at 25 fps."""
    pid = PIDController(cfg)
    pid._parked = False
    return [pid.compute_controls(DetectionResult(found=True, confidence=1.0, curvature=c, lookahead_offset=la),
                                 0.04).wheel for c, la in frames]


@pytest.mark.parametrize("direction", [1, -1])
def test_turn_hold_keeps_a_flickering_corner_committed(direction):
    """Opt-in ``turn_hold_s``: on the real stream a corner's sweeping border is seen on about one
    frame in three, so the commit fell away after 2-3 frames (eighth run). Held, the wheel stays at
    lock between sightings while the lane ahead still lies toward the turn, and lets go after the
    hold time, at once when the lookahead swings back, or when the signal turns the other way."""
    d = direction
    cfg = dataclasses.replace(live_pid_config(), turn_hold_s=0.2, turn_hold_exit=0.15)
    flicker = [(d * 0.8, d * 0.5), (0.0, d * 0.5), (0.0, d * 0.5), (d * 0.8, d * 0.5), (0.0, d * 0.5)]
    held = _hold_wheels(cfg, flicker)
    plain = _hold_wheels(live_pid_config(), flicker)
    assert all(d * w >= 95.0 for w in held[1:]), held  # (frame 1: the wheel's rate limit, 80 %)
    assert d * plain[2] < 60.0  # without the hold the wheel falls away between sightings
    # released after the hold time (0.2 s = 5 frames)
    long_gap = _hold_wheels(cfg, [(d * 0.8, d * 0.5)] + [(0.0, d * 0.5)] * 8)
    assert d * long_gap[4] >= 95.0 and d * long_gap[-1] < 60.0, long_gap
    # released at once when the lane ahead is straight again
    straight_again = _hold_wheels(cfg, [(d * 0.8, d * 0.5), (0.0, 0.0), (0.0, 0.0)])
    assert d * straight_again[2] < d * straight_again[1] < 80.0, straight_again  # unwinds at once
    # released by a turn signal the other way
    other_way = _hold_wheels(cfg, [(d * 0.8, d * 0.5), (-d * 0.45, d * 0.5), (-d * 0.45, d * 0.5)])
    assert d * other_way[-1] < 0.0, other_way


def test_turn_hold_is_off_by_default():
    assert PIDConfig().turn_hold_s == 0.0 and live_pid_config().turn_hold_s == 0.0


# ------------------------------------------------------------------ hairpin (live run 9)
# Live run 9 (Dec 2026, top-down video_1): straights and both 90-degree corners clean, but the
# inner-wall guard held the 180-degree right hairpin at 0.35 on every frame - its rounded island tip
# stalled at depth ratio 0.47-0.58 while the outer border already put the apex at 0.78-0.98 - so the
# turn never committed and the wheel fell to 48-55 % half-way round: the car drove off the sheet.
def _hairpin_frame(direction, tip_row=35, outer_row=None):
    """Detector + (sweeps, trace) at process resolution: the island (border on the inside of a
    ``direction`` turn) traced from the car up to ``tip_row``, the outer border running across the
    lane in front at ``outer_row`` (default: where it places the apex at depth ratio ~0.8)."""
    det = live_detector()
    det._corridor = tracker = CorridorTracker(CorridorGeometry.prior(2.4, HOR_ROW))
    inner = "right" if direction > 0 else "left"
    rows = []
    for r in range(RH - 1, 8, -2):
        island = CX + direction * _half(r) if r >= tip_row else None
        outer = CX - direction * _half(r)
        rows.append(TraceRow(row=float(r), center=CX, dash=CX, dash_kind=DASH,
                             left=island if inner == "left" else outer,
                             right=island if inner == "right" else outer))
    cfg = det.config

    def outer_sweep(row):
        return Sweep(direction=direction, row=float(row), extent=60.0, side="left" if direction > 0 else "right",
                     points=np.array([[CX, float(row)]]))

    if outer_row is None:
        outer_row = next(r for r in range(0, RH) if 0.78 <= tracker.apex_ratio(
            outer_sweep(r), RH, cfg.corridor_focal_px, cfg.width_slope))
    return det, [outer_sweep(outer_row)], Trace(rows)


@pytest.mark.parametrize("direction", [1, -1])
def test_hairpin_island_does_not_hold_the_u_turn_back(direction):
    """The island runs on beside the car (a wall to the 90-degree rule), but its tip is near, the
    outer border puts the apex at hand and the lane ahead already bends that way: a hairpin - the
    turn is not capped, so it commits."""
    d = direction
    det, sweeps, trace = _hairpin_frame(d)
    assert det._corridor.inner_wall(trace, d, RH, det.config.corridor_wall_q)
    turn, hairpin = det._turn_signal(sweeps, RH, trace, lookahead=d * 0.4)
    assert hairpin == d
    assert d * turn >= live_pid_config().turn_commit


@pytest.mark.parametrize("direction", [1, -1])
def test_hairpin_needs_all_three_signs_else_the_wall_guard_holds(direction):
    """Before a 90-degree corner (closed-loop model) the outer border can also read near while the
    inner one still runs on: the guard lets go only with the island's tip near AND the lane ahead
    already bending (the dashes curve round the tip) - each missing sign keeps the cap."""
    d = direction
    cap = LaneDetectorConfig().corridor_wall_cap
    det, sweeps, trace = _hairpin_frame(d, tip_row=21)           # tip still far (depth ratio 0.34)
    assert det._turn_signal(sweeps, RH, trace, lookahead=d * 0.4) == (pytest.approx(d * cap), 0)
    det, sweeps, trace = _hairpin_frame(d)
    assert det._turn_signal(sweeps, RH, trace, lookahead=d * 0.15) == (pytest.approx(d * cap), 0)  # dashes straight
    det, sweeps, trace = _hairpin_frame(d, outer_row=12)         # outer border far: apex not at hand
    turn, hairpin = det._turn_signal(sweeps, RH, trace, lookahead=d * 0.4)
    assert hairpin == 0 and d * turn <= cap + 1e-9
    det, sweeps, trace = _hairpin_frame(d)
    det._uturn_dir, det._uturn_left = -d, 5                      # holding a hairpin the other way
    assert det._turn_signal(sweeps, RH, trace, lookahead=d * 0.4) == (pytest.approx(d * cap), 0)


def _hold(det, steps):
    """steps: (turn, hairpin, offset, lookahead) per frame -> held signal per frame."""
    return [det._hairpin_hold(t, h, o, la) for t, h, o, la in steps]


@pytest.mark.parametrize("direction", [1, -1])
def test_committed_hairpin_is_held_at_its_peak_through_the_u(direction):
    """Run 9: the hairpin's borders swept only on its first frames, then the signal decayed and the
    wheel fell to straight half-way round. Held, it stays at its peak for ``corridor_uturn_frames``
    after the last sighting, while the lane ahead keeps leaning into the turn."""
    d = direction
    det = live_detector()
    n = det.config.corridor_uturn_frames
    out = _hold(det, [(d * 0.6, d, 0.0, d * 0.4), (d * 0.85, d, 0.0, d * 0.5)]
                + [(d * 0.2, 0, 0.1 * d, d * 0.6)] * (n + 2))
    assert out[:2] == [d * 0.6, d * 0.85]
    assert all(v == pytest.approx(d * 0.85) for v in out[2:2 + n]), out
    assert out[2 + n] == pytest.approx(d * 0.2)  # the frame budget is spent
    # a turn signal below the commit does not arm it
    det = live_detector()
    assert _hold(det, [(d * 0.3, d, 0.0, d * 0.4), (d * 0.1, 0, 0.0, d * 0.4)]) == [d * 0.3, d * 0.1]


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("exit_step, why", [
    ((0.1, 0, 0.0, -0.2), "turned past the lane: it lies the other way"),
    ((0.1, 0, -0.4, 0.3), "cut inside"),
    ((-0.45, 0, 0.0, 0.3), "the other way commits"),
    ((0.1, 0, 0.0, 0.45), "the lane ahead swung back from its peak (a 90-degree corner): done"),
])
def test_hairpin_hold_lets_go(direction, exit_step, why):
    d = direction
    det = live_detector()
    t, h, o, la = exit_step
    out = _hold(det, [(d * 0.9, d, 0.0, d * 0.9), (d * 0.2, 0, 0.0, d * 0.7), (d * t, h, d * o, d * la),
                      (d * 0.2, 0, 0.0, d * 0.7)])
    assert out[1] == pytest.approx(d * 0.9)
    assert out[2] == pytest.approx(d * t), why
    assert out[3] == pytest.approx(d * 0.2), why  # and stays released


def test_lookahead_dipping_mid_u_does_not_end_the_hold():
    """At the island's tip, with the car on the inside, the lane ahead can look almost straight for
    a frame (closed-loop model; live run 9 dipped 0.61 -> 0.33): less than the settle drop."""
    det = live_detector()
    out = _hold(det, [(0.9, 1, 0.0, 0.61), (0.2, 0, 0.1, 0.33), (0.2, 0, 0.1, 0.38), (0.2, 0, 0.1, 0.66)])
    assert all(v == pytest.approx(0.9) for v in out), out


@pytest.mark.parametrize("direction", [1, -1])
def test_no_hairpin_on_straights_90_degree_corners_or_square_hairpins_on_approach(direction):
    """Regression: the hairpin rule never fires on a straight (car off-center / angled) nor on the
    approach to a 90-degree corner or a square U, so the 90-degree corners keep the guard's timing."""
    d = direction
    scenes = [lambda zc, cx=cx: corner(d, zc, cam_x=cx) for cx in (-0.4, 0.0, 0.4)] + [lambda zc: hairpin(d, zc)]
    for scene in scenes:
        det = live_detector()
        for zc in np.arange(7.0, 2.4, -0.25):
            r = det.detect(scene(zc))
            assert not (r.found and (det.corridor_debug["hairpin"] or det.corridor_debug["hairpin_hold"])), zc
    for yaw in (-0.1, 0.0, 0.1):
        det = live_detector()
        for k in range(10):
            r = det.detect(straight(cam_x=0.3 * d, yaw=yaw, seed=k))
            assert r.found and not det.corridor_debug["hairpin"] and not det.corridor_debug["hairpin_hold"]


def test_hairpin_rule_is_off_by_default_and_on_for_the_live_car():
    base = LaneDetectorConfig()
    assert (base.corridor_wall_outer_q, base.corridor_uturn_frames) == (0.0, 0)
    assert (base.corridor_wall_tip_q, base.corridor_wall_lead, base.corridor_uturn_settle) == (0.0, 0.0, 0.0)
    det = live_detector()
    assert det.config.corridor_wall_outer_q > 0.0 and det.config.corridor_uturn_frames > 0
    # off: a committed turn is never held
    plain = CVLaneDetector(LaneDetectorConfig(track_theme="light"))
    assert _hold(plain, [(0.9, 1, 0.0, 0.6), (0.2, 0, 0.0, 0.6)]) == [0.9, 0.2]
