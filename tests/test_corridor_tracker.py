"""Light-track corridor tracker (src/vision/corridor_tracker.py and its use in the detector):
thin-line extraction against a dark textured floor, three-line tracking (gap bridging from the
borders, the turn signal from a border running sideways in 90 / 180 degree turns), temporal
smoothing, and the controller / overlay ends of it.

Frames are drawn by a small pinhole camera over a flat floor, with the real car's live camera
preset (main.LIVE_CAMERA: horizon at 55.5 % of the height, lane 2.4 x the depth below it).
"""

import cv2
import numpy as np
import pytest

import main
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.io.overlay_renderer import OverlayRenderer
from src.models.data_models import ControlCommand, DetectionResult
from src.vision.corridor_tracker import SignalFilter, extract_thin_lines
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


class Scene:
    """A white sheet on a dark textured floor; black lines drawn on the ground."""

    def __init__(self, cam_x=0.0, yaw=0.0, sheet=((-6.0, 12.0), (0.3, 40.0)), seed=0):
        self.cam_x, self.yaw = cam_x, yaw
        rng = np.random.default_rng(seed)
        self.img = np.empty((H, W, 3), np.uint8)
        self.img[:] = FLOOR
        noise = rng.integers(-25, 26, (H, W, 1))  # carpet texture
        self.img = np.clip(self.img.astype(int) + noise, 0, 255).astype(np.uint8)
        self.img[: int(HORIZON)] = (160, 165, 170)  # wall
        (x0, x1), (z0, z1) = sheet
        self.polygon([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], SHEET)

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
            cv2.polylines(self.img, [np.round(p).astype(np.int32)], False, INK, thick, cv2.LINE_AA)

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
def test_90_degree_turn_gives_an_early_turn_signal_the_right_way(direction):
    det = live_detector()
    results = run(det, [corner(direction)] * 4)
    r = results[-1]
    assert r.found
    assert direction * r.curvature > 0.35
    # Nearer, the lookahead point (taken along the path) swings into the turn as well.
    near = run(live_detector(), [corner(direction, zc=3.5)] * 4)[-1]
    assert direction * (near.lookahead_offset - near.offset) > 0.1
    # The live controller steers hard into it.
    pid = PIDController(live_pid_config())
    for res in results:
        wheel = pid.compute_controls(res, 0.04).wheel
    assert direction * wheel > 50.0


def test_turn_signal_is_stronger_the_nearer_the_corner():
    far = run(live_detector(), [corner(1, zc=9.0)] * 4)[-1]
    mid = run(live_detector(), [corner(1, zc=7.0)] * 4)[-1]
    near = run(live_detector(), [corner(1, zc=4.0)] * 4)[-1]
    assert near.found and mid.found and far.found
    assert 0.35 <= far.curvature < mid.curvature < near.curvature  # seen early, stronger when near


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
    r = run(live_detector(), [hairpin(direction)] * 4)[-1]
    assert r.found
    assert direction * r.curvature > 0.35


def test_far_edge_of_the_sheet_is_not_a_turn():
    """The sheet ends ahead (floor beyond): a long sideways dark edge, but no lane line."""
    det = live_detector()
    rs = run(det, [straight(sheet=((-6.0, 6.0), (0.3, 7.0)))] * 5)
    assert all(r.found for r in rs)
    assert max(abs(r.curvature) for r in rs) < 0.1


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
    """A turn signal adds steering; the drift term still counts (it is not replaced)."""
    def wheel(offset):
        pid = PIDController(live_pid_config())
        det = DetectionResult(found=True, offset=offset, lookahead_offset=offset, confidence=1.0, curvature=0.4)
        for _ in range(5):
            w = pid.compute_controls(det, 0.04).wheel
        return w
    assert wheel(-0.4) < wheel(0.0) < wheel(0.4)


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
