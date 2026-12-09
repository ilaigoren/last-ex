"""Unit tests for the OpenCV lane detector (straight, shifted, curved, glare, lost line)."""

import cv2
import numpy as np
import pytest

from src.simulation.fpv_simulator import FPVSimulator
from src.simulation.track import ROAD_HSV, SAND_HSV, Track, hsv_to_bgr
from src.vision.calibrator import config_from_sliders, sliders_from_config
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig


def test_centered_road_gives_small_offset(road_frame):
    result = CVLaneDetector().detect(road_frame(0.0))
    assert result.found
    assert abs(result.offset) < 0.1
    assert abs(result.lookahead_offset) < 0.1
    assert result.confidence > 0.5


@pytest.mark.parametrize("shift", [-0.4, 0.4])
def test_offset_sign_follows_road_position(road_frame, shift):
    result = CVLaneDetector().detect(road_frame(shift))
    assert result.found
    assert np.sign(result.offset) == np.sign(shift)


def test_offset_grows_with_shift(road_frame):
    small = CVLaneDetector().detect(road_frame(0.15)).offset
    large = CVLaneDetector().detect(road_frame(0.45)).offset
    assert large > small > 0


def test_center_points_are_in_original_frame_coordinates(road_frame):
    frame = road_frame(0.0, width=1920, height=1080)
    result = CVLaneDetector().detect(frame)
    assert result.found
    xs = [p[0] for p in result.center_points]
    ys = [p[1] for p in result.center_points]
    assert 0 <= min(xs) and max(xs) < 1920
    assert result.roi_top <= min(ys) and max(ys) < 1080


def test_lost_line_on_frame_without_road():
    frame = np.full((360, 640, 3), (120, 170, 205), np.uint8)  # just wooden floor
    result = CVLaneDetector().detect(frame)
    assert not result.found
    assert result.confidence == 0.0


def test_black_frame_is_not_a_road():
    result = CVLaneDetector().detect(np.zeros((360, 640, 3), np.uint8))
    assert not result.found


def test_glare_on_the_road_does_not_break_detection(road_frame):
    frame = road_frame(0.0)
    cv2.ellipse(frame, (300, 300), (60, 25), 0, 0, 360, (250, 250, 250), -1)  # bright glare spot
    result = CVLaneDetector().detect(frame)
    assert result.found
    assert abs(result.offset) < 0.2


def test_curve_is_seen_ahead():
    """On a left-hand curve the far point must lie left of the near point."""
    sim = FPVSimulator(Track.oval())  # oval is driven counter-clockwise = left turns
    track = sim.track
    i = int(len(track.points) * 0.08)  # place the car in the curve, facing along the track
    sim.state.x, sim.state.y = track.points[i]
    sim.state.yaw = float(np.arctan2(track.tangents[i][1], track.tangents[i][0]))
    result = CVLaneDetector().detect(sim.render())
    assert result.found
    assert result.heading < 0


def test_detector_runs_fast_enough(road_frame):
    import time
    det, frame = CVLaneDetector(), road_frame(0.1, 1920, 1080)
    det.detect(frame)
    t = time.perf_counter()
    for _ in range(20):
        det.detect(frame)
    per_frame_ms = (time.perf_counter() - t) / 20 * 1000
    assert per_frame_ms < 40  # one frame period at 25 fps


def test_drawn_center_line_bends_with_a_curve():
    """The yellow overlay line follows the curve instead of being one straight segment."""
    sim = FPVSimulator(Track.oval())
    track = sim.track
    i = int(len(track.points) * 0.08)
    sim.state.x, sim.state.y = track.points[i]
    sim.state.yaw = float(np.arctan2(track.tangents[i][1], track.tangents[i][0]))
    pts = np.array(CVLaneDetector().detect(sim.render()).center_points, float)
    line = np.polyfit(pts[:, 1], pts[:, 0], 1)
    assert np.abs(np.polyval(line, pts[:, 1]) - pts[:, 0]).max() > 2.0  # pixels off a straight line


def test_vision_config_save_and_load(tmp_path):
    cfg = LaneDetectorConfig(asphalt_lower=(90, 20, 5), roi_top=0.6)
    path = str(tmp_path / "vision.json")
    cfg.save(path)
    assert LaneDetectorConfig.load(path) == cfg
    assert LaneDetectorConfig.load(None) == LaneDetectorConfig()


def test_calibration_sliders_round_trip():
    cfg = LaneDetectorConfig()
    assert config_from_sliders(cfg, sliders_from_config(cfg)) == cfg
    new = config_from_sliders(cfg, (100, 30, 15, 130, 200, 110, 60))
    assert new.asphalt_lower == (100, 30, 15) and new.asphalt_upper == (130, 200, 110)
    assert new.roi_top == 0.6


def _bottom_x(result):
    return result.center_points[-1][0]


def test_drawn_line_is_smoothed_but_offset_is_not(road_frame):
    """A small, real move: the yellow line glides (steady alpha); the steering offset reacts at once."""
    det = CVLaneDetector()
    first = det.detect(road_frame(0.0, 1920, 1080))  # full HD: pixel rounding stays small
    moved_frame = road_frame(0.02, 1920, 1080)
    smoothed = det.detect(moved_frame)
    fresh = CVLaneDetector().detect(moved_frame)
    assert smoothed.offset == pytest.approx(fresh.offset)  # PID input not smoothed
    moved = (_bottom_x(smoothed) - _bottom_x(first)) / (_bottom_x(fresh) - _bottom_x(first))
    assert moved == pytest.approx(det.config.draw_smoothing_alpha, abs=0.05)


def test_drawn_line_keeps_up_with_a_fast_real_move(road_frame):
    """A bigger move (a turn) gets a larger EMA weight, so the line does not lag behind."""
    det = CVLaneDetector()
    first = det.detect(road_frame(0.0))
    moved_frame = road_frame(0.2)
    smoothed = det.detect(moved_frame)
    fresh = CVLaneDetector().detect(moved_frame)
    moved = (_bottom_x(smoothed) - _bottom_x(first)) / (_bottom_x(fresh) - _bottom_x(first))
    assert moved > det.config.draw_smoothing_alpha + 0.2


def test_single_frame_jump_of_the_drawn_line_is_damped(road_frame):
    """One far-off frame barely moves the line; if the jump persists, the line follows it fast."""
    det = CVLaneDetector()
    cfg = det.config
    first = det.detect(road_frame(-0.3))
    target = _bottom_x(CVLaneDetector().detect(road_frame(0.3)))
    one = det.detect(road_frame(0.3))
    step1 = (_bottom_x(one) - _bottom_x(first)) / (target - _bottom_x(first))
    assert step1 == pytest.approx(cfg.draw_smoothing_alpha * cfg.draw_outlier_damping, abs=0.03)
    two = det.detect(road_frame(0.3))
    step2 = (_bottom_x(two) - _bottom_x(one)) / (target - _bottom_x(one))
    assert step2 == pytest.approx(cfg.draw_fast_alpha, abs=0.05)


def test_drawn_line_smoothing_resets_after_lane_lost(road_frame):
    det = CVLaneDetector()
    det.detect(road_frame(-0.3))
    blank = np.zeros((360, 640, 3), np.uint8)
    for _ in range(det.config.draw_reset_after_lost + 1):
        assert not det.detect(blank).found
    right = road_frame(0.3)
    assert det.detect(right).center_points == CVLaneDetector().detect(right).center_points


def test_drawn_line_is_held_for_a_few_lost_frames(road_frame):
    """A one-frame dropout keeps the last yellow line, but the frame is still reported lost."""
    det = CVLaneDetector()
    seen = det.detect(road_frame(0.0))
    blank = np.zeros((360, 640, 3), np.uint8)
    for _ in range(det.config.draw_hold_frames):
        held = det.detect(blank)
        assert not held.found and held.offset == 0.0 and held.lookahead_offset == 0.0
        assert held.center_points == seen.center_points
    if det.config.draw_hold_frames >= det.config.draw_reset_after_lost:
        assert det.detect(blank).center_points == ()  # then it disappears


# ------------------------------------------------------------ dashed center line
NAVY = hsv_to_bgr(ROAD_HSV)
SAND = hsv_to_bgr(SAND_HSV)
DASH = (235, 235, 235)


def _blank(width=640, height=360):
    img = np.full((height, width, 3), SAND, np.uint8)
    img[: int(height * 0.48)] = (200, 215, 225)  # wall
    return img


def test_line_rides_on_the_dashes_not_the_asphalt_middle():
    """Dashes off the asphalt middle (e.g. a wider shoulder on one side): the line follows the dashes."""
    img = _blank()
    cv2.rectangle(img, (180, 200), (460, 359), NAVY, -1)  # asphalt middle at x = 320
    dash_x = 360
    for y in range(205, 360, 30):
        cv2.rectangle(img, (dash_x - 3, y), (dash_x + 3, y + 14), DASH, -1)
    result = CVLaneDetector().detect(img)
    assert result.found
    xs = np.array([p[0] for p in result.center_points])
    assert np.abs(xs - dash_x).max() < 8  # on the dashes everywhere, gaps included
    assert result.offset == pytest.approx((dash_x - 320) / 320, abs=0.03)


def test_line_follows_dashes_into_a_road_running_sideways():
    """The road turns and runs across the image: the line follows the dash row to the side."""
    img = _blank()
    cv2.rectangle(img, (260, 280), (380, 359), NAVY, -1)  # road coming toward the car
    cv2.rectangle(img, (260, 228), (639, 292), NAVY, -1)  # ...turning right, across the image
    for y in range(290, 360, 30):
        cv2.rectangle(img, (315, y), (325, y + 18), DASH, -1)
    dash_row = 260
    for x in range(330, 630, 50):
        cv2.rectangle(img, (x, dash_row - 3), (x + 26, dash_row + 3), DASH, -1)
    result = CVLaneDetector().detect(img)
    assert result.found
    pts = np.array(result.center_points)
    far, near = pts[0], pts[-1]
    assert near[1] > 330 and abs(near[0] - 320) < 15  # starts on the dashes in front of the car
    assert far[0] > 520                                 # ...and ends far to the right
    assert abs(far[1] - dash_row) < 15                   # on the sideways dash row
    sideways = pts[pts[:, 0] > 420]
    assert len(sideways) and np.abs(sideways[:, 1] - dash_row).max() < 15


def test_dash_mask_ignores_edge_lines_and_glare(road_frame):
    frame = road_frame(0.0)
    cv2.ellipse(frame, (300, 300), (60, 25), 0, 0, 360, (250, 250, 250), -1)
    det = CVLaneDetector()
    mask, _ = det.dash_mask(frame)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    for i in range(1, labels.max() + 1):  # every accepted blob is a small center dash
        assert stats[i, cv2.CC_STAT_WIDTH] <= 12
        assert abs(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2 - 160) < 10
