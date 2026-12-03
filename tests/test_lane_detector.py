"""Unit tests for the OpenCV lane detector (straight, shifted, curved, glare, lost line)."""

import cv2
import numpy as np
import pytest

from src.simulation.fpv_simulator import FPVSimulator
from src.simulation.track import Track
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


_NO_CLAMP = LaneDetectorConfig(draw_max_step_fraction=1.0)


def _bottom_x(result):
    return result.center_points[-1][0]


def test_drawn_line_is_smoothed_but_offset_is_not(road_frame):
    """A small, real move: the yellow line glides (alpha); the steering offset reacts at once."""
    det = CVLaneDetector(_NO_CLAMP)  # look at the EMA alone, without the per-frame step cap
    first = det.detect(road_frame(0.0))
    moved_frame = road_frame(0.1)
    smoothed = det.detect(moved_frame)
    fresh = CVLaneDetector(_NO_CLAMP).detect(moved_frame)
    assert smoothed.offset == pytest.approx(fresh.offset)  # PID input not smoothed
    moved = (_bottom_x(smoothed) - _bottom_x(first)) / (_bottom_x(fresh) - _bottom_x(first))
    assert moved == pytest.approx(det.config.draw_smoothing_alpha, abs=0.05)


def test_single_frame_jump_of_the_drawn_line_is_damped(road_frame):
    """One far-off frame barely moves the line; if the jump persists, the line follows it."""
    det = CVLaneDetector(_NO_CLAMP)
    cfg = det.config
    first = det.detect(road_frame(-0.3))
    target = _bottom_x(CVLaneDetector().detect(road_frame(0.3)))
    one = det.detect(road_frame(0.3))
    step1 = (_bottom_x(one) - _bottom_x(first)) / (target - _bottom_x(first))
    assert step1 == pytest.approx(cfg.draw_smoothing_alpha * cfg.draw_outlier_damping, abs=0.03)
    two = det.detect(road_frame(0.3))
    step2 = (_bottom_x(two) - _bottom_x(one)) / (target - _bottom_x(one))
    assert step2 == pytest.approx(cfg.draw_smoothing_alpha, abs=0.05)


def test_drawn_line_smoothing_resets_after_lane_lost(road_frame):
    det = CVLaneDetector()
    det.detect(road_frame(-0.3))
    blank = np.zeros((360, 640, 3), np.uint8)
    for _ in range(det.config.draw_reset_after_lost + 1):
        assert not det.detect(blank).found
    right = road_frame(0.3)
    assert det.detect(right).center_points == CVLaneDetector().detect(right).center_points


def test_drawn_points_move_at_most_the_step_cap_per_frame(road_frame):
    """A sudden far-away detection cannot snap the yellow line; the PID offset still jumps."""
    det = CVLaneDetector()
    cap_px = det.config.draw_max_step_fraction * 640  # road_frame is 640 px wide
    first = det.detect(road_frame(-0.4))
    jumped = det.detect(road_frame(0.4))
    fresh = CVLaneDetector().detect(road_frame(0.4))
    assert jumped.offset == pytest.approx(fresh.offset)  # steering input untouched
    for (x0, y0), (x1, y1) in zip(first.center_points, jumped.center_points):
        assert abs(x1 - x0) <= cap_px + 1 and abs(y1 - y0) <= cap_px + 1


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
