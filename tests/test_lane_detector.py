"""Unit tests for the OpenCV lane detector (straight, shifted, curved, glare, lost line)."""

import cv2
import numpy as np
import pytest

from src.simulation.fpv_simulator import FPVSimulator
from src.simulation.track import Track
from src.vision.cv_lane_detector import CVLaneDetector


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
