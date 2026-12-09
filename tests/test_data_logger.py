"""Unit tests for the CSV <time,frame,wheel,speed> log and video/CSV synchronisation."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.actuators.actuators import MockActuator
from src.control.pid_controller import PIDController
from src.engine.autonomous_loop import AutonomousLoop
from src.io.data_logger import CSV_HEADER, DataLogger
from src.io.overlay_renderer import OverlayRenderer
from src.io.video_sources import FileVideoSource
from src.models.data_models import ControlCommand, DetectionResult, FramePacket
from src.vision.cv_lane_detector import CVLaneDetector


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    return n


def test_csv_header_and_row_format(out_dir):
    with DataLogger(out_dir, fps=25, save_original=False, save_overlay=False) as logger:
        for i in range(3):
            img = np.zeros((36, 64, 3), np.uint8)
            logger.log(FramePacket(img, i, i / 25), ControlCommand(wheel=-12.34, speed=55.0))
    rows = read_csv(Path(out_dir) / "log.csv")
    assert rows[0] == CSV_HEADER == ["time", "frame", "wheel", "speed"]
    assert rows[1] == ["0.000", "0", "43.8", "55.0"]  # wheel -12.34 (signed) = 43.8 % (50 = straight)
    assert [r[1] for r in rows[1:]] == ["0", "1", "2"]
    assert [r[0] for r in rows[1:]] == ["0.000", "0.040", "0.080"]


def test_videos_and_csv_have_same_number_of_frames(out_dir):
    n = 12
    with DataLogger(out_dir, fps=25) as logger:
        for i in range(n):
            img = np.full((72, 128, 3), i * 10, np.uint8)
            logger.log(FramePacket(img, i, i / 25), ControlCommand(0, 50), overlay=img)
    assert len(read_csv(Path(out_dir) / "log.csv")) - 1 == n
    assert frame_count(Path(out_dir) / "original.mp4") == n
    assert frame_count(Path(out_dir) / "overlay.mp4") == n


def test_written_video_keeps_the_source_fps(out_dir):
    with DataLogger(out_dir, fps=24.8) as logger:
        for i in range(5):
            img = np.zeros((72, 128, 3), np.uint8)
            logger.log(FramePacket(img, i, i / 24.8), ControlCommand(0, 0), overlay=img)
    cap = cv2.VideoCapture(str(Path(out_dir) / "overlay.mp4"))
    assert abs(cap.get(cv2.CAP_PROP_FPS) - 24.8) < 0.1


def test_video_overlay_command_keeps_the_exact_input_fps(road_frame, tmp_path):
    """main.py video-overlay: overlay.mp4 / original.mp4 play at the input's own fps (no speed-up)."""
    from main import main

    src = str(tmp_path / "input.mp4")
    fps = 24.81
    writer = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    for i in range(12):
        writer.write(cv2.resize(road_frame(0.02 * i), (320, 180)))
    writer.release()
    src_fps = cv2.VideoCapture(src).get(cv2.CAP_PROP_FPS)

    out = tmp_path / "out"
    assert main(["video-overlay", "--input", src, "--out", str(out)]) == 0
    for name in ("overlay.mp4", "original.mp4"):
        assert cv2.VideoCapture(str(out / name)).get(cv2.CAP_PROP_FPS) == pytest.approx(src_fps, abs=0.01)
        assert frame_count(out / name) == 12
    assert len(read_csv(out / "log.csv")) == 13


def test_file_pipeline_is_frame_synchronised(out_dir, road_frame, tmp_path):
    """Video file -> loop -> logger: CSV time must equal frame / fps of the source video."""
    src = str(tmp_path / "input.mp4")
    writer = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (320, 180))
    for i in range(10):
        writer.write(cv2.resize(road_frame(0.02 * i), (320, 180)))
    writer.release()

    source = FileVideoSource(src)
    logger = DataLogger(out_dir, fps=source.get_fps())
    AutonomousLoop(source, CVLaneDetector(), PIDController(), MockActuator(),
                   OverlayRenderer(), logger).run()
    rows = read_csv(Path(out_dir) / "log.csv")[1:]
    assert len(rows) == 10
    for t, frame, wheel, speed in rows:
        assert abs(float(t) - int(frame) / 20.0) < 1e-3
        assert 0 <= float(wheel) <= 100 and 0 <= float(speed) <= 100
    assert frame_count(Path(out_dir) / "overlay.mp4") == 10


def test_hud_numbers_refresh_slowly_but_lane_lost_shows_at_once():
    """Display only: the HUD averages a short window and updates every N frames."""
    renderer = OverlayRenderer(hud_refresh_frames=5)
    frame = np.zeros((90, 160, 3), np.uint8)
    seen = DetectionResult(found=True, confidence=1.0)
    shown = []
    for wheel_pct in (50, 60, 70, 80, 90, 100):
        renderer.render(frame, seen, ControlCommand.from_wheel_percent(wheel_pct, 40))
        shown.append(renderer.hud_values[0])
    assert shown[:5] == [50.0] * 5                 # held for 5 frames
    assert shown[5] == pytest.approx(80.0)         # then the mean of the last 5 (60..100)
    lost = renderer.render(frame, DetectionResult.lost(), ControlCommand(0, 0))
    normal = renderer.render(frame, seen, ControlCommand(0, 0))
    assert not np.array_equal(lost, normal)        # "LANE LOST" text drawn immediately


def test_hud_smoothing_does_not_touch_the_logged_commands(out_dir):
    """log.csv keeps the exact per-frame command even though the HUD is smoothed."""
    renderer = OverlayRenderer(hud_refresh_frames=5)
    wheels = [10.0, 90.0, 30.0, 70.0]
    with DataLogger(out_dir, fps=25, save_original=False, save_overlay=False) as logger:
        for i, w in enumerate(wheels):
            cmd = ControlCommand.from_wheel_percent(w, 50)
            overlay = renderer.render(np.zeros((90, 160, 3), np.uint8), DetectionResult(found=True), cmd)
            logger.log(FramePacket(overlay, i, i / 25), cmd, overlay)
    rows = read_csv(Path(out_dir) / "log.csv")[1:]
    assert [float(r[2]) for r in rows] == wheels



def test_steering_arrow_is_smoothed_but_not_the_command():
    """The arrow angle follows an EMA of the wheel; the command object is never changed."""
    renderer = OverlayRenderer(arrow_smoothing_alpha=0.2)
    frame = np.zeros((90, 160, 3), np.uint8)
    seen = DetectionResult(found=True, confidence=1.0)
    renderer.render(frame, seen, ControlCommand(wheel=0.0, speed=40))
    assert renderer.arrow_wheel == 0.0
    cmd = ControlCommand(wheel=100.0, speed=40)
    renderer.render(frame, seen, cmd)
    assert renderer.arrow_wheel == pytest.approx(20.0)   # glides 20 % of the way
    renderer.render(frame, seen, cmd)
    assert renderer.arrow_wheel == pytest.approx(36.0)
    assert cmd.wheel == 100.0
