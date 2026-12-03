"""Unit tests for the CSV <time,frame,wheel,speed> log and video/CSV synchronisation."""

import csv
from pathlib import Path

import cv2
import numpy as np

from src.actuators.actuators import MockActuator
from src.control.pid_controller import PIDController
from src.engine.autonomous_loop import AutonomousLoop
from src.io.data_logger import CSV_HEADER, DataLogger
from src.io.overlay_renderer import OverlayRenderer
from src.io.video_sources import FileVideoSource
from src.models.data_models import ControlCommand, FramePacket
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
