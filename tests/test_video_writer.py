"""Output videos: H.264, capped at 960 px wide, and EXACTLY frame-synced with log.csv."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.io.data_logger import DataLogger
from src.io.video_writer import VideoWriter, ffmpeg_exe, output_size
from src.models.data_models import ControlCommand, FramePacket

needs_ffmpeg = pytest.mark.skipif(ffmpeg_exe() is None, reason="imageio-ffmpeg not installed")
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def probe(path):
    """(decodable frame count, fps, width, height, fourcc) of a video file."""
    cap = cv2.VideoCapture(str(path))
    fps, w, h = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace").lower()
    n = 0
    while cap.grab():
        n += 1
    return n, fps, w, h, fourcc


def frames(n, w, h):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (h, w, 3), np.uint8)
    return [np.roll(base, 7 * i, axis=1) for i in range(n)]  # every frame differs


@pytest.mark.parametrize("size, expected", [
    ((1920, 1080), (960, 540)),   # the real 1080p videos
    ((1280, 720), (960, 540)),
    ((848, 478), (848, 478)),     # white_track.mp4: left as is
    ((640, 360), (640, 360)),     # the simulator
    ((961, 541), (960, 540)),     # odd sizes become even (yuv420p needs that)
    ((641, 361), (640, 360)),
])
def test_output_size_caps_width_keeps_aspect_and_stays_even(size, expected):
    assert output_size(*size) == expected


@needs_ffmpeg
@pytest.mark.parametrize("fps", [25.0, 24.958, 25.021])
def test_h264_writer_keeps_exact_frame_count_and_fps(tmp_path, fps):
    path = tmp_path / "v.mp4"
    writer = VideoWriter(str(path), fps)
    for frame in frames(37, 1920, 1080):
        writer.write(frame)
    writer.release()
    n, got_fps, w, h, fourcc = probe(path)
    assert writer.codec == "h264" and fourcc in ("h264", "avc1")
    assert n == writer.frames == 37
    assert got_fps == pytest.approx(fps, abs=0.001)
    assert (w, h) == (960, 540)


def test_fallback_without_ffmpeg_still_keeps_frames_and_fps(tmp_path, monkeypatch):
    import src.io.video_writer as vw
    monkeypatch.setattr(vw, "_warned", False)  # the warning is shown once per process
    path = tmp_path / "v.mp4"
    writer = VideoWriter(str(path), 24.958, use_ffmpeg=False)
    with pytest.warns(RuntimeWarning, match="imageio-ffmpeg"):
        for frame in frames(12, 848, 478):
            writer.write(frame)
    writer.release()
    n, got_fps, w, h, _ = probe(path)
    assert writer.codec == "mp4v" and n == 12 and (w, h) == (848, 478)
    assert got_fps == pytest.approx(24.958, abs=0.01)


@needs_ffmpeg
def test_data_logger_writes_small_synced_h264_videos(tmp_path):
    out = tmp_path / "run"
    with DataLogger(str(out), fps=25.021) as logger:
        for i, frame in enumerate(frames(30, 1920, 1080)):
            logger.log(FramePacket(image=frame, index=i, timestamp=i / 25.021), ControlCommand(0.0, 50.0), frame)
    rows = list(csv.DictReader(open(out / "log.csv", encoding="utf-8")))
    for name in ("original.mp4", "overlay.mp4"):
        n, fps, w, h, fourcc = probe(out / name)
        assert n == len(rows) == 30
        assert fps == pytest.approx(25.021, abs=0.001)
        assert (w, h) == (960, 540) and fourcc in ("h264", "avc1")


# ------------------------------------------------------------------ the committed outputs
# Only the result folders that belong to the repository. Local runs (outputs/live from the real
# car, outputs/test_sim, ...) are not checked: a live recording follows the WiFi stream's real,
# uneven frame timing, so it can never match a fixed container frame rate exactly.
COMMITTED_OUTPUTS = ("video_1", "video_2", "video_3", "video_4", "sim_playmat", "sim_bean")


def _output_dirs():
    folders = (OUTPUTS / name for name in COMMITTED_OUTPUTS)
    return [d for d in folders if (d / "overlay.mp4").exists() and (d / "log.csv").exists()]


@pytest.mark.parametrize("folder", _output_dirs(), ids=lambda d: d.name)
def test_committed_overlay_videos_are_synced_small_and_web_playable(folder):
    rows = list(csv.DictReader(open(folder / "log.csv", encoding="utf-8")))
    n, fps, w, h, fourcc = probe(folder / "overlay.mp4")
    assert n == len(rows), "overlay.mp4 and log.csv must have one frame per row"
    if len(rows) > 1:  # time = frame / fps in the log
        assert fps == pytest.approx(int(rows[-1]["frame"]) / float(rows[-1]["time"]), abs=0.01)
    assert w <= 960 and fourcc in ("h264", "avc1")
    assert (folder / "overlay.mp4").stat().st_size < 8e6
    if (folder / "original.mp4").exists():  # not committed, but must match when present
        assert probe(folder / "original.mp4")[:2] == (n, fps)
