"""Regression tests from the pre-submission audit: live-mode safety, clean shutdown and
robustness of the detector / video writer on degenerate input."""

import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import main
from src.actuators.actuators import (CENTER, THROTTLE_STOP, MockActuator, RCActuator, RCConfig,
                                     build_packet, command_to_bytes)
from src.control.pid_controller import PIDController
from src.engine.autonomous_loop import AutonomousLoop
from src.io import video_sources
from src.io.video_sources import LiveStreamVideoSource
from src.io.video_writer import VideoWriter, ffmpeg_exe
from src.models.data_models import ControlCommand, FramePacket
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig
from tests.test_track_theme import make_light_frame

STOP = build_packet(CENTER, THROTTLE_STOP)
WHITE_TRACK = Path(__file__).resolve().parents[1] / "videos" / "white_track.mp4"


# ------------------------------------------------------------------ throttle: never reverse
@pytest.mark.parametrize("bad", [0x70, 90, 0x7F, 0x100, -1])
def test_rc_config_rejects_throttle_bytes_that_mean_reverse_or_overflow(bad):
    with pytest.raises(ValueError):
        RCConfig(max_throttle=bad)


def test_throttle_is_clamped_even_if_the_config_is_changed_later():
    cfg = RCConfig()
    cfg.max_throttle = 0x5A  # bypasses the check in __post_init__
    for speed in (0, 50, 100):
        assert command_to_bytes(ControlCommand(0, speed), cfg)[1] == THROTTLE_STOP
    cfg.max_throttle = 0x1FF
    assert command_to_bytes(ControlCommand(0, 100), cfg)[1] == 0xFF


@pytest.mark.parametrize("text, expected", [("0x8C", 0x8C), ("0x80", 0x80), ("0xff", 0xFF), ("140", 0x8C)])
def test_cli_max_throttle_accepts_bytes_from_stop_to_full(text, expected):
    args = main.build_parser().parse_args(["live", "--max-throttle", text])
    assert args.max_throttle == expected


@pytest.mark.parametrize("text", ["90", "0x70", "8C", "0x100", "-1"])
def test_cli_max_throttle_rejects_reverse_and_garbage(text, capsys):
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["live", "--max-throttle", text])
    assert "max-throttle" in capsys.readouterr().err


def test_cli_max_throttle_default_is_gentle():
    assert main.build_parser().parse_args(["live"]).max_throttle == 0x8C


# ------------------------------------------------------------------ dead-man switch
def _recording_actuator(timeout_s=0.1):
    rc = RCActuator(RCConfig(dry_run=True, heartbeat_hz=200.0, command_timeout_s=timeout_s))
    sent = []
    real_send = rc._send

    def record(packet):
        sent.append(packet)
        real_send(packet)

    rc._send = record
    return rc, sent


def test_heartbeat_sends_stop_when_commands_stop_arriving():
    """A frozen video stream must not leave the car driving on its last command."""
    rc, sent = _recording_actuator(timeout_s=0.1)
    try:
        drive = build_packet(*command_to_bytes(ControlCommand(30, 100), rc.config))
        rc.send_command(ControlCommand(30, 100))
        time.sleep(0.05)
        assert drive in sent[-3:]               # fresh command: the heartbeat repeats it
        time.sleep(0.3)                         # no new command for 3x the timeout
        assert rc.watchdog_stops > 0
        assert sent[-5:] == [STOP] * 5          # the car is told to stop + center
        rc.send_command(ControlCommand(30, 100))  # the stream recovers: driving resumes
        time.sleep(0.03)
        assert sent[-1] == drive
    finally:
        rc.stop()


def test_heartbeat_keeps_driving_while_commands_flow():
    rc, sent = _recording_actuator(timeout_s=0.1)
    try:
        for _ in range(15):  # 25 fps for 0.6 s
            rc.send_command(ControlCommand(0, 80))
            time.sleep(0.04)
        assert rc.watchdog_stops == 0 and STOP not in sent
    finally:
        rc.stop()
    assert sent[-1] == STOP


# ------------------------------------------------------------------ live video source
class _FakeCapture:
    """Stands in for cv2.VideoCapture on an RTSP stream: frames numbered 1, 2, 3, ..."""

    def __init__(self, *_args, block: threading.Event = None):
        self.block = block
        self.n = 0
        self.released = False
        self.reading = threading.Event()

    def set(self, *_args):
        return True

    def isOpened(self):
        return True

    def get(self, _prop):
        return 25.0

    def read(self):
        if self.released:
            raise AssertionError("read() after release()")
        self.reading.set()
        if self.block is not None:
            self.block.wait()
        time.sleep(0.002)
        self.n += 1
        return True, np.full((4, 4, 3), self.n % 256, np.uint8)

    def release(self):
        self.released = True


def test_live_source_always_returns_the_newest_frame(monkeypatch):
    caps = []
    monkeypatch.setattr(video_sources.cv2, "VideoCapture", lambda *a: caps.append(_FakeCapture()) or caps[-1])
    source = LiveStreamVideoSource("rtsp://fake")
    try:
        time.sleep(0.2)                       # the stream produced many frames meanwhile
        packet = source.read_frame()
        assert packet.index == 0
        assert int(packet.image[0, 0, 0]) > 10  # the latest frame, not frame 1 of a queue
        assert source.read_frame().index == 1  # the next call waits for a NEW frame
    finally:
        source.release()
    time.sleep(0.05)
    assert caps[0].released


def test_live_source_release_never_frees_the_capture_during_a_blocked_read(monkeypatch):
    block = threading.Event()
    cap = _FakeCapture(block=block)
    monkeypatch.setattr(video_sources.cv2, "VideoCapture", lambda *a: cap)
    source = LiveStreamVideoSource("rtsp://fake", timeout_s=0.1)
    assert cap.reading.wait(1.0)
    assert source.read_frame() is None        # stalled stream -> the loop ends (and stops the car)
    started = time.monotonic()
    source.release()                          # read() is still stuck inside the stream
    assert time.monotonic() - started < 2.0 and not cap.released
    block.set()                               # read() returns: the reader thread releases it
    source._thread.join(1.0)
    assert cap.released


# ------------------------------------------------------------------ loop shutdown
class _Frames:
    def __init__(self, n=3):
        self.n, self.i, self.released = n, 0, False

    def read_frame(self):
        if self.i >= self.n:
            return None
        self.i += 1
        return FramePacket(np.zeros((36, 64, 3), np.uint8), self.i - 1, self.i / 25)

    def get_fps(self):
        return 25.0

    def is_active(self):
        return self.i < self.n

    def release(self):
        self.released = True


def test_loop_cleanup_runs_every_step_even_if_the_logger_fails():
    class BrokenLogger:
        def log(self, *a):
            pass

        def close(self):
            raise RuntimeError("encoder died")

    source, actuator = _Frames(), MockActuator()
    loop = AutonomousLoop(source, CVLaneDetector(), PIDController(), actuator, logger=BrokenLogger())
    with pytest.raises(RuntimeError, match="encoder died"):
        loop.run()
    assert actuator.stopped and source.released


def test_loop_stops_the_car_on_ctrl_c():
    class CtrlC(CVLaneDetector):
        def detect(self, frame):
            raise KeyboardInterrupt

    source, actuator = _Frames(), MockActuator()
    with pytest.raises(KeyboardInterrupt):
        AutonomousLoop(source, CtrlC(), PIDController(), actuator).run()
    assert actuator.stopped and actuator.last == ControlCommand.stop() and source.released


def test_cmd_live_stops_the_car_if_setup_fails_after_connecting(monkeypatch, tmp_path):
    made = {}

    class FakeRC:
        def __init__(self, config):
            self.config, self.stopped = config, False
            made["rc"] = self

        def stop(self):
            self.stopped = True

    def broken_logger(*a, **k):
        raise PermissionError("output folder is read-only")

    source = _Frames()
    monkeypatch.setattr(main, "LiveStreamVideoSource", lambda url: source)
    monkeypatch.setattr(main, "RCActuator", FakeRC)
    monkeypatch.setattr(main, "DataLogger", broken_logger)
    args = main.build_parser().parse_args(["live", "--dry-run", "--headless", "--out", str(tmp_path)])
    with pytest.raises(PermissionError):
        main.cmd_live(args)
    assert made["rc"].stopped and source.released


@pytest.mark.skipif(not WHITE_TRACK.exists(), reason="videos/white_track.mp4 not present")
def test_live_mode_end_to_end_dry_run_on_a_video_file(tmp_path, capsys):
    """The whole live path (stream reader, detector, PID, UDP packets) without a car."""
    code = main.main(["live", "--url", str(WHITE_TRACK), "--dry-run", "--headless", "--max-frames", "30",
                      "--track-theme", "light", "--out", str(tmp_path / "live")])
    out = capsys.readouterr().out
    assert code == 0 and "frames processed : 30" in out
    rows = (tmp_path / "live" / "log.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 31


@pytest.mark.parametrize("argv", [
    ["video-overlay", "--input", "videos/white_track.mp4", "--vision-config", "typo.json"],
    ["video-overlay", "--input", "videos/white_track.mp4", "--pid", "typo.json"],
    ["simulate", "--duration", "1", "--pid", "typo.json"],
])
def test_a_bad_config_path_never_truncates_an_existing_log(argv, tmp_path):
    out = tmp_path / "video_1"
    out.mkdir()
    (out / "log.csv").write_text("time,frame,wheel,speed\n0.000,0,50.0,40.0\n", encoding="utf-8")
    assert main.main([*argv, "--out", str(out)]) == 1
    assert (out / "log.csv").read_text(encoding="utf-8").endswith("0.000,0,50.0,40.0\n")


# ------------------------------------------------------------------ detector edge cases
@pytest.mark.parametrize("shape", [(1, 1, 3), (1, 640, 3), (2, 2, 3), (3, 5, 3)])
def test_detector_survives_degenerate_frames(shape):
    for theme in ("dark", "light", "auto"):
        assert not CVLaneDetector(LaneDetectorConfig(track_theme=theme)).detect(np.zeros(shape, np.uint8)).found


@pytest.mark.parametrize("roi_top", [0.99, 1.0, 1.2])
def test_detector_survives_an_roi_at_the_bottom_edge(roi_top, road_frame):
    assert not CVLaneDetector(LaneDetectorConfig(roi_top=roi_top)).detect(road_frame(0.0)).found


def test_auto_ignores_off_mat_frames_before_the_car_is_on_the_track(road_frame):
    """Car still in a hand: a white wall (30 % white, no navy) must not lock the light theme."""
    wall = make_light_frame(0.0, mat_rows=0.12, dashes=False)  # ~27 % white in the ROI, no navy
    det = CVLaneDetector(LaneDetectorConfig(track_theme="auto", auto_theme_frames=5))
    for _ in range(10):
        det.detect(wall)
        det.detect(np.zeros((360, 640, 3), np.uint8))
    assert not det.theme_locked and det.theme == "dark"
    for _ in range(5):
        det.detect(road_frame(0.0))
    assert det.theme == "dark" and det.theme_locked
    assert "auto: 5/5" in det.theme_summary() and "20 off-mat frames ignored" in det.theme_summary()


def test_auto_still_locks_light_after_off_mat_frames():
    det = CVLaneDetector(LaneDetectorConfig(track_theme="auto", auto_theme_frames=5))
    for _ in range(8):
        det.detect(np.zeros((360, 640, 3), np.uint8))
    for _ in range(5):
        det.detect(make_light_frame(0.0))
    assert det.theme == "light" and det.theme_locked


# ------------------------------------------------------------------ video writer
needs_ffmpeg = pytest.mark.skipif(ffmpeg_exe() is None, reason="imageio-ffmpeg not installed")


@needs_ffmpeg
def test_ffmpeg_does_not_receive_the_consoles_ctrl_c(tmp_path, monkeypatch):
    import src.io.video_writer as vw
    seen = {}
    real_popen = subprocess.Popen

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(vw.subprocess, "Popen", spy)
    writer = VideoWriter(str(tmp_path / "v.mp4"), 25)
    writer.write(np.zeros((32, 32, 3), np.uint8))
    writer.release()
    if hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        assert seen.get("creationflags", 0) & subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert seen.get("start_new_session") is True


@needs_ffmpeg
def test_writer_release_reaps_a_dead_ffmpeg_and_closes_its_pipes(tmp_path):
    writer = VideoWriter(str(tmp_path / "v.mp4"), 25)
    writer.write(np.zeros((32, 32, 3), np.uint8))
    proc = writer._proc
    proc.kill()
    proc.wait()
    with pytest.raises(OSError):
        for _ in range(200):
            writer.write(np.zeros((32, 32, 3), np.uint8))
    with pytest.raises(OSError, match="ffmpeg failed"):
        writer.release()
    assert writer._proc is None and proc.stdin.closed and proc.stderr.closed
    writer.release()  # a second release is a no-op
