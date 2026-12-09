"""Regression tests from the pre-submission audit: live-mode safety, clean shutdown and
robustness of the detector / video writer on degenerate input."""

import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import main
from src.actuators.actuators import (CENTER, DEFAULT_MAX_THROTTLE, DEFAULT_MIN_THROTTLE, THROTTLE_STOP,
                                     MockActuator, RCActuator, RCConfig, build_packet, command_to_bytes)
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


def test_cli_throttle_defaults_overcome_stiction_and_match_rc_config():
    args = main.build_parser().parse_args(["live"])
    assert (args.min_throttle, args.max_throttle) == (DEFAULT_MIN_THROTTLE, DEFAULT_MAX_THROTTLE)
    assert (RCConfig().min_throttle, RCConfig().max_throttle) == (DEFAULT_MIN_THROTTLE, DEFAULT_MAX_THROTTLE)
    # above the starter code's barely-moving "gentle forward" 0x8A, well below full 0xFF
    assert 0x8A < DEFAULT_MIN_THROTTLE <= DEFAULT_MAX_THROTTLE < 0xFF


# ------------------------------------------------------------------ throttle: deadzone (min_throttle)
@pytest.mark.parametrize("text, expected", [("0x90", 0x90), ("0x80", 0x80), ("0xFF", 0xFF), ("144", 0x90)])
def test_cli_min_throttle_accepts_bytes_from_stop_to_full(text, expected):
    args = main.build_parser().parse_args(["live", "--min-throttle", text, "--max-throttle", "0xFF"])
    assert args.min_throttle == expected


@pytest.mark.parametrize("text", ["90", "0x7F", "8E", "0x100", "-1"])
def test_cli_min_throttle_rejects_reverse_and_garbage(text, capsys):
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["live", "--min-throttle", text])
    assert "min-throttle" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [0x70, 90, 0x7F, 0x100, -1])
def test_rc_config_rejects_min_throttle_bytes_that_mean_reverse_or_overflow(bad):
    with pytest.raises(ValueError):
        RCConfig(min_throttle=bad, max_throttle=0xFF)


def test_rc_config_rejects_min_throttle_above_max_throttle():
    with pytest.raises(ValueError, match="min_throttle"):
        RCConfig(min_throttle=0xA0, max_throttle=0x98)
    RCConfig(min_throttle=0x98, max_throttle=0x98)  # equal is fine: constant throttle while moving


def test_cli_live_refuses_min_above_max_before_touching_the_car(monkeypatch, capsys):
    def no_car(*a, **k):
        raise AssertionError("must not connect")

    monkeypatch.setattr(main, "LiveStreamVideoSource", no_car)
    monkeypatch.setattr(main, "RCActuator", no_car)
    assert main.main(["live", "--dry-run", "--min-throttle", "0xA0", "--max-throttle", "0x98"]) == 1
    assert "min_throttle" in capsys.readouterr().err


@pytest.mark.parametrize("speed", [0.0, -5.0, -100.0])
def test_speed_zero_or_below_is_always_stop(speed):
    cfg = RCConfig(min_throttle=0x90, max_throttle=0xA8)
    for wheel in (-100, 0, 100):
        assert command_to_bytes(ControlCommand(wheel, speed), cfg)[1] == THROTTLE_STOP


def test_positive_speed_maps_linearly_into_min_max_range():
    cfg = RCConfig(min_throttle=0x90, max_throttle=0xA8)
    throttle = lambda speed: command_to_bytes(ControlCommand(0, speed), cfg)[1]  # noqa: E731
    assert throttle(0.01) == 0x90               # the slightest Speed > 0 already overcomes stiction
    assert throttle(50) == 0x9C                 # halfway: 0x90 + 0.5 * 0x18
    assert throttle(100) == 0xA8
    assert throttle(500) == 0xA8                # clamped
    # the PID's curve speed (37 %) is above the starter's barely-moving 0x8A, and the mapping is monotonic
    assert throttle(37) > 0x8A
    values = [throttle(s) for s in range(1, 101)]
    assert values == sorted(values) and min(values) >= 0x90 and max(values) <= 0xA8


def test_min_equal_to_stop_keeps_the_old_linear_mapping():
    cfg = RCConfig(min_throttle=THROTTLE_STOP, max_throttle=0x96)
    assert [command_to_bytes(ControlCommand(0, s), cfg)[1] for s in (0, 50, 100)] == [0x80, 0x8B, 0x96]


def test_deadzone_mapping_is_clamped_even_if_the_config_is_changed_later():
    cfg = RCConfig()
    cfg.min_throttle = 0x10  # bypasses validation: still never reverse
    assert command_to_bytes(ControlCommand(0, 1), cfg)[1] >= THROTTLE_STOP
    cfg.min_throttle, cfg.max_throttle = 0xC0, 0xA0  # min > max: min is capped at max
    assert command_to_bytes(ControlCommand(0, 1), cfg)[1] == 0xA0
    cfg.min_throttle, cfg.max_throttle = 0x1FF, 0x1FF
    assert command_to_bytes(ControlCommand(0, 100), cfg)[1] == 0xFF


# ------------------------------------------------------------------ throttle: runtime updates (GUI sliders)
def test_set_throttle_range_updates_the_mapping_and_the_current_packet():
    rc, sent = _recording_actuator(timeout_s=5.0)
    try:
        rc.send_command(ControlCommand(0, 100))
        assert rc.throttle_range == (DEFAULT_MIN_THROTTLE, DEFAULT_MAX_THROTTLE)
        assert rc.set_throttle_range(max_throttle=0xB0) == (DEFAULT_MIN_THROTTLE, 0xB0)
        assert rc.set_throttle_range(min_throttle=0x94) == (0x94, 0xB0)
        assert rc._packet == build_packet(CENTER, 0xB0)  # the heartbeat repeats the re-mapped command
        time.sleep(0.05)
        assert sent[-1][10] == 0xB0
        rc.send_command(ControlCommand(0, 1))
        assert rc._packet[10] == 0x94
    finally:
        rc.stop()
    assert sent[-1] == STOP


@pytest.mark.parametrize("change", [dict(min_throttle=0x7F), dict(max_throttle=0x100),
                                    dict(min_throttle=0xB0, max_throttle=0xA0), dict(max_throttle=0x8F)])
def test_set_throttle_range_rejects_bad_values_and_changes_nothing(change):
    rc = RCActuator(RCConfig(dry_run=True))
    try:
        rc.send_command(ControlCommand(0, 100))
        before = rc._packet
        with pytest.raises(ValueError):
            rc.set_throttle_range(**change)  # max 0x8F would be below the default min
        assert rc.throttle_range == (DEFAULT_MIN_THROTTLE, DEFAULT_MAX_THROTTLE) and rc._packet == before
    finally:
        rc.stop()


def test_set_throttle_range_does_not_feed_the_dead_man_switch():
    """Moving a slider is not a new command: stale commands must still stop the car."""
    rc, sent = _recording_actuator(timeout_s=0.1)
    try:
        rc.send_command(ControlCommand(0, 100))
        deadline = time.monotonic() + 0.4
        while time.monotonic() < deadline:
            rc.set_throttle_range(max_throttle=0xA0 if len(sent) % 2 else 0xB0)
            time.sleep(0.01)
        assert rc.watchdog_stops > 0 and sent[-1] == STOP
    finally:
        rc.stop()


def test_set_throttle_range_is_thread_safe():
    rc = RCActuator(RCConfig(dry_run=True, heartbeat_hz=200.0, command_timeout_s=5.0))
    errors = []

    def slider():
        try:
            for i in range(300):
                rc.set_throttle_range(min_throttle=0x88 + i % 8, max_throttle=0xA0 + i % 16)
        except Exception as exc:  # pragma: no cover - would be the bug
            errors.append(exc)

    threads = [threading.Thread(target=slider) for _ in range(3)]
    try:
        for t in threads:
            t.start()
        for i in range(300):
            rc.send_command(ControlCommand(0, i % 101))
            lo, hi = rc.throttle_range
            assert THROTTLE_STOP <= lo <= hi <= 0xFF
            assert rc._packet[10] == THROTTLE_STOP or THROTTLE_STOP < rc._packet[10] <= 0xFF
        for t in threads:
            t.join()
    finally:
        rc.stop()
    assert not errors


def test_set_throttle_range_after_stop_never_restarts_the_car():
    rc = RCActuator(RCConfig(dry_run=True))
    rc.send_command(ControlCommand(0, 100))
    rc.stop()
    rc.set_throttle_range(max_throttle=0xC0)
    assert rc._packet == STOP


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
        return True, np.full((4, 4, 3), min(self.n, 255), np.uint8)  # saturates: no wrap to 0 at 256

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
    monkeypatch.setattr(main, "LiveStreamVideoSource", lambda url, **kw: source)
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
