"""Live latency: immediate UDP dispatch, the ffmpeg pipe video backend (with OpenCV fallback)
and the non-blocking control loop (render / record / GUI in a background thread)."""

import time
from pathlib import Path

import numpy as np
import pytest

import main
import src.io.video_sources as video_sources
from src.actuators.actuators import RCActuator, RCConfig, build_packet
from src.engine.autonomous_loop import AutonomousLoop
from src.io.video_sources import (FFmpegPipeVideoSource, LiveStreamVideoSource, ffmpeg_pipe_command,
                                  open_live_source)
from src.io.video_writer import ffmpeg_exe
from src.models.data_models import ControlCommand, DetectionResult, FramePacket

WHITE_TRACK = Path(__file__).resolve().parents[1] / "videos" / "white_track.mp4"
needs_clip = pytest.mark.skipif(not WHITE_TRACK.exists() or ffmpeg_exe() is None,
                                reason="videos/white_track.mp4 or the bundled ffmpeg missing")


# ------------------------------------------------------------------ UDP: send on change
def _recording(rc):
    sent = []
    real_send = rc._send

    def record(packet):
        sent.append((time.monotonic(), packet))
        real_send(packet)

    rc._send = record
    return sent


def test_a_changed_command_is_sent_at_once_not_on_the_next_heartbeat():
    rc = RCActuator(RCConfig(dry_run=True, heartbeat_hz=1.0, command_timeout_s=5.0))  # heartbeat ~never
    sent = _recording(rc)
    try:
        time.sleep(0.05)
        before = len(sent)
        rc.send_command(ControlCommand(-100, 50))
        assert len(sent) == before + 1                       # sent inside send_command itself
        assert sent[-1][1] == build_packet(*rc.last_bytes)
        rc.send_command(ControlCommand(100, 50))             # steering flips: again at once
        assert len(sent) == before + 2 and rc.immediate_sends == 2
    finally:
        rc.stop()


def test_an_unchanged_command_is_not_resent_every_frame():
    rc = RCActuator(RCConfig(dry_run=True, heartbeat_hz=20.0, command_timeout_s=5.0))
    sent = _recording(rc)
    try:
        start = time.monotonic()
        while time.monotonic() - start < 1.0:                # 100 Hz of the SAME command for 1 s
            rc.send_command(ControlCommand(0, 50))
            time.sleep(0.01)
        packets = [p for t, p in sent if t >= start]
        assert rc.immediate_sends == 1                       # only the first one changed the bytes
        assert 15 <= len(packets) <= 25                      # ~20 Hz keep-alive, not 100 + 20 /s
    finally:
        rc.stop()


def test_keep_alive_repeats_the_command_at_the_heartbeat_rate():
    rc = RCActuator(RCConfig(dry_run=True, heartbeat_hz=20.0, command_timeout_s=5.0))
    sent = _recording(rc)
    try:
        rc.send_command(ControlCommand(30, 60))
        drive = build_packet(*rc.last_bytes)
        time.sleep(0.5)
        times = [t for t, p in sent if p == drive]
        gaps = np.diff(times)
        assert len(times) >= 8 and gaps.max() < 0.1           # never silent for 2 heartbeats
    finally:
        rc.stop()


def test_dead_man_switch_still_stops_and_a_new_command_is_sent_at_once_after_it():
    rc = RCActuator(RCConfig(dry_run=True, heartbeat_hz=200.0, command_timeout_s=0.1))
    sent = _recording(rc)
    try:
        rc.send_command(ControlCommand(0, 60))
        drive = build_packet(*rc.last_bytes)
        time.sleep(0.3)                                      # commands stopped arriving
        assert rc.watchdog_stops > 0 and sent[-1][1] == rc.STOP_PACKET
        n = len(sent)
        rc.send_command(ControlCommand(0, 60))               # same bytes as before the stop...
        assert len(sent) == n + 1 and sent[-1][1] == drive   # ...but the car got STOP: resend now
    finally:
        rc.stop()


# ------------------------------------------------------------------ the ffmpeg pipe backend
def test_ffmpeg_command_turns_every_buffer_off_for_a_live_stream():
    cmd = ffmpeg_pipe_command("ffmpeg", "rtsp://172.16.11.1/live/ch00_1", "udp")
    joined = " ".join(cmd)
    for flag in ("-fflags nobuffer", "-flags low_delay", "-avioflags direct", "-probesize 32",
                 "-analyzeduration 0", "-rtsp_transport udp", "-f rawvideo", "-pix_fmt bgr24",
                 "-fps_mode passthrough"):
        assert flag in joined
    assert cmd[-1] == "pipe:1" and "-re" not in cmd
    assert "-rtsp_transport" not in ffmpeg_pipe_command("ffmpeg", "rtsp://car/live", "auto")  # UDP then TCP
    assert "-avioflags" not in ffmpeg_pipe_command("ffmpeg", "udp://127.0.0.1:5000")  # would cut datagrams
    file_cmd = ffmpeg_pipe_command("ffmpeg", "clip.mp4")
    assert "-re" in file_cmd and "nobuffer" not in file_cmd  # real speed; nobuffer drops probed frames
    with pytest.raises(ValueError):
        ffmpeg_pipe_command("ffmpeg", "rtsp://car/live", "sctp")


@needs_clip
def test_ffmpeg_pipe_reads_frames_newest_first_and_kills_ffmpeg_on_release():
    source = FFmpegPipeVideoSource(str(WHITE_TRACK), measure_fps_s=0)
    try:
        assert source.backend == "ffmpeg" and source.get_fps() == pytest.approx(25.0, abs=0.5)
        packets = [source.read_frame() for _ in range(10)]
        assert all(p is not None for p in packets)
        assert packets[0].image.shape == (478, 848, 3) and packets[0].image.dtype == np.uint8
        assert packets[0].received is not None and [p.index for p in packets] == list(range(10))
        time.sleep(0.3)                                      # the loop was busy: only the newest is kept
        source.read_frame()
        assert source.skipped_frames >= 4 and source.stats()["frame_age_ms"] < 60.0
    finally:
        source.release()
    assert source._proc.poll() is not None and not source._thread.is_alive()
    assert not source.is_active()


@needs_clip
def test_ffmpeg_pipe_raises_connection_error_for_a_bad_url():
    with pytest.raises(ConnectionError):
        FFmpegPipeVideoSource(str(WHITE_TRACK.with_name("no_such_clip.mp4")), timeout_s=3.0)


def test_ffmpeg_pipe_without_the_binary_raises_connection_error(monkeypatch):
    import src.io.video_writer as video_writer
    monkeypatch.setattr(video_writer, "ffmpeg_exe", lambda: None)
    with pytest.raises(ConnectionError, match="not available"):
        FFmpegPipeVideoSource("rtsp://car/live")


class _FakeOpenCV:
    backend = "opencv"

    def __init__(self, url, *a, **k):
        self.url = url


def test_auto_backend_falls_back_to_opencv_when_ffmpeg_fails(monkeypatch):
    def broken(*a, **k):
        raise ConnectionError("ffmpeg could not open the stream")

    monkeypatch.setattr(video_sources, "FFmpegPipeVideoSource", broken)
    monkeypatch.setattr(video_sources, "LiveStreamVideoSource", _FakeOpenCV)
    messages = []
    source = open_live_source("rtsp://car/live", backend="auto", log=messages.append)
    assert isinstance(source, _FakeOpenCV) and "falling back to OpenCV" in messages[0]
    with pytest.raises(ConnectionError):                     # forced ffmpeg: no silent fallback
        open_live_source("rtsp://car/live", backend="ffmpeg")
    with pytest.raises(ValueError):
        open_live_source("rtsp://car/live", backend="gstreamer")


def test_auto_backend_prefers_ffmpeg_for_a_network_stream_and_opencv_for_files(monkeypatch):
    made = []
    monkeypatch.setattr(video_sources, "FFmpegPipeVideoSource", lambda *a, **k: made.append("ffmpeg") or "ff")
    monkeypatch.setattr(video_sources, "LiveStreamVideoSource", lambda *a, **k: made.append("opencv") or "cv")
    assert open_live_source("rtsp://car/live") == "ff"
    assert open_live_source("clip.mp4") == "cv" and open_live_source("rtsp://x", backend="opencv") == "cv"
    assert made == ["ffmpeg", "opencv", "opencv"]


def test_cli_rtsp_backend_option():
    assert main.build_parser().parse_args(["live"]).rtsp_backend == "auto"
    assert main.build_parser().parse_args(["live", "--rtsp-backend", "opencv"]).rtsp_backend == "opencv"
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["live", "--rtsp-backend", "vlc"])


def test_opencv_backend_decodes_a_network_stream_with_one_thread(monkeypatch):
    """OpenCV's default (one frame-thread per CPU) held back ~13 frames (~0.5 s) on a 14-CPU PC."""
    calls = []
    monkeypatch.setattr(video_sources.cv2, "VideoCapture", lambda *a: calls.append(a) or "cap")
    video_sources._open_capture("rtsp://car/live")
    assert calls[-1][1] == video_sources.cv2.CAP_FFMPEG
    assert list(calls[-1][2]) == [video_sources.cv2.CAP_PROP_N_THREADS, 1]
    video_sources._open_capture("clip.mp4")
    assert calls[-1] == ("clip.mp4",)                        # files: unchanged


# ------------------------------------------------------------------ the non-blocking loop
class _Frames:
    def __init__(self, n):
        self.n, self.i = n, 0

    def read_frame(self):
        if self.i >= self.n:
            return None
        self.i += 1
        return FramePacket(np.zeros((36, 64, 3), np.uint8), self.i - 1, self.i / 25, received=time.monotonic())

    def get_fps(self):
        return 25.0

    def is_active(self):
        return self.i < self.n

    def release(self):
        pass


class _Detector:
    def detect(self, image):
        return DetectionResult(found=True, offset=0.0, lookahead_offset=0.0, confidence=1.0)


class _Controller:
    def compute_controls(self, detection, dt):
        return ControlCommand(0.0, 50.0)

    def reset(self):
        pass


class _Actuator:
    def __init__(self):
        self.sent, self.stopped = [], False

    def send_command(self, command):
        self.sent.append(time.perf_counter())

    def stop(self):
        self.stopped = True


class _SlowRenderer:
    """Takes 50 ms per overlay: slower than the 40 ms frame budget."""

    def __init__(self):
        self.calls = 0

    def render(self, frame, detection, command, extra=None):
        self.calls += 1
        time.sleep(0.05)
        return frame.copy()


class _Logger:
    def __init__(self):
        self.rows = []

    def log(self, packet, command, overlay=None):
        self.rows.append((packet.index, overlay is not None))

    def close(self):
        pass


def test_slow_rendering_and_recording_never_hold_up_the_control_loop():
    renderer, logger, actuator, overlays = _SlowRenderer(), _Logger(), _Actuator(), []
    loop = AutonomousLoop(_Frames(30), _Detector(), _Controller(), actuator, renderer, logger,
                          on_overlay=overlays.append, async_post=True)
    started = time.perf_counter()
    stats = loop.run()
    control_done = actuator.sent[-1] - started
    assert stats.frames == 30 and len(actuator.sent) == 30 and actuator.stopped
    assert control_done < 0.5                                # sync: 30 x 50 ms = 1.5 s of rendering
    assert max(stats.latencies_ms) < 20.0
    # every frame is still recorded, in order, with an overlay (reused while rendering lagged)
    assert [i for i, has_overlay in logger.rows] == list(range(30)) and all(h for _, h in logger.rows)
    assert renderer.calls < 30 and loop._post.overlays_reused == 30 - renderer.calls
    assert overlays                                          # the cockpit panel still got frames


def test_loop_records_per_stage_timings():
    loop = AutonomousLoop(_Frames(5), _Detector(), _Controller(), _Actuator(), async_post=True)
    seen = []
    loop.on_frame = lambda packet, detection, command: seen.append(dict(loop.timing))
    loop.run()
    for timing in seen:
        assert {"vision_ms", "control_ms", "send_ms", "pc_latency_ms", "post_ms", "post_backlog"} <= set(timing)
        assert 0.0 <= timing["pc_latency_ms"] < 50.0


def test_synchronous_loop_is_unchanged_without_async_post():
    renderer, logger = _SlowRenderer(), _Logger()
    AutonomousLoop(_Frames(5), _Detector(), _Controller(), _Actuator(), renderer, logger).run()
    assert renderer.calls == 5 and [i for i, _ in logger.rows] == list(range(5))


def test_q_in_the_async_window_stops_the_loop(monkeypatch):
    import src.engine.autonomous_loop as loop_module
    monkeypatch.setattr(loop_module.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(loop_module.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(loop_module.cv2, "waitKey", lambda ms: ord("q"))

    class _Renderer:
        def render(self, frame, *a):
            return frame

    frames = _Frames(10_000)
    actuator = _Actuator()

    def slow_read():
        time.sleep(0.005)
        return _Frames.read_frame(frames)

    frames.read_frame = slow_read
    stats = AutonomousLoop(frames, _Detector(), _Controller(), actuator, _Renderer(), display=True,
                           async_post=True).run()
    assert stats.frames < 10_000 and actuator.stopped


def test_post_processing_errors_reach_the_control_thread_and_the_car_stops():
    class _Broken:
        def render(self, *a):
            raise OSError("disk full")

    actuator = _Actuator()
    frames = _Frames(10_000)
    with pytest.raises(RuntimeError, match="post-processing failed"):
        AutonomousLoop(frames, _Detector(), _Controller(), actuator, _Broken(), _Logger(),
                       async_post=True).run()
    assert actuator.stopped


@pytest.mark.skipif(not WHITE_TRACK.exists(), reason="videos/white_track.mp4 not present")
def test_live_diagnostics_have_stage_timing_columns(tmp_path):
    out = tmp_path / "live"
    assert main.main(["live", "--url", str(WHITE_TRACK), "--dry-run", "--headless", "--max-frames", "15",
                      "--track-theme", "light", "--out", str(out)]) == 0
    rows = (out / "diagnostics.csv").read_text(encoding="utf-8").splitlines()
    header = rows[0].split(",")
    for column in ("vision_ms", "control_ms", "send_ms", "pc_latency_ms", "post_ms", "post_backlog"):
        assert column in header
    assert header[-1] == "mode" and len(rows) == 16
    last = dict(zip(header, rows[-1].split(",")))
    assert float(last["vision_ms"]) > 0.0 and float(last["pc_latency_ms"]) >= float(last["vision_ms"])
