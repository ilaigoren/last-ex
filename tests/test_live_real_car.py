"""Regression tests for the real-car fixes after the first live run (outputs/live, Dec 2026):
steering bytes + trim, the hardware self-test, the low-latency stream reader and its stats,
the live HUD, the live controller (glitch filter, no creeping when lost, continuous throttle,
progressive steering, dropout bridging) and its robustness to video delay; after the second run
(curves): the live camera preset of the light-theme detector on frames from that run."""

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import main
from src.actuators.actuators import (CENTER, DEFAULT_MAX_THROTTLE, DEFAULT_MIN_THROTTLE, THROTTLE_STOP, RCActuator,
                                     RCConfig, build_packet, command_to_bytes)
from src.actuators.hardware_test import STEPS, run_hardware_test
from src.control.pid_controller import PIDConfig, PIDController, live_pid_config
from src.engine.real_car_check import run_check
from src.io import video_sources
from src.io.overlay_renderer import OverlayRenderer
from src.io.video_sources import LiveStreamVideoSource, low_latency_options
from src.models.data_models import ControlCommand, DetectionResult
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig

WHITE_TRACK = Path(__file__).resolve().parents[1] / "videos" / "white_track.mp4"
LIVE_FRAMES = Path(__file__).resolve().parent / "data"  # frames of the second real run (outputs/live)


# ------------------------------------------------------------------ steering bytes + trim
def test_default_steering_matches_the_starter_code():
    cfg = RCConfig()
    steer = lambda wheel: command_to_bytes(ControlCommand(wheel, 0), cfg)[0]  # noqa: E731
    assert (steer(-100), steer(0), steer(100)) == (0x40, 0x80, 0xC0)
    assert (steer(-50), steer(50)) == (0x60, 0xA0)


def test_steering_trim_and_custom_full_lock_bytes():
    cfg = RCConfig(steer_left=0x20, steer_center=0x78, steer_right=0xE0)
    steer = lambda wheel: command_to_bytes(ControlCommand(wheel, 0), cfg)[0]  # noqa: E731
    assert (steer(-100), steer(0), steer(100)) == (0x20, 0x78, 0xE0)
    assert steer(50) == round(0x78 + 0.5 * (0xE0 - 0x78))


def test_swapped_left_right_bytes_steer_the_other_way():
    cfg = RCConfig(steer_left=0xC0, steer_right=0x40)
    assert command_to_bytes(ControlCommand(-100, 0), cfg)[0] == 0xC0
    assert command_to_bytes(ControlCommand(100, 0), cfg)[0] == 0x40
    inverted = RCConfig(invert_steering=True)
    assert command_to_bytes(ControlCommand(-100, 0), inverted)[0] == 0xC0


@pytest.mark.parametrize("kw", [dict(steer_center=0x40), dict(steer_center=0xC0), dict(steer_center=0x30),
                                dict(steer_left=-1), dict(steer_right=0x100), dict(steer_left=0x80)])
def test_rc_config_rejects_impossible_steering_bytes(kw):
    with pytest.raises(ValueError):
        RCConfig(**kw)


def test_stop_and_dead_man_use_the_trimmed_center():
    rc = RCActuator(RCConfig(dry_run=True, steer_center=0x7A))
    try:
        assert rc.STOP_PACKET == build_packet(0x7A, THROTTLE_STOP)
        assert RCActuator.STOP_PACKET == build_packet(CENTER, THROTTLE_STOP)  # class default unchanged
        rc.send_command(ControlCommand(0, 50))
        assert rc.last_bytes[0] == 0x7A
    finally:
        rc.stop()
    assert rc.last_bytes == (0x7A, THROTTLE_STOP)


@pytest.mark.parametrize("flag", ["--steer-left-byte", "--steer-right-byte", "--steer-center-byte"])
def test_cli_steering_bytes_accept_hex_and_reject_garbage(flag, capsys):
    assert getattr(main.build_parser().parse_args(["live", flag, "0x7C"]), flag[2:].replace("-", "_")) == 0x7C
    for bad in ("0x100", "-1", "7C"):
        with pytest.raises(SystemExit):
            main.build_parser().parse_args(["live", flag, bad])
    assert flag[2:] in capsys.readouterr().err


def test_cli_refuses_a_center_outside_left_right_before_touching_the_car(monkeypatch, capsys):
    monkeypatch.setattr(main, "RCActuator", lambda *a: pytest.fail("must not connect"))
    assert main.main(["live", "--dry-run", "--steer-center-byte", "0xD0"]) == 1
    assert "steer_center" in capsys.readouterr().err


# ------------------------------------------------------------------ steering load + deadzone
def test_steering_load_boost_adds_throttle_only_while_driving_and_turning():
    cfg = RCConfig(min_throttle=0x90, max_throttle=0xA8, steer_throttle_boost=4)
    thr = lambda wheel, speed: command_to_bytes(ControlCommand(wheel, speed), cfg)[1]  # noqa: E731
    assert thr(0, 50) == 0x9C and thr(100, 50) == 0xA0 and thr(-100, 50) == 0xA0 and thr(50, 50) == 0x9E
    assert thr(100, 0) == THROTTLE_STOP          # stop is always 0x80, boost or not
    assert thr(100, 100) == 0xAC                 # on top of max_throttle (the friction is real)
    full = RCConfig(min_throttle=0xFE, max_throttle=0xFF, steer_throttle_boost=0x20)
    assert command_to_bytes(ControlCommand(100, 100), full)[1] == 0xFF


@pytest.mark.parametrize("bad", [-1, 0x21, 1.5])
def test_steering_load_boost_is_validated(bad):
    with pytest.raises(ValueError):
        RCConfig(steer_throttle_boost=bad)


def test_steering_deadzone_makes_small_commands_turn_the_wheels():
    cfg = RCConfig(steer_deadzone=0x10)
    steer = lambda wheel: command_to_bytes(ControlCommand(wheel, 0), cfg)[0]  # noqa: E731
    assert steer(0) == 0x80 and steer(0.5) == 0x80          # straight stays straight
    assert steer(1) == 0x90 and steer(-1) == 0x70            # any real command bites
    assert (steer(100), steer(-100)) == (0xC0, 0x40)         # full lock unchanged
    assert steer(50) == 0x80 + 0x10 + 0x18                    # linear in between
    with pytest.raises(ValueError):
        RCConfig(steer_deadzone=0x40)


def test_cli_steering_load_and_deadzone_options(monkeypatch, capsys):
    args = main.build_parser().parse_args(["live"])
    assert (args.steer_throttle_boost, args.steer_deadzone) == (4, 0)  # fourth run: +2 stalled at full lock
    rc = main.live_rc_config(main.build_parser().parse_args(["live", "--steer-throttle-boost", "6",
                                                             "--steer-deadzone", "0x0C"]))
    assert (rc.steer_throttle_boost, rc.steer_deadzone) == (6, 0x0C)
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["live", "--steer-throttle-boost", "40"])


# ------------------------------------------------------------------ hardware self-test
class _Recorder:
    def __init__(self, config, fail_after=None):
        self.config, self.sent, self.stopped, self.fail_after = config, [], False, fail_after

    def send_command(self, command):
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            raise KeyboardInterrupt
        self.sent.append(command_to_bytes(command, self.config))

    def stop(self):
        self.stopped = True


def test_hardware_test_runs_left_center_right_then_forward_and_stops():
    rc = _Recorder(RCConfig())
    lines, slept = [], []
    done = run_hardware_test(rc, say=lines.append, sleep=slept.append)
    assert [d[0] for d in done] == [s.name for s in STEPS]
    assert [d[1:] for d in done] == [(0x80, 0x80), (0x40, 0x80), (0x80, 0x80), (0xC0, 0x80), (0x80, 0x80),
                                     (0x60, 0x80), (0xA0, 0x80), (0x80, DEFAULT_MIN_THROTTLE),
                                     (0x40, DEFAULT_MIN_THROTTLE)]
    assert rc.stopped and 4.0 <= sum(slept) <= 6.0  # a ~5 s test
    assert max(slept) < 0.5                         # re-sent well inside the dead-man switch
    assert any("FULL LEFT" in line and "0x40" in line for line in lines)
    assert all(t == 0x80 for _, t in rc.sent[:-16])  # only the last two steps drive


def test_hardware_test_uses_trim_inversion_and_min_throttle():
    cfg = RCConfig(steer_center=0x7C, invert_steering=True, min_throttle=0x94, max_throttle=0xA0)
    done = dict((n, (s, t)) for n, s, t in run_hardware_test(_Recorder(cfg), say=lambda _: None,
                                                              sleep=lambda _: None))
    assert done["FULL LEFT"] == (0xC0, 0x80) and done["center"] == (0x7C, 0x80)
    assert done["gentle forward"] == (0x7C, 0x94)


def test_hardware_test_stops_the_car_on_ctrl_c():
    rc = _Recorder(RCConfig(), fail_after=7)
    with pytest.raises(KeyboardInterrupt):
        run_hardware_test(rc, say=lambda _: None, sleep=lambda _: None)
    assert rc.stopped


def test_cli_test_hardware_never_opens_the_video_stream(monkeypatch, capsys):
    monkeypatch.setattr(main, "open_live_source", lambda *a, **k: pytest.fail("no video needed"))
    monkeypatch.setattr(main, "run_hardware_test", lambda actuator: actuator.stop())
    assert main.main(["live", "--test-hardware", "--dry-run"]) == 0
    assert "steering bytes   : left 0x40, center 0x80, right 0xc0" in capsys.readouterr().out


# ------------------------------------------------------------------ low-latency stream reader
def test_low_latency_options_only_force_a_transport_when_asked():
    assert "fflags;nobuffer" in low_latency_options() and "rtsp_transport" not in low_latency_options()
    assert low_latency_options("udp").startswith("rtsp_transport;udp|")
    with pytest.raises(ValueError):
        low_latency_options("http")


class _StreamCapture:
    """A fake RTSP capture: 25 fps frames with stream timestamps (POS_MSEC)."""

    def __init__(self, fall_behind_after=None):
        self.n, self.released, self.env, self.args = 0, False, os.environ.get(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS"), None
        self.fall_behind_after = fall_behind_after

    def set(self, *_):
        return True

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == video_sources.cv2.CAP_PROP_POS_MSEC:
            if self.fall_behind_after is not None and self.n > self.fall_behind_after:
                return 1000.0 * self.fall_behind_after / 25.0  # stream time stalls: frames pile up
            return 1000.0 * self.n / 25.0
        return 30.0  # cameras often REPORT 30 fps while sending 25

    def read(self):
        if self.released:
            raise AssertionError("read() after release()")
        time.sleep(0.04)
        self.n += 1
        return True, np.full((4, 4, 3), self.n % 256, np.uint8)

    def release(self):
        self.released = True


def _fake_stream(monkeypatch, cap):
    def open_(*args):
        cap.args = args
        cap.env = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
        return cap
    monkeypatch.setattr(video_sources.cv2, "VideoCapture", open_)
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)


def test_network_stream_opens_with_low_latency_options_and_restores_the_environment(monkeypatch):
    cap = _StreamCapture()
    _fake_stream(monkeypatch, cap)
    source = LiveStreamVideoSource("rtsp://car/live", transport="udp", measure_fps_s=0)
    source.release()
    assert cap.env == low_latency_options("udp") and cap.args[1] == video_sources.cv2.CAP_FFMPEG
    assert "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ


def test_a_user_set_ffmpeg_option_string_is_kept(monkeypatch):
    cap = _StreamCapture()
    _fake_stream(monkeypatch, cap)
    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    LiveStreamVideoSource("rtsp://car/live", measure_fps_s=0).release()
    assert cap.env == "rtsp_transport;tcp" and os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] == "rtsp_transport;tcp"


def test_stream_fps_is_measured_not_the_reported_30(monkeypatch):
    _fake_stream(monkeypatch, _StreamCapture())
    source = LiveStreamVideoSource("rtsp://car/live", measure_fps_s=2.0)
    try:
        assert 20.0 <= source.get_fps() <= 26.0  # the recording plays at the real speed
    finally:
        source.release()


def test_stream_stats_show_skipped_frames_and_buffer_build_up(monkeypatch):
    _fake_stream(monkeypatch, _StreamCapture(fall_behind_after=5))
    source = LiveStreamVideoSource("rtsp://car/live", measure_fps_s=0)
    try:
        assert source.read_frame() is not None
        time.sleep(0.5)                          # the loop was busy: frames were skipped
        assert source.read_frame() is not None
        st = source.stats()
        assert st["skipped"] >= 5 and 15.0 <= st["stream_fps"] <= 30.0
        assert st["buffer_lag_ms"] > 150.0       # stream time stalled while wall time ran on
        assert st["frame_age_ms"] < 40.0
        assert source.hud_lines()[0].startswith("Stream ")
    finally:
        source.release()


# ------------------------------------------------------------------ live HUD
def test_extra_hud_lines_are_drawn_but_the_default_overlay_is_unchanged(road_frame):
    frame, det, cmd = road_frame(0.0), DetectionResult(found=True, offset=0.1), ControlCommand(10, 50)
    plain = OverlayRenderer().render(frame, det, cmd)
    assert np.array_equal(OverlayRenderer().render(frame, det, cmd, None), plain)  # video modes: identical
    assert not np.array_equal(OverlayRenderer().render(frame, det, cmd, ["Stream 25 fps"]), plain)


# ------------------------------------------------------------------ live camera preset (vision)
def _live_detector(**overrides) -> CVLaneDetector:
    cfg = LaneDetectorConfig(track_theme="light", **main.LIVE_CAMERA)
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return CVLaneDetector(cfg)


def _frame(name: str) -> np.ndarray:
    frame = cv2.imdecode(np.fromfile(LIVE_FRAMES / name, np.uint8), cv2.IMREAD_COLOR)  # non-ASCII paths
    assert frame is not None, name
    return frame


def test_detector_defaults_keep_every_live_camera_extra_off():
    cfg = LaneDetectorConfig()
    assert (cfg.learn_width, cfg.light_relative_value, cfg.light_perpendicular_dash_test) == (True, 0.0, False)
    assert (cfg.horizon, cfg.roi_top, cfg.width_slope) != (0.555, 0.60, 2.4)


@pytest.mark.parametrize("name, side", [("live_straight.jpg", 0), ("live_curve_entry.jpg", None),
                                        ("live_long_right_curve.jpg", 1), ("live_hairpin_left.jpg", -1)])
def test_live_preset_finds_the_lane_on_the_mat_and_steers_the_right_way(name, side):
    det = _live_detector().detect(_frame(name))
    assert det.found
    # What the live controller commands (offset / lookahead blend and the corner feed-forward).
    pid = PIDController(live_pid_config())
    for _ in range(5):
        wheel = pid.compute_controls(det, 0.04).wheel
    if side is None:
        # The curve entry: the car rides on the inner border (right of the dashes) with the corner's
        # apex still beyond the near zone. Until the seventh run the far corner's feed-forward turned
        # it in right here (across the inner border, live run 7); now the turn is held below the
        # commit and the car holds its line until the apex is near.
        assert det.offset < -0.3 and 0.0 < det.curvature < live_pid_config().turn_commit
        assert wheel < 10.0
    else:
        assert abs(wheel) < 10.0 if side == 0 else np.sign(wheel) == side


@pytest.mark.parametrize("name", ["live_start_offmat.jpg", "live_mat_edge.jpg",
                                  "live_ceiling.png", "live_mat_border.png"])
def test_live_preset_rejects_frames_off_the_mat(name):
    """The car held up to the ceiling / facing the mat border: the old settings saw a lane in the
    last two (PNG: lossless, at the detector's own 320 px, so these are the stream's pixels)."""
    assert not _live_detector().detect(_frame(name)).found


def test_old_light_settings_took_the_ceiling_and_mat_border_for_a_lane():
    old = LaneDetectorConfig(track_theme="light", light_corridor=False)  # the pre-corridor light path
    assert CVLaneDetector(old).detect(_frame("live_ceiling.png")).found
    assert CVLaneDetector(old).detect(_frame("live_mat_border.png")).found


def test_relative_brightness_gate_rejects_the_light_floor_beside_the_mat():
    # The absolute HSV sheet (before light_adaptive_sheet) and its gates, on its own:
    old = dict(light_adaptive_sheet=False, light_min_sheet_fraction=0.0, light_fresh_both_borders=False)
    assert _live_detector(light_relative_value=0.0, **old).detect(_frame("live_mat_border.png")).found
    assert not _live_detector(**old).detect(_frame("live_mat_border.png")).found
    assert not _live_detector().detect(_frame("live_mat_border.png")).found  # the live preset as it is


def test_relative_brightness_gate_follows_the_frame_not_an_absolute_level():
    """Mat 200 / floor 120 (0.6x) and the same scene 30 % darker: the floor is out both times."""
    for gain in (1.0, 0.7):
        hsv = np.zeros((40, 320, 3), np.uint8)
        hsv[:, :200, 2], hsv[:, 200:, 2] = int(200 * gain), int(120 * gain)
        masks = _live_detector()._light_masks(hsv, 0, 180, 320)
        assert masks.road[:, 20:180].all() and not masks.road[:, 220:].any()


def test_perpendicular_dash_test_needs_mat_across_a_stretched_blob():
    """A long thin dark blob with mat above and below (a sideways dash) is a dash; the same blob
    with mat along it but floor below (a piece of the mat border) only passes the old test."""
    hsv = np.zeros((60, 320, 3), np.uint8)  # ROI rows 108-168 of a 320x180 frame
    hsv[..., 2] = 200                       # mat
    hsv[50:, :, 2] = 105                    # floor: not "white" (< 110), not dark either
    hsv[20:23, 100:130, 2] = 20             # sideways dash: mat above and below
    hsv[46:50, 200:230, 2] = 20             # border piece: mat above and beside, floor below
    sideways, border = (21, 115), (47, 215)
    for perpendicular, border_passes in ((True, False), (False, True)):
        det = _live_detector(light_relative_value=0.0, light_perpendicular_dash_test=perpendicular)
        masks = det._light_masks(hsv, 108, 180, 320)
        assert masks.accepted[masks.labels[sideways]]
        assert masks.accepted[masks.labels[border]] == border_passes


def test_live_lane_width_is_fixed_while_the_default_learns_it():
    frame = _frame("live_long_right_curve.jpg")
    # The legacy light path (before the corridor tracker) learns the width from the white run.
    live = _live_detector(light_corridor=False)
    learning = CVLaneDetector(LaneDetectorConfig(track_theme="light", light_corridor=False))
    live.detect(frame)
    learning.detect(frame)
    assert live._width_slope == 2.4
    assert learning._width_slope > 3.0  # the white run is the whole mat: drifts wide
    # The corridor tracker learns the width from the border LINES, so it stays near the prior.
    corridor = _live_detector()
    corridor.detect(frame)
    geo = corridor._corridor.geometry
    bottom = 71.0  # last ROI row (360 px frame -> 320 x 180 process, ROI from 0.60)
    total = (geo.hl(bottom) + geo.hr(bottom)) / max(bottom - geo.horizon_row, 1.0)
    assert 0.55 * 2.4 <= total <= 1.9 * 2.4


# ------------------------------------------------------------------ live controller
def _seen(offset, lookahead=None):
    return DetectionResult(found=True, offset=offset, lookahead_offset=offset if lookahead is None else lookahead,
                           confidence=1.0)


def test_simulator_defaults_keep_every_real_car_extra_off():
    cfg = PIDConfig()
    assert (cfg.glitch_filter, cfg.derivative_alpha, cfg.slow_error, cfg.start_confirm_frames, cfg.pulse_off_s) == \
        (False, 1.0, 0.0, 0, 0.0)
    assert (cfg.kp, cfg.kd, cfg.max_speed, cfg.lost_speed) == (135.0, 14.0, 85.0, 15.0)


def test_live_config_steers_softer_and_spans_the_whole_throttle_range():
    live, sim = live_pid_config(), PIDConfig()
    assert live.kp < sim.kp and live.ki > 0
    assert live.glitch_filter and live.progressive_gain > 0
    assert live.pulse_off_s == 0.0  # the second real run stalled in curves while pulsing
    # third run: 8.5-20 % became 0x96-0x98 -> straights now 100 % (--max-throttle); fourth run: curves
    # at ~0 % (0x94) plus a 0x80 coast lost the momentum the car needs at full lock -> floor at 25 %
    assert live.max_speed == 100.0 and 20.0 <= live.min_speed <= 30.0
    assert 0.0 < live.curve_slow_from < live.curve_slow_full      # slow for the curve ahead
    assert live.entry_coast_s == 0.0 and live.speed_rise_per_s > 0.0
    assert live.near_weight >= live.far_weight                     # still corrects when it runs wide


def test_glitch_filter_ignores_a_one_frame_detection_spike():
    live = PIDController(PIDConfig(glitch_filter=True))
    raw = PIDController(PIDConfig())
    for pid in (live, raw):
        for _ in range(5):
            steady = pid.compute_controls(_seen(0.05), 0.04).wheel
    spike_live = live.compute_controls(_seen(0.05, 0.6), 0.04).wheel
    spike_raw = raw.compute_controls(_seen(0.05, 0.6), 0.04).wheel
    assert spike_raw - steady > 20           # kicked by the full wheel-rate limit
    assert abs(spike_live - steady) < 0.5    # the median of 3 never saw the spike
    after = live.compute_controls(_seen(0.05), 0.04).wheel
    assert abs(after - steady) < 0.5


def test_live_bridges_a_brief_dropout_but_stops_when_truly_lost():
    """Run 1: creeping on full lock after losing the lane drove off the mat. Run 2: stopping at
    once on every 1-frame dropout made curves stop-start. Now: hold the curve, stop by 0.4 s."""
    cfg = live_pid_config()
    pid = PIDController(cfg)
    for _ in range(10):
        curve = pid.compute_controls(_seen(0.5), 0.04)
    held = [pid.compute_controls(DetectionResult.lost(), 0.04) for _ in range(20)]
    bridged = [c for k, c in enumerate(held) if (k + 1) * 0.04 < cfg.lost_timeout_s - 1e-9]
    assert len(bridged) >= 4 and all(c.speed > 0 and c.wheel == curve.wheel for c in bridged)
    assert all(c.speed == 0.0 for c in held[len(bridged) + 1:])  # stopped after ~0.4 s
    assert 0.3 <= cfg.lost_timeout_s <= 0.5
    # A brief dropout mid-curve does not stop the car or reset the start-confirm wait.
    pid = PIDController(cfg)
    for _ in range(10):
        pid.compute_controls(_seen(0.5), 0.04)
    speeds = [pid.compute_controls(d, 0.04).speed for d in
              [DetectionResult.lost()] * 3 + [_seen(0.5)] * 3]
    assert min(speeds) > 0


def test_progressive_steering_keeps_straights_calm_and_curves_strong():
    linear = PIDConfig(kd=0.0, max_wheel_rate=1e6)
    prog = PIDConfig(kd=0.0, max_wheel_rate=1e6, progressive_gain=1.5)
    wheel = lambda cfg, e: PIDController(cfg).compute_controls(_seen(e), 0.04).wheel  # noqa: E731
    assert wheel(prog, 0.05) == pytest.approx(wheel(linear, 0.05) * 1.075)  # +7.5 %: still gentle
    assert wheel(prog, 0.5) == pytest.approx(min(100.0, wheel(linear, 0.5) * 1.75))
    assert wheel(prog, -0.5) == -wheel(prog, 0.5)


def test_live_controller_drives_continuously_through_a_curve():
    pid = PIDController(live_pid_config())
    speeds = [pid.compute_controls(_seen(0.6, 0.9), 0.04).speed for _ in range(50)]
    assert speeds[3:] == [speeds[3]] * len(speeds[3:]) and speeds[3] > 0  # no on/off pulses


def test_start_confirm_needs_a_steady_lane_before_driving():
    pid = PIDController(PIDConfig(start_confirm_frames=3))
    speeds = [pid.compute_controls(_seen(0.0), 0.04).speed for _ in range(4)]
    assert speeds[:2] == [0.0, 0.0] and speeds[2] > 0
    for _ in range(30):
        pid.compute_controls(DetectionResult.lost(), 0.04)  # lost long enough to stop
    assert pid.compute_controls(_seen(0.0), 0.04).speed == 0.0
    assert pid.compute_controls(DetectionResult.lost(), 0.04).speed == 0.0
    assert [pid.compute_controls(_seen(0.0), 0.04).speed > 0 for _ in range(3)] == [False, False, True]


def test_slow_error_brakes_when_the_car_drifts_even_before_it_steers():
    pid = PIDController(PIDConfig(slow_error=0.2, max_wheel_rate=1.0))  # wheel can barely move
    assert pid.compute_controls(_seen(0.0), 0.04).speed == pytest.approx(85.0)
    pid.reset()
    assert pid.compute_controls(_seen(0.3), 0.04).speed == pytest.approx(37.0)


def test_pulse_throttle_alternates_drive_and_coast_in_curves_only():
    pid = PIDController(PIDConfig(pulse_on_s=0.12, pulse_off_s=0.08, pulse_from_slow=0.4, slow_error=0.2))
    straight = [pid.compute_controls(_seen(0.0), 0.04).speed for _ in range(10)]
    assert min(straight) == pytest.approx(85.0)
    curve = [pid.compute_controls(_seen(0.8), 0.04).speed > 0 for _ in range(10)]
    # on 0.12 s (3 frames), coast 0.08 s (2 frames), on again ...
    assert curve == [True, True, True, False, False, True, True, True, False, False]


def test_cli_live_pid_file_overrides_only_its_own_keys(tmp_path):
    path = tmp_path / "pid.json"
    path.write_text('{"kp": 70.0}', encoding="utf-8")
    cfg = main.load_pid(str(path), base=live_pid_config())
    assert cfg.kp == 70.0 and cfg.pulse_off_s == live_pid_config().pulse_off_s
    assert main.load_pid(str(path)).max_speed == PIDConfig().max_speed  # other modes: sim defaults


def test_live_controller_survives_video_delay_where_the_simulator_tuning_fails():
    """0.36 s of command delay + a steering pull + deadband + the steering load (what the real car
    showed), driven through the live default throttle bytes (0x94-0x98, +4 steering boost)."""
    rc = RCConfig(dry_run=True, steer_throttle_boost=4)
    sim_race, _ = run_check(PIDConfig(), "oval", delay_frames=9, duration_s=15.0, rc=rc, steering_load=9)
    live_race, _ = run_check(live_pid_config(), "oval", delay_frames=9, duration_s=15.0, rc=rc, steering_load=9)
    assert sim_race.off_track_events > 0
    assert live_race.off_track_events == 0 and live_race.progress_m > 1.5


# ------------------------------------------------------------------ live end to end
@pytest.mark.skipif(not WHITE_TRACK.exists(), reason="videos/white_track.mp4 not present")
def test_live_dry_run_writes_diagnostics_with_the_real_bytes(tmp_path):
    out = tmp_path / "live"
    assert main.main(["live", "--url", str(WHITE_TRACK), "--dry-run", "--headless", "--max-frames", "20",
                      "--track-theme", "light", "--out", str(out)]) == 0
    rows = (out / "diagnostics.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("time,frame,found,confidence,offset,lookahead,curvature,wheel,speed,steering_byte,"
                              "throttle_byte")
    assert len(rows) == len((out / "log.csv").read_text(encoding="utf-8").splitlines())
    col = rows[0].split(",").index("throttle_byte")
    first = rows[1].split(",")
    assert first[col] == "0x80"  # start-confirm: does not drive on the very first frame
    throttles = [int(r.split(",")[col], 16) for r in rows[1:]]
    assert all(t == 0x80 or DEFAULT_MIN_THROTTLE <= t <= DEFAULT_MAX_THROTTLE + 4 for t in throttles)  # + boost 4
    assert rows[0].endswith(",mode") and all(r.endswith(",AUTO") for r in rows[1:])  # who drove
