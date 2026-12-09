"""End-to-end headless test: Simulator -> Vision -> PID -> Actuator -> Logger."""

import csv
from pathlib import Path

from src.actuators.actuators import (BASE_PACKET, CENTER, THROTTLE_STOP, MockActuator, RCActuator,
                                     RCConfig, SimActuator, build_packet, command_to_bytes)
from src.control.pid_controller import PIDController
from src.engine.autonomous_loop import AutonomousLoop
from src.engine.benchmark import Scenario, run_scenario
from src.io.data_logger import DataLogger
from src.io.overlay_renderer import OverlayRenderer
from src.io.video_sources import SimVideoSource
from src.models.data_models import ControlCommand
from src.simulation.fpv_simulator import FPVSimulator
from src.simulation.track import Track
from src.vision.cv_lane_detector import CVLaneDetector


def test_completes_a_clean_lap_well_under_a_minute():
    metrics = run_scenario(Scenario("oval", duration_s=25.0))
    assert metrics.laps >= 1
    assert metrics.off_track_events == 0
    assert metrics.best_lap_s < 60.0
    assert metrics.passed


def test_survives_camera_noise_and_glare():
    metrics = run_scenario(Scenario("bean", duration_s=25.0, noise=1.0, seed=1))
    assert metrics.laps >= 1
    assert metrics.off_track_events == 0


def test_playmat_left_and_right_turns_are_driven_symmetrically():
    """One lap of the play-mat layout: clean, and right curves tracked as well as left ones."""
    track = Track.playmat()
    sim = FPVSimulator(track)
    curvature = track.curvature()
    samples = []
    step = sim.step

    def recording_step(dt):
        step(dt)
        samples.append((curvature[sim._idx], sim.lateral_error))

    sim.step = recording_step
    AutonomousLoop(SimVideoSource(sim, duration_s=15.0), CVLaneDetector(), PIDController(),
                   SimActuator(sim)).run()
    assert sim.stats.laps >= 1 and sim.stats.lap_times_s[0] < 60.0
    assert sim.stats.off_track_events == 0
    left = [lat for k, lat in samples if k > 2.0]    # tighter than 50 cm radius
    right = [lat for k, lat in samples if k < -2.0]
    assert len(right) > 30 and len(left) > 30  # ~1 lap: 40 right-hairpin samples
    worst = max(abs(lat) for lat in left + right)
    assert worst < track.half_width * 0.6  # well inside the road on both sides
    mean_left, mean_right = sum(left) / len(left), sum(right) / len(right)
    assert abs(abs(mean_left) - abs(mean_right)) < 0.005  # < 5 mm difference between directions


def test_full_pipeline_writes_synchronised_outputs(out_dir):
    sim = FPVSimulator(Track.random(2))
    logger = DataLogger(out_dir, fps=sim.camera.fps)
    stats = AutonomousLoop(SimVideoSource(sim, duration_s=2.0), CVLaneDetector(), PIDController(),
                           SimActuator(sim), OverlayRenderer(), logger).run()
    with open(Path(out_dir) / "log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == stats.frames == 50  # 2 s at 25 fps
    assert abs(float(rows[-1]["time"]) - 49 / 25) < 1e-6
    assert stats.mean_latency_ms < 40
    assert (Path(out_dir) / "overlay.mp4").stat().st_size > 0


def test_loop_always_stops_the_car_even_on_errors():
    class Exploding(CVLaneDetector):
        def detect(self, frame):
            raise RuntimeError("boom")

    sim = FPVSimulator(Track.oval())
    actuator = MockActuator()
    loop = AutonomousLoop(SimVideoSource(sim, 1.0), Exploding(), PIDController(), actuator)
    try:
        loop.run()
    except RuntimeError:
        pass
    assert actuator.stopped


def test_rc_packet_protocol_matches_starter_code():
    packet = build_packet(0x90, 0x8A)
    assert len(packet) == 16 and packet[:9] == BASE_PACKET[:9]
    assert packet[9] == 0x90 and packet[10] == 0x8A
    assert packet[14] == 0x90 ^ 0x8A ^ packet[11]


def test_rc_mapping_ranges_and_no_reverse():
    cfg = RCConfig(max_throttle=0x96)
    assert command_to_bytes(ControlCommand(0, 0), cfg) == (CENTER, THROTTLE_STOP)
    assert command_to_bytes(ControlCommand(100, 100), cfg) == (0xC0, 0x96)
    assert command_to_bytes(ControlCommand(-100, 0), cfg)[0] == 0x40
    inverted = RCConfig(invert_steering=True)
    assert command_to_bytes(ControlCommand(100, 0), inverted)[0] == 0x40
    for wheel in (-100, 0, 100):
        for speed in (-50, 0, 50, 100):
            assert command_to_bytes(ControlCommand(wheel, speed), cfg)[1] >= THROTTLE_STOP


def test_rc_bytes_on_the_wheel_percent_scale():
    cfg = RCConfig()
    as_bytes = lambda pct: command_to_bytes(ControlCommand.from_wheel_percent(pct, 0), cfg)[0]  # noqa: E731
    assert (as_bytes(0), as_bytes(50), as_bytes(100)) == (0x40, CENTER, 0xC0)


def test_rc_stop_can_be_called_twice():
    rc = RCActuator(RCConfig(dry_run=True))
    rc.send_command(ControlCommand(20, 30))
    rc.stop()
    sent = rc.packets_sent
    rc.stop()                              # no exception, no packets on the closed socket
    rc.send_command(ControlCommand(0, 50))  # ignored after stop
    assert rc.packets_sent == sent


# ---------------------------------------------------------------- display pacing
def _run_with_fake_window(monkeypatch, display, realtime, keys=()):
    """Run 10 sim frames, recording every waitKey delay instead of opening a window."""
    import time

    import src.engine.autonomous_loop as loop_module
    delays, pressed = [], list(keys)

    def fake_wait_key(ms):  # behaves like cv2.waitKey: blocks for ms, returns the key (-1 = none)
        delays.append(ms)
        time.sleep(ms / 1000.0)
        return pressed.pop(0) if pressed else -1

    monkeypatch.setattr(loop_module.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(loop_module.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(loop_module.cv2, "waitKey", fake_wait_key)
    sim = FPVSimulator(Track.oval())
    stats = AutonomousLoop(SimVideoSource(sim, duration_s=10 / 25), CVLaneDetector(), PIDController(),
                           SimActuator(sim), OverlayRenderer(), display=display, realtime=realtime).run()
    return delays, stats


def test_pacer_targets_one_period_per_frame_minus_processing_time():
    from src.engine.autonomous_loop import _RealTimePacer
    now = [100.0]
    pacer = _RealTimePacer(0.04, clock=lambda: now[0])
    assert pacer.delay_ms() == 40          # first frame: a full period
    now[0] += 0.015                        # clock only 15 ms later (the 40 ms wait was cut short)
    assert pacer.delay_ms() == 65          # still aims for the absolute deadline t0 + 80 ms
    now[0] = 100.0 + 0.08 + 0.035          # the waits really happened; 35 ms processing
    assert pacer.delay_ms() == 5           # frame 3 is due at t0 + 120 ms
    now[0] = 100.0 + 0.125                 # 5 ms late (slower than real time)
    assert pacer.delay_ms() == 35          # absolute schedule: catches up, no drift
    now[0] = 100.0 + 5.0                   # stalled for seconds (window dragged)
    assert pacer.delay_ms() == 40          # restart the schedule instead of racing


def test_display_realtime_paces_frames_at_25_fps(monkeypatch):
    delays, stats = _run_with_fake_window(monkeypatch, display=True, realtime=True)
    assert len(delays) == stats.frames == 10
    assert all(1 <= d <= 40 for d in delays)
    # a good part of each 40 ms frame is spent waiting (Windows sleeps overshoot by up to a timer
    # tick, and the absolute schedule then shortens the next waits, so the sum varies 160-250 ms)
    assert sum(delays) > 10 * 40 * 0.3
    assert 0.35 < stats.wall_time_s < 0.6  # 10 frames at 25 fps = 0.4 s of real time


def test_display_fast_does_not_wait(monkeypatch):
    delays, _ = _run_with_fake_window(monkeypatch, display=True, realtime=False)
    assert delays and set(delays) == {1}


def test_headless_never_calls_waitkey_even_if_realtime_requested(monkeypatch):
    delays, stats = _run_with_fake_window(monkeypatch, display=False, realtime=True)
    assert delays == [] and stats.frames == 10


def test_q_and_esc_quit_immediately_in_realtime_mode(monkeypatch):
    for key in (ord("q"), 27):
        delays, stats = _run_with_fake_window(monkeypatch, display=True, realtime=True, keys=[-1, -1, key])
        assert stats.frames == 3 and len(delays) == 3
