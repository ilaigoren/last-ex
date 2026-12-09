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
