"""Extreme situations, end to end: images no camera should send, impossible detections, broken or odd
video files, sources that fail mid-run and a simulator pushed far outside its comfort zone.

The rules checked everywhere are the ones that matter on race day: never crash, never invent a lane,
never leave Wheel 0..100 % / Speed 0..100 %, never reverse, and stop when the lane stays lost."""

import csv
import math

import cv2
import numpy as np
import pytest

import main
from src.actuators.actuators import CENTER, THROTTLE_STOP, MockActuator, RCConfig, SimActuator, command_to_bytes
from src.control.pid_controller import PIDConfig, PIDController
from src.engine.autonomous_loop import AutonomousLoop
from src.engine.benchmark import Scenario, make_simulator
from src.io.data_logger import DataLogger
from src.io.overlay_renderer import OverlayRenderer
from src.io.video_sources import FileVideoSource, SimVideoSource
from src.io.video_writer import VideoWriter, ffmpeg_exe
from src.models.data_models import DetectionResult, FramePacket
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig
from tests.conftest import make_road_frame

THEMES = ("dark", "light", "pink", "auto")
NEEDS_FFMPEG = pytest.mark.skipif(ffmpeg_exe() is None, reason="no ffmpeg (imageio-ffmpeg) installed")


def noise(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), np.uint8)


def flat(h, w, bgr):
    return np.full((h, w, 3), bgr, np.uint8)


BAD_FRAMES = {
    "black (lens covered)": flat(360, 640, 0),
    "white (blinded by a lamp)": flat(360, 640, 255),
    "static (broken stream)": noise(360, 640),
    "plain pink sheet, no lines": flat(360, 640, (180, 105, 255)),
    "2x2 pixels": flat(2, 2, 0),
    "one row": flat(1, 640, 0),
    "one column": flat(360, 1, 0),
    "portrait phone video": noise(1280, 720, 1),
    "4K": flat(2160, 3840, 128),
    "non-contiguous memory": np.asfortranarray(noise(360, 640, 2)),
}


def make_detector(theme, camera="course"):
    base = LaneDetectorConfig(**main.LIVE_CAMERA) if camera == "car" else LaneDetectorConfig()
    return CVLaneDetector(base.with_theme(theme))


def live_controller(theme):
    return PIDController(main.live_pid_base(theme))


def assert_safe(command):
    assert math.isfinite(command.wheel) and 0.0 <= command.wheel_percent <= 100.0
    assert math.isfinite(command.speed) and 0.0 <= command.speed <= 100.0
    steering, throttle = command_to_bytes(command, RCConfig())
    assert 0x40 <= steering <= 0xC0 and 0x80 <= throttle <= 0xFF  # below 0x80 = reverse


# ------------------------------------------------------------------ vision
@pytest.mark.parametrize("camera", ["course", "car"])
@pytest.mark.parametrize("theme", THEMES)
def test_no_lane_is_invented_on_extreme_images(theme, camera):
    for name, frame in BAD_FRAMES.items():
        detector = make_detector(theme, camera)
        for _ in range(5):  # long enough to pass any "seen twice" confirmation
            result = detector.detect(frame)
        assert not result.found, name
        assert all(map(math.isfinite, (result.offset, result.lookahead_offset, result.curvature))), name


def test_the_lane_is_found_again_after_any_extreme_image():
    detector, road = make_detector("dark"), make_road_frame(0.2)
    before = [detector.detect(road) for _ in range(5)][-1]
    for name, frame in BAD_FRAMES.items():
        detector.detect(frame)
        after = [detector.detect(road) for _ in range(5)][-1]
        assert after.found and after.offset == pytest.approx(before.offset, abs=0.05), name


def test_the_resolution_may_change_in_the_middle_of_a_stream():
    detector = make_detector("dark")
    offsets = []
    for size in ((640, 360), (1920, 1080), (320, 180), (640, 360)):
        frame = cv2.resize(make_road_frame(0.2), size)
        result = [detector.detect(frame) for _ in range(3)][-1]
        assert result.found and all(0 <= x < size[0] and 0 <= y < size[1] for x, y in result.center_points)
        offsets.append(result.offset)
    assert max(offsets) - min(offsets) < 0.1


# ------------------------------------------------------------------ control
@pytest.mark.parametrize("theme", [None, "dark", "light", "pink"])
def test_impossible_detections_still_give_a_safe_command(theme):
    controller = PIDController(PIDConfig()) if theme is None else live_controller(theme)
    for bad in (float("nan"), float("inf"), -float("inf"), 1e9, -1e9):
        for confidence in (1.0, 0.0, -1.0, 99.0):
            for curvature in (0.0, 1.0, -1.0, 50.0):
                assert_safe(controller.compute_controls(
                    DetectionResult(True, bad, bad, confidence, curvature=curvature), 0.04))


@pytest.mark.parametrize("theme", [None, "dark", "light", "pink"])
def test_odd_frame_times_still_give_a_safe_command(theme):
    """Two frames with the same time stamp, a clock that jumps back, a stream frozen for 10 s."""
    controller = PIDController(PIDConfig()) if theme is None else live_controller(theme)
    for dt in (0.0, -1.0, 1e-9, 0.04, 10.0, 1e6):
        assert_safe(controller.compute_controls(DetectionResult(True, 0.3, 0.5, 1.0), dt))


@pytest.mark.parametrize("theme", ["dark", "light", "pink"])
def test_random_input_never_reverses_and_a_lost_lane_always_stops(theme):
    rng = np.random.default_rng(7)
    controller = live_controller(theme)
    for _ in range(3000):
        controller_input = DetectionResult(bool(rng.random() < 0.8), *rng.uniform(-1, 1, 2), rng.uniform(0, 1),
                                           curvature=rng.uniform(-1, 1))
        assert_safe(controller.compute_controls(controller_input, rng.uniform(0.0, 0.2)))
    for _ in range(int(2.0 / 0.04)):  # whatever happened before: 2 s without a lane
        command = controller.compute_controls(DetectionResult.lost(), 0.04)
    assert command.speed == 0.0 and command_to_bytes(command, RCConfig())[1] == THROTTLE_STOP


def test_a_lane_that_flickers_every_frame_does_not_swing_the_wheel():
    controller = live_controller("light")
    commands = [controller.compute_controls(DetectionResult(True, 0.05, 0.05, 1.0) if i % 2 else DetectionResult.lost(),
                                            0.04) for i in range(200)]
    assert all(abs(c.wheel_percent - 50.0) < 10.0 for c in commands)


# ------------------------------------------------------------------ the loop
class ListSource(FileVideoSource):
    """Frames from a list; an exception in the list is raised instead of returned."""

    def __init__(self, items):
        self.items, self.index = list(items), 0

    def read_frame(self):
        if self.index >= len(self.items):
            return None
        item = self.items[self.index]
        self.index += 1
        if isinstance(item, Exception):
            raise item
        return FramePacket(item, self.index - 1, (self.index - 1) / 25.0)

    def get_fps(self):
        return 25.0

    def is_active(self):
        return self.index < len(self.items)

    def release(self):
        pass


def test_a_source_without_frames_ends_cleanly_with_the_car_stopped(tmp_path):
    car = MockActuator()
    stats = AutonomousLoop(ListSource([]), make_detector("dark"), PIDController(), car, OverlayRenderer(),
                           DataLogger(str(tmp_path), fps=25.0)).run()
    assert stats.frames == 0 and car.stopped
    assert (tmp_path / "log.csv").read_text().strip() == "time,frame,wheel,speed"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_camera_that_dies_mid_race_stops_the_car_and_keeps_the_recording(tmp_path, asynchronous):
    car, road = MockActuator(), make_road_frame()
    loop = AutonomousLoop(ListSource([road] * 5 + [ConnectionError("WiFi lost")]), make_detector("dark"), PIDController(),
                          car, OverlayRenderer(), DataLogger(str(tmp_path), fps=25.0), async_post=asynchronous)
    with pytest.raises(ConnectionError):
        loop.run()
    assert car.stopped and car.last.speed == 0.0
    assert len((tmp_path / "log.csv").read_text().splitlines()) == 1 + 5


def test_every_extreme_image_in_one_race_is_logged_and_never_driven_on(tmp_path):
    frames = [cv2.resize(f, (640, 360)) for f in BAD_FRAMES.values() for _ in range(4)]
    car = MockActuator()
    AutonomousLoop(ListSource(frames), make_detector("light", "car"), live_controller("light"), car, OverlayRenderer(),
                   DataLogger(str(tmp_path), fps=25.0)).run()
    rows = list(csv.DictReader(open(tmp_path / "log.csv", encoding="utf-8")))
    assert len(rows) == len(frames) and all(c.speed == 0.0 for c in car.history)


# ------------------------------------------------------------------ video files
def write_clip(path, frames=8, size=(320, 180), fps=25.0):
    writer = VideoWriter(str(path), fps)
    for _ in range(frames):
        writer.write(cv2.resize(make_road_frame(), size))
    writer.release()
    return path


def replay(path, out, *extra):
    code = main.main(["video-overlay", "--input", str(path), "--out", str(out), "--track-theme", "dark", *extra])
    log = out / "log.csv"
    return code, list(csv.DictReader(open(log, encoding="utf-8"))) if log.is_file() else None


def frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


@pytest.mark.parametrize("content", [b"", b"this is a text file, not a video", bytes(range(256)) * 40],
                         ids=["empty file", "text file", "random bytes"])
def test_a_file_that_is_not_a_video_is_an_error_message_not_a_crash(tmp_path, capsys, content):
    (tmp_path / "bad.mp4").write_bytes(content)
    code, rows = replay(tmp_path / "bad.mp4", tmp_path / "out")
    assert code == 1 and rows is None and "cannot open video" in capsys.readouterr().err


def test_a_missing_file_and_a_folder_are_error_messages(tmp_path, capsys):
    for path in (tmp_path / "nope.mp4", tmp_path):
        assert replay(path, tmp_path / "out")[0] == 1
    assert "cannot open video" in capsys.readouterr().err


@NEEDS_FFMPEG
@pytest.mark.parametrize("name, frames, size, fps", [
    ("one frame.mp4", 1, (320, 180), 25.0), ("סרטון נהיגה.mp4", 8, (320, 180), 25.0), ("portrait.mp4", 8, (180, 320), 25.0),
    ("slow.mp4", 8, (320, 180), 5.0), ("fast.mp4", 8, (320, 180), 120.0), ("tiny.mp4", 8, (32, 18), 25.0),
], ids=["one frame", "Hebrew name with a space", "portrait", "5 fps", "120 fps", "32x18 pixels"])
def test_unusual_videos_are_replayed_frame_for_frame(tmp_path, name, frames, size, fps):
    code, rows = replay(write_clip(tmp_path / name, frames, size, fps), tmp_path / "out")
    assert code == 0 and len(rows) == frames
    assert frame_count(tmp_path / "out" / "overlay.mp4") == frame_count(tmp_path / "out" / "original.mp4") == frames
    assert [float(r["time"]) for r in rows] == pytest.approx([i / fps for i in range(frames)], abs=2e-3)
    assert all(0 <= float(r["wheel"]) <= 100 and 0 <= float(r["speed"]) <= 100 for r in rows)


@NEEDS_FFMPEG
def test_a_video_cut_off_in_the_middle_keeps_video_and_csv_in_sync(tmp_path):
    """A phone that ran out of battery: the frames that can be decoded are processed, no more, no less."""
    whole = write_clip(tmp_path / "whole.mp4", 60, (640, 360)).read_bytes()
    (tmp_path / "cut.mp4").write_bytes(whole[: int(len(whole) * 0.7)])
    code, rows = replay(tmp_path / "cut.mp4", tmp_path / "out")
    assert code in (0, 1)
    if rows:
        assert len(rows) <= 60 and len(rows) == frame_count(tmp_path / "out" / "overlay.mp4")


# ------------------------------------------------------------------ simulator
def test_a_car_that_starts_far_off_the_track_stops_instead_of_wandering():
    sim = make_simulator(Scenario("oval", 5.0))
    sim.state.x, sim.state.y = 5.0, 5.0
    stats = AutonomousLoop(SimVideoSource(sim, 5.0), CVLaneDetector(), PIDController(), SimActuator(sim)).run()
    assert stats.lost_frames == stats.frames and stats.speeds[-1] == 0.0 and sim.stats.laps == 0


def race_with_noise(level, seconds):
    sim = make_simulator(Scenario("oval", seconds, noise=level, seed=3))
    stats = AutonomousLoop(SimVideoSource(sim, seconds), CVLaneDetector(), PIDController(), SimActuator(sim)).run()
    return sim.stats, stats


def test_a_lap_is_still_completed_with_twice_the_benchmark_noise():
    race, _ = race_with_noise(2.0, 15.0)
    assert race.laps >= 1 and race.off_track_events == 0


@pytest.mark.parametrize("level", [3.0, 5.0])
def test_a_camera_too_noisy_to_read_stops_the_car_instead_of_leaving_the_track(level):
    """The limit of the vision: too noisy for a full lap (3x) or for any lane at all (5x)."""
    race, stats = race_with_noise(level, 8.0)
    assert race.off_track_events == 0 and stats.lost_frames > stats.frames / 2


def test_a_blackout_in_the_simulator_stops_the_car_and_it_drives_on_afterwards():
    """The camera goes black for 2 s in the middle of a lap (a hand over the lens)."""
    sim = make_simulator(Scenario("oval", 12.0))
    source = SimVideoSource(sim, 12.0)
    read, speeds = source.read_frame, []

    def blackout():
        packet = read()
        if packet is not None and 4.0 <= packet.timestamp < 6.0:
            packet = FramePacket(np.zeros_like(packet.image), packet.index, packet.timestamp)
        return packet

    source.read_frame = blackout
    AutonomousLoop(source, CVLaneDetector(), PIDController(), SimActuator(sim),
                   on_frame=lambda p, d, c: speeds.append((p.timestamp, d.found, c.speed))).run()
    dark = [s for t, found, s in speeds if 5.0 <= t < 6.0]
    assert dark and max(dark) == 0.0
    assert any(found and s > 0 for t, found, s in speeds if t > 6.2)


def test_steering_center_is_the_center_byte():
    from src.models.data_models import ControlCommand
    assert command_to_bytes(ControlCommand.stop(), RCConfig()) == (CENTER, THROTTLE_STOP)
