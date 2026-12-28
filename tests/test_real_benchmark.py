"""The referee tools for the real car: laps counted from a top-down video, and the per-run benchmark."""

import csv
import json

import cv2
import numpy as np
import pytest

from src.dashboard.media import find_ffmpeg
from src.engine import lap_counter, real_benchmark
from src.engine.lap_counter import gate_crossings, lap_report
from src.io.video_writer import VideoWriter
from src.runs import archive
from tests.test_run_archive import make_run


def circle(laps, lap_s=10.0, dt=0.1, clockwise=True, start=0.0):
    t = np.arange(0.0, laps * lap_s + 1e-9, dt)
    angle = 2 * np.pi * (t / lap_s + start) * (1 if clockwise else -1)
    return np.column_stack([t, 300 + 200 * np.cos(angle), 300 + 200 * np.sin(angle)])


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("clockwise", [True, False])
def test_laps_are_counted_in_both_directions_and_on_either_straight(side, clockwise):
    report = lap_report(gate_crossings(circle(5.2, clockwise=clockwise, start=0.9), side))
    assert report["laps"] in (4, 5) and report["lap_times_s"] == pytest.approx([10.0] * report["laps"], abs=0.05)
    assert report["pace_laps_per_min"] == pytest.approx(6.0, abs=0.05)


def test_an_unfinished_lap_and_a_car_standing_on_the_line_are_not_laps():
    assert lap_report(gate_crossings(circle(0.9, start=0.9), "right"))["laps"] == 0
    parked = np.column_stack([np.arange(0, 60, 0.1), np.full(600, 500.0), 300 + np.random.default_rng(0).normal(0, 3, 600)])
    wobble = np.vstack([circle(1.0, start=0.5), parked + [10.1, 0, 0]])
    assert lap_report(gate_crossings(wobble, "right"))["laps"] <= 1


def test_no_path_at_all_is_zero_laps():
    for path in (np.empty((0, 3)), np.array([[0.0, 1.0, 1.0]])):
        report = lap_report(gate_crossings(path, "right"))
        assert report["laps"] == 0 and report["best_lap_s"] is None and report["laps_in_race"] == 0


def test_only_laps_finished_within_the_race_count():
    report = lap_report([0.5 + 9.0 * i for i in range(8)], race_s=60.0)
    assert report["laps"] == 7 and report["laps_in_race"] == 6


def test_the_car_is_followed_in_a_video_from_a_moving_hand(tmp_path):
    """Two laps of a yellow car on a pink sheet, filmed by a camera that drifts and shakes."""
    rng = np.random.default_rng(1)
    world = np.full((760, 760, 3), (120, 120, 120), np.uint8)
    cv2.rectangle(world, (90, 90), (670, 670), (180, 105, 255), -1)
    for _ in range(160):  # texture to register on: the lines and scratches of the real sheet
        a = rng.integers(100, 660, 2)
        cv2.line(world, tuple(map(int, a)), tuple(map(int, a + rng.integers(-40, 40, 2))), (30, 30, 30), 3)
    writer = VideoWriter(str(tmp_path / "top.mp4"), 25.0)
    for i in range(250):
        frame, angle = world.copy(), 2 * np.pi * (i / 120 - 0.1)
        x, y = 380 + 200 * np.cos(angle), 380 + 200 * np.sin(angle)
        cv2.rectangle(frame, (int(x) - 14, int(y) - 14), (int(x) + 14, int(y) + 14), (0, 200, 250), -1)
        dx, dy = 40 + int(20 * np.sin(i / 30)), 40 + int(20 * np.cos(i / 40))
        writer.write(frame[dy:dy + 640, dx:dx + 640])
    writer.release()
    path, track, seconds = lap_counter.trace(str(tmp_path / "top.mp4"), "pink")
    report = lap_report(gate_crossings(path, "right"))
    assert seconds == pytest.approx(10.0, abs=0.1) and track.shape[1] == lap_counter.WIDTH
    assert report["laps"] == 1 and report["best_lap_s"] == pytest.approx(4.8, abs=0.1)
    assert lap_counter.draw_path(track, path, "test").shape == track.shape


def test_a_missing_clip_is_reported():
    with pytest.raises(FileNotFoundError):
        lap_counter.trace("nope.mp4")


@pytest.mark.skipif(find_ffmpeg() is None, reason="no ffmpeg (imageio-ffmpeg) installed")
def test_real_benchmark_flags_a_run_whose_video_and_csv_differ(tmp_path, monkeypatch):
    for name, frames in (("2026-01-01_10-00-00_light_0x95", 30), ("2026-01-01_11-00-00_light_0x95", 29)):
        run = make_run(tmp_path / "runs" / name)
        for video in ("original.mp4", "overlay.mp4"):
            writer = VideoWriter(str(run / video), 25.0)
            for i in range(frames):
                writer.write(np.full((90, 160, 3), i, np.uint8))
            writer.release()
        archive.write_meta(run, {"run_id": name, "video_fps": 25.0, "resolved": {"track_theme": "light"}})
    monkeypatch.setattr("sys.argv", ["real_benchmark", "--runs-dir", str(tmp_path / "runs"), "--out", str(tmp_path / "out")])
    real_benchmark.main()
    rows = list(csv.DictReader(open(tmp_path / "out" / "real_runs.csv", encoding="utf-8")))
    assert [r["synced"] for r in rows] == ["True", "False"]
    summary = json.loads((tmp_path / "out" / "real_runs.json").read_text())
    assert summary["not_synced"] == ["2026-01-01_11-00-00_light_0x95"] and summary["by_theme"]["light"]["runs"] == 2
