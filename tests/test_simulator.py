"""Unit tests for the track, the car physics, off-track detection and FPV rendering."""

import math

import numpy as np
import pytest

from src.models.data_models import ControlCommand
from src.simulation.fpv_simulator import CameraConfig, FPVSimulator, NoiseConfig
from src.simulation.track import Track


def drive(sim, cmd, seconds, dt=0.04):
    sim.apply_command(cmd)
    for _ in range(int(seconds / dt)):
        sim.step(dt)


@pytest.mark.parametrize("name", ["board", "oval", "stadium", "bean", "playmat", "random:5"])
def test_tracks_are_closed_and_drivable(name):
    track = Track.by_name(name)
    assert 2.0 < track.length < 12.0  # a play-mat sized track
    assert track.min_turn_radius() > 0.13  # the car's own minimum radius is ~0.09 m
    assert np.linalg.norm(track.points[0] - track.points[-1]) < 0.05


def test_playmat_has_sharp_turns_in_both_directions():
    track = Track.by_name("playmat")
    left, right = track.turn_angles_deg(min_curvature=1 / 0.35)
    assert left > 360 and right > 200  # four 90 deg lefts + a left hairpin; a right hairpin + chicane
    assert track.min_turn_radius() == pytest.approx(0.22, abs=0.01)  # the two hairpins
    assert np.linalg.norm(track.points[0] - track.points[-1]) < 0.01  # closes exactly


def test_board_is_our_own_white_board():
    """100 x 70 cm, traced from the race video: every bend has a 13.4 cm radius; driven counter-clockwise."""
    track = Track.by_name("board")
    outer = np.ptp(track.points, axis=0) + track.road_width
    assert outer[0] < 0.70 and 0.90 < outer[1] < 1.00  # the whole road fits on the board
    assert track.min_turn_radius() == pytest.approx(0.134, abs=0.005)
    left, right = track.turn_angles_deg(min_curvature=1 / 0.2)
    assert left == pytest.approx(540, abs=10) and right == pytest.approx(180, abs=10)
    assert np.linalg.norm(track.points[0] - track.points[-1]) < 0.01  # closes exactly


def test_preset_loops_only_turn_left():
    """Why playmat exists: the older presets never test right-hand curves."""
    for name in ("oval", "stadium", "bean"):
        assert Track.by_name(name).turn_angles_deg(min_curvature=1.0)[1] == 0.0  # no right curve < 1 m radius


def test_curvature_sign_flips_when_the_track_is_mirrored():
    track = Track.playmat()
    mirrored = Track(track.points * [1, -1])
    left, right = track.turn_angles_deg()
    m_left, m_right = mirrored.turn_angles_deg()
    assert m_left == pytest.approx(right, rel=0.02) and m_right == pytest.approx(left, rel=0.02)


def test_kerbs_are_drawn_only_when_enabled():
    def red_pixels(track):
        img = track.texture(px_per_m=300)[0].astype(int)
        return int(((img[..., 2] > 150) & (img[..., 1] < 90) & (img[..., 0] < 90)).sum())

    assert red_pixels(Track.playmat()) > 500
    assert red_pixels(Track.oval()) == 0  # existing tracks render exactly as before


def test_track_json_roundtrip(tmp_path):
    path = str(tmp_path / "t.json")
    Track.oval().to_json(path)
    loaded = Track.from_json(path)
    assert loaded.length == pytest.approx(Track.oval().length, rel=0.02)


def test_unknown_track_name_raises():
    with pytest.raises(ValueError):
        Track.by_name("nurburgring")


def test_car_drives_straight_forward():
    sim = FPVSimulator(Track.stadium())
    x0, y0 = sim.state.x, sim.state.y
    drive(sim, ControlCommand(wheel=0, speed=50), 1.0)
    moved = math.hypot(sim.state.x - x0, sim.state.y - y0)
    assert 0.25 < moved < 0.42  # 50% of 0.8 m/s for 1 s, minus the acceleration lag


def test_positive_wheel_turns_right():
    sim = FPVSimulator(Track.stadium())
    yaw0 = sim.state.yaw
    drive(sim, ControlCommand(wheel=60, speed=40), 0.5)
    assert sim.state.yaw < yaw0  # clockwise = right turn


def test_zero_speed_does_not_move():
    sim = FPVSimulator(Track.oval())
    x0 = sim.state.x
    drive(sim, ControlCommand(wheel=100, speed=0), 1.0)
    assert sim.state.x == pytest.approx(x0)


def test_off_track_is_detected_and_counted_once():
    sim = FPVSimulator(Track.stadium())
    assert not sim.is_off_track
    drive(sim, ControlCommand(wheel=100, speed=60), 2.0)
    assert sim.is_off_track or sim.stats.off_track_events >= 1
    assert sim.stats.off_track_events >= 1
    events = sim.stats.off_track_events
    drive(sim, ControlCommand(wheel=0, speed=0), 0.5)  # stays off: no new events
    assert sim.stats.off_track_events == events


def test_lap_is_counted_when_following_the_centerline():
    """Teleport the car along the center line: one full loop = one clean lap."""
    track = Track.oval()
    sim = FPVSimulator(track)
    for i in list(range(0, len(track.points), 5)) + [0, 5]:
        sim.state.x, sim.state.y = track.points[i]
        sim._update_race(0.05)
    assert sim.stats.laps == 1
    assert sim.stats.clean_laps == 1
    assert sim.stats.off_track_events == 0


def test_driving_backwards_does_not_count_laps():
    track = Track.oval()
    sim = FPVSimulator(track)
    for i in list(range(len(track.points) - 1, -1, -5)) + [0]:
        sim.state.x, sim.state.y = track.points[i]
        sim._update_race(0.05)
    assert sim.stats.laps == 0


def test_render_shape_and_horizon_split():
    cam = CameraConfig(width=320, height=180)
    frame = FPVSimulator(Track.oval(), camera=cam).render()
    assert frame.shape == (180, 320, 3) and frame.dtype == np.uint8
    top, bottom = frame[:40].mean(axis=(0, 1)), frame[-40:, 140:180].mean(axis=(0, 1))
    assert top.mean() > 150      # bright wall
    assert bottom.mean() < 100   # dark asphalt right in front of the car
    assert bottom[0] > bottom[2]  # navy: more blue than red (BGR)


def test_render_changes_when_car_moves():
    sim = FPVSimulator(Track.oval())
    a = sim.render()
    drive(sim, ControlCommand(wheel=0, speed=80), 0.5)
    assert np.abs(a.astype(int) - sim.render().astype(int)).mean() > 1.0


def test_noise_is_reproducible_and_bounded():
    noise = NoiseConfig(pixel_sigma=10, brightness_jitter=0.3, glare_probability=1.0, seed=3)
    a = FPVSimulator(Track.oval(), noise=noise).render()
    b = FPVSimulator(Track.oval(), noise=noise).render()
    assert np.array_equal(a, b)
    assert a.min() >= 0 and a.max() <= 255
