"""The simulator in other colours: the default is untouched, and a skin never reaches the car's camera."""

import numpy as np
import pytest

from src.actuators.actuators import ByteMappedSimActuator
from src.control.pid_controller import PIDController
from src.engine.autonomous_loop import AutonomousLoop
from src.engine.benchmark import Scenario, make_simulator
from src.io.video_sources import SimVideoSource
from src.simulation.palette import DEFAULT_PALETTE, PALETTES, ColorSimulator, Palette, mat_palette
from src.simulation.track import Track, TrackColors
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig


@pytest.mark.parametrize("noise", [0.0, 1.0])
def test_without_a_palette_it_is_the_plain_simulator_and_a_skin_changes_only_the_view(noise):
    plain = make_simulator(Scenario("playmat", noise=noise, seed=3))
    coloured = ColorSimulator(plain.track, noise=plain.noise)
    for step in range(6):
        if step == 3:
            coloured.paint(PALETTES["arcade"][1])
        a, b = plain.render(), coloured.render()
        assert np.array_equal(a, b)  # what the car sees, noise and glare included
        assert np.array_equal(coloured.view, b) == (step < 3)
        for sim in (plain, coloured):
            sim.state.x += 0.05
            sim.state.yaw += 0.1


def test_the_camera_can_be_shown_the_colours_and_shown_the_mat_again():
    sim = ColorSimulator(Track.oval())
    mat = sim.render()
    sim.paint(PALETTES["pink"][1], camera_sees=True)
    pink = sim.render()
    assert not np.array_equal(pink, mat) and np.array_equal(sim.view, pink)
    road = pink[-20, 200]  # beside the center line: pink sheet
    assert road[2] > 200 and road[1] < 180
    sim.paint(mat_palette(), camera_sees=True)
    assert np.array_equal(sim.render(), mat)


@pytest.mark.parametrize("name", list(PALETTES))
def test_our_own_track_is_driven_cleanly_in_every_colour(name):
    """As on the website: with any skin; and in the real tracks' colours also when the camera sees them.
    White is the hard one for the camera (white road, white surroundings): clean up to 0xE0, not at 0xFF."""
    for camera_sees in [False] + [True] * (name in ("mat", "white", "pink")):
        palette = PALETTES[name][1]
        sim = ColorSimulator(Track.board())
        sim.paint(palette, camera_sees=camera_sees)
        detector = CVLaneDetector(LaneDetectorConfig().with_theme(palette.theme if camera_sees else "dark"))
        actuator = ByteMappedSimActuator(sim)
        if camera_sees and name == "white":
            actuator.set_throttle_range(max_throttle=0xE0)
        AutonomousLoop(source=SimVideoSource(sim, duration_s=16), detector=detector, controller=PIDController(),
                       actuator=actuator).run()
        assert sim.stats.clean_laps == sim.stats.laps >= 2 and sim.stats.off_track_events == 0


def test_palettes_are_checked_and_the_mats_colours_are_the_default():
    good = PALETTES["night"][1].as_dict()
    assert Palette.from_dict(good) == PALETTES["night"][1]
    for bad in (None, {}, {**good, "road": "red"}, {**good, "road": "#12345"}, {**good, "theme": "auto"}):
        with pytest.raises(ValueError):
            Palette.from_dict(bad)
    track = Track.oval()
    assert np.array_equal(track.texture(300)[0], track.texture(300, TrackColors.mat())[0])


def test_the_default_look_is_the_real_pink_track_black_lines_and_nothing_else():
    colours = PALETTES[DEFAULT_PALETTE][1].track_colors()
    texture = Track.playmat().texture(300, colours)[0].reshape(-1, 3).astype(int)
    pink, black = np.array(colours.ground), np.array(colours.line)
    along = (texture - pink) @ (black - pink) / ((black - pink) @ (black - pink))  # 0 pink .. 1 black
    off = np.abs(texture - pink - along[:, None] * (black - pink)).max(axis=1)     # road grain, no third colour
    assert (off < 40).all() and 0.005 < (along > 0.8).mean() < 0.1 and (along < 0.2).mean() > 0.85
