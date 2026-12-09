"""Track colour themes: the light theme (white road, black dashes), auto locking, and the
guarantee that the dark theme (the original play-mat) behaves exactly as before."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from main import build_parser, load_vision
from src.io.video_sources import FileVideoSource
from src.vision.calibrator import config_from_sliders, resolve_theme, sliders_from_config
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig

MAT_BGR = (172, 165, 158)    # bluish-grey white mat, HSV ~ (100, 20, 170) like white_track.mp4
FLOOR_BGR = (45, 55, 60)     # dark wooden floor (V ~60)
BLACK_BGR = (12, 12, 12)
WHITE_TRACK = Path(__file__).resolve().parents[1] / "videos" / "white_track.mp4"


def make_light_frame(center_shift: float = 0.0, width: int = 640, height: int = 360,
                     dashes: bool = True, mat_rows: float = 0.5) -> np.ndarray:
    """White mat (from ``1 - mat_rows`` of the height down) on a dark floor, with a lane
    bounded by solid black edge lines, a black dashed center line and a black marking
    of another track part outside the left edge line."""
    img = np.full((height, width, 3), FLOOR_BGR, np.uint8)
    img[: int(height * 0.45)] = (200, 215, 225)  # white-ish wall above the horizon
    top_y = int(height * (1 - mat_rows))
    img[top_y:] = MAT_BGR
    cx_b, cx_t = width / 2 * (1 + center_shift), width / 2 * (1 + center_shift * 0.3)
    hb, ht = width * 0.30, width * 0.05

    def x_at(y, side):  # edge (side=-1/+1) or center (0) x at row y
        f = (y - top_y) / (height - top_y)
        return (cx_t + (cx_b - cx_t) * f) + side * (ht + (hb - ht) * f)

    for side in (-1, 1):
        cv2.line(img, (int(x_at(top_y, side)), top_y), (int(x_at(height, side)), height), BLACK_BGR, 4)
    # another track part outside the left edge: a long curved line, like on the real mat
    cv2.ellipse(img, (int(x_at(height, -1)) - 40, height - 20), (140, 70), 0, 180, 300, BLACK_BGR, 4)
    if dashes:
        for k in range(5):
            y0 = top_y + (height - top_y) * (k / 5 + 0.03)
            y1 = y0 + (height - top_y) / 12
            cv2.line(img, (int(x_at(y0, 0)), int(y0)), (int(x_at(y1, 0)), int(y1)), BLACK_BGR,
                     max(2, int(2 + 6 * k / 4)))
    return img


def light() -> CVLaneDetector:
    return CVLaneDetector(LaneDetectorConfig(track_theme="light"))


# ------------------------------------------------------------------ light theme
def test_light_centered_lane_gives_small_offset():
    result = light().detect(make_light_frame(0.0))
    assert result.found
    assert abs(result.offset) < 0.1 and abs(result.lookahead_offset) < 0.1


@pytest.mark.parametrize("shift", [-0.35, 0.35])
def test_light_offset_sign_follows_lane_position(shift):
    result = light().detect(make_light_frame(shift))
    assert result.found and np.sign(result.offset) == np.sign(shift)


def test_light_line_rides_on_the_black_dashes_not_the_edge_lines():
    frame = make_light_frame(0.2)
    result = light().detect(frame)
    assert result.found
    bottom_x = result.center_points[-1][0]
    dash_x = 640 / 2 * 1.2  # the center line at the bottom of the frame
    assert abs(bottom_x - dash_x) < 25


def test_light_dash_mask_ignores_solid_edge_lines_and_outer_markings():
    frame = make_light_frame(0.0)
    det = light()
    dashes, y0 = det.dash_mask(frame)
    ys, xs = np.nonzero(dashes)
    assert len(xs) > 0
    scale = 640 / dashes.shape[1]
    # every accepted dash pixel lies near the center line, none on the edges (x ~ 128 / 512
    # at the bottom) or on the outer marking on the left
    assert np.all(np.abs(xs * scale - 320) < 60)


def test_light_white_surface_without_dashes_is_lost():
    """A plain white surface (wall, paper, ceiling) is not trusted as a lane."""
    assert not light().detect(make_light_frame(0.0, dashes=False)).found


def test_light_little_white_in_view_is_lost():
    """Camera not on the mat: white covers only a sliver of the ROI (hand-held shots)."""
    frame = make_light_frame(0.0, mat_rows=0.12)
    assert not light().detect(frame).found


@pytest.mark.parametrize("theme", ["light", "auto", "dark"])
def test_all_dark_frames_are_lost(theme):
    det = CVLaneDetector(LaneDetectorConfig(track_theme=theme))
    assert not det.detect(np.zeros((360, 640, 3), np.uint8)).found
    assert not det.detect(np.full((360, 640, 3), FLOOR_BGR, np.uint8)).found


def test_dark_theme_does_not_see_a_light_track(road_frame):
    assert not CVLaneDetector(LaneDetectorConfig(track_theme="dark")).detect(make_light_frame()).found
    assert not light().detect(road_frame(0.0)).found  # and vice versa


def test_unknown_theme_raises():
    with pytest.raises(ValueError):
        CVLaneDetector(LaneDetectorConfig(track_theme="neon"))


# ------------------------------------------------------------------ auto
def test_auto_locks_light_after_the_voting_frames_and_never_flips(road_frame):
    det = CVLaneDetector(LaneDetectorConfig(track_theme="auto", auto_theme_frames=5))
    for _ in range(5):
        det.detect(make_light_frame(0.0))
    assert det.theme == "light" and det.theme_locked
    for _ in range(10):  # the camera now sees a navy road (or a dark hand-held shot)
        det.detect(road_frame(0.0))
    assert det.theme == "light"
    assert "auto: 5/5" in det.theme_summary() and "locked" in det.theme_summary()


def test_auto_majority_vote_ignores_a_few_odd_frames(road_frame):
    det = CVLaneDetector(LaneDetectorConfig(track_theme="auto", auto_theme_frames=5))
    for frame in [road_frame(0.0), make_light_frame(), make_light_frame(), road_frame(0.0), make_light_frame()]:
        det.detect(frame)
    assert det.theme == "light"


def test_auto_on_the_dark_play_mat_is_identical_to_dark(road_frame):
    """Regression: auto on the original mat returns exactly what the dark theme returns."""
    frames = [road_frame(s) for s in (0.0, 0.1, 0.25, -0.2, 0.4, 0.05)] * 6
    dark = CVLaneDetector(LaneDetectorConfig(track_theme="dark"))
    auto = CVLaneDetector(LaneDetectorConfig(track_theme="auto"))
    for frame in frames:
        assert auto.detect(frame) == dark.detect(frame)
    assert auto.theme == "dark"


def test_default_config_is_the_dark_theme():
    assert LaneDetectorConfig().track_theme == "dark"


# ------------------------------------------------------------------ CLI + calibration
@pytest.mark.parametrize("mode", ["video-overlay", "live", "calibrate"])
def test_cli_track_theme_flag(mode, tmp_path):
    extra = ["--input", "x.mp4"] if mode == "video-overlay" else []
    parse = build_parser().parse_args
    assert load_vision(parse([mode, *extra])).track_theme == "auto"  # default
    assert load_vision(parse([mode, *extra, "--track-theme", "light"])).track_theme == "light"
    path = str(tmp_path / "v.json")
    LaneDetectorConfig(track_theme="light").save(path)
    assert load_vision(parse([mode, *extra, "--vision-config", path])).track_theme == "light"  # JSON keeps it
    assert load_vision(parse([mode, *extra, "--vision-config", path,
                              "--track-theme", "dark"])).track_theme == "dark"  # the flag wins


def test_light_sliders_edit_the_white_road_range():
    base = LaneDetectorConfig(track_theme="light")
    assert sliders_from_config(base) == (*base.light_lower, *base.light_upper, 55)
    cfg = config_from_sliders(base, (0, 0, 120, 179, 60, 255, 50))
    assert cfg.light_lower == (0, 0, 120) and cfg.light_upper == (179, 60, 255)
    assert cfg.asphalt_lower == base.asphalt_lower  # the dark range is untouched


def test_calibration_resolves_auto_and_saves_the_theme(tmp_path):
    class Frames:
        def __init__(self):
            self.n = 0

        def read_frame(self):
            from src.models.data_models import FramePacket
            self.n += 1
            return FramePacket(image=make_light_frame(), index=self.n, timestamp=self.n / 25)

    cfg = resolve_theme(LaneDetectorConfig(track_theme="auto", auto_theme_frames=3), Frames())
    assert cfg.track_theme == "light"
    path = str(tmp_path / "calibrated.json")
    cfg.save(path)
    assert LaneDetectorConfig.load(path).track_theme == "light"


# ------------------------------------------------------------------ the real video
def _found_in(start: int, end: int, theme: str = "light") -> np.ndarray:
    source = FileVideoSource(str(WHITE_TRACK))
    det, found = CVLaneDetector(LaneDetectorConfig(track_theme=theme)), []
    while (packet := source.read_frame()) is not None and packet.index <= end:
        result = det.detect(packet.image)
        if packet.index >= start:
            found.append(result.found)
    source.release()
    return np.array(found)


@pytest.mark.skipif(not WHITE_TRACK.exists(), reason="videos/white_track.mp4 not present")
def test_white_track_video_straight_and_s_curve_are_found():
    found = _found_in(0, 380, theme="auto")
    assert found[:216].mean() > 0.95   # straight
    # S-curve (~94 %): a few frames where the scanlines cannot lock onto a dash are reported
    # lost on purpose rather than following the thick edge line.
    assert found[216:].mean() > 0.90


@pytest.mark.skipif(not WHITE_TRACK.exists(), reason="videos/white_track.mp4 not present")
def test_white_track_hand_held_section_is_lost():
    assert _found_in(695, 765).mean() < 0.05  # camera lifted off the mat: no hallucinated line
