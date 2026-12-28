"""The drawn lane borders stay on their painted lines when the per-frame trace hops (display only).

Clips (12 frames each, rows 200-359 of the 640x360 recording, stacked): the worst border jumps of two
runs of 2026-12-28. Hard track, 17-29-04 (live throttle 0x92-0x93), frames 1960-1971; easy track,
17-31-54 (0x94-0x95), frames 1428-1439. In both the trace takes another line for a frame or two: the
borders drawn as traced leap by 150-300 px and back.
"""

from dataclasses import fields, replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from main import build_parser, load_vision
from src.control.pid_controller import PIDController, live_pid_config
from src.io.border_stabilizer import BorderStabilizer, SteadyBorders
from src.io.overlay_renderer import OverlayRenderer
from src.models.data_models import DetectionResult
from src.vision.cv_lane_detector import CVLaneDetector

DATA = Path(__file__).parent / "data"
CLIPS = ["pink_borders_hard_1960.jpg", "pink_borders_easy_1428.jpg"]
TOP, ROWS = 200, 160
H, W = 72, 160  # synthetic working image


def clip(name):
    strip = cv2.imdecode(np.fromfile(DATA / name, np.uint8), cv2.IMREAD_COLOR)  # (non-ASCII paths)
    for i in range(len(strip) // ROWS):
        frame = np.zeros((360, 640, 3), np.uint8)
        frame[TOP:] = strip[i * ROWS:(i + 1) * ROWS]
        yield frame


def detections(name):
    detector = CVLaneDetector(load_vision(build_parser().parse_args(["live", "--track-theme", "pink"])))
    return [detector.detect(frame) for frame in clip(name)]


def jump(a, b):
    """How far (px) the drawn line ``b`` strays from ``a`` or ``a`` from ``b``, its worst tenth aside."""
    masks = []
    for pts in (a, b):
        m = np.zeros((360, 640), np.uint8)
        if len(pts) >= 2:
            cv2.polylines(m, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, 255, 2)
        masks.append(m > 0)
    if min(m.sum() for m in masks) < 12:
        return 0.0
    far = [cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3) for m in masks]
    return max(np.percentile(far[0][masks[1]], 90), np.percentile(far[1][masks[0]], 90))


def worst(borders):
    return max(jump(a, b) for a, b in zip(borders, borders[1:]))


# ------------------------------------------------------------------ the two runs
@pytest.mark.parametrize("name", CLIPS)
def test_worst_live_jumps_are_steady_on_the_overlay(name):
    found = detections(name)
    assert all(d.found for d in found)
    renderer = OverlayRenderer()
    drawn = [renderer.steady_borders(d) for d in found]
    raw = [worst([d.left_points for d in found]), worst([d.right_points for d in found])]
    steady = [worst([left for left, _ in drawn]), worst([right for _, right in drawn])]
    assert min(raw) > 100  # what the trace does (the reason for this module)
    assert max(steady) < 60
    assert all(len(left) >= 2 and len(right) >= 2 for left, right in drawn)


@pytest.mark.parametrize("name", CLIPS)
def test_control_never_sees_the_borders(name):
    found = detections(name)
    renderer = OverlayRenderer()
    with_overlay, without = PIDController(live_pid_config()), PIDController(live_pid_config())
    for d in found:
        before = {f.name: getattr(d, f.name) for f in fields(d) if f.name != "borders"}
        line, sheet = d.borders.line.copy(), d.borders.sheet.copy()
        renderer.steady_borders(d)
        assert before == {k: getattr(d, k) for k in before}  # the detection is left as it was
        assert np.array_equal(line, d.borders.line) and np.array_equal(sheet, d.borders.sheet)
        bare = replace(d, borders=None, left_points=(), right_points=())
        assert with_overlay.compute_controls(d, 0.04) == without.compute_controls(bare, 0.04)


# ------------------------------------------------------------------ one border, step by step
def upright(x):
    return np.array([(x, y) for y in range(H - 1, 4, -4)], float)


def lines_at(*xs):
    """Distance to the nearest of some upright painted lines."""
    mask = np.ones((H, W), np.uint8)
    for x in xs:
        if 0 <= x < W:
            mask[:, int(x)] = 0
    return cv2.distanceTransform(mask, cv2.DIST_L2, 3) if mask.min() == 0 else np.full((H, W), 99.0, np.float32)


def middle(line):
    return float(np.median(line[:, 0]))


def test_a_hop_to_the_next_line_and_back_is_not_drawn():
    border, dist = BorderStabilizer(), lines_at(50, 100)
    for x in (50, 50, 100, 100, 50, 100, 50):
        assert middle(border.update(upright(x), True, dist)) == pytest.approx(50, abs=1.0)


def test_a_line_that_stays_is_taken_over():
    border, dist = BorderStabilizer(), lines_at(50, 100)
    border.update(upright(50), True, dist)
    shown = [middle(border.update(upright(100), True, dist)) for _ in range(border.confirm_on_line)]
    assert shown[-2] == pytest.approx(50, abs=1.0) and shown[-1] == pytest.approx(100, abs=1.0)


def test_no_lag_while_the_camera_turns():
    border = BorderStabilizer()
    for x in range(140, 20, -8):  # 8 px a frame = 200 px/s of the 320 px image: a full-lock corner
        shown = middle(border.update(upright(x), True, lines_at(x)))
    assert shown == pytest.approx(x, abs=1.5)


def test_a_hop_during_a_turn_stays_on_the_moving_line():
    border = BorderStabilizer()
    for i, x in enumerate(range(120, 40, -6)):
        traced = x + 45 if i in (6, 7) else x
        shown = middle(border.update(upright(traced), True, lines_at(x, x + 45)))
        assert shown == pytest.approx(x, abs=2.5)


def test_a_border_on_nothing_gives_way_at_once():
    border = BorderStabilizer()
    border.update(upright(30), True, lines_at(100))  # e.g. the bare floor
    assert middle(border.update(upright(100), True, lines_at(100))) == pytest.approx(100, abs=1.0)


def test_a_guess_does_not_move_a_border_in_view():
    border, dist = BorderStabilizer(), lines_at(50)
    border.update(upright(50), True, dist)
    for _ in range(20):
        assert middle(border.update(upright(57), False, dist)) == pytest.approx(50, abs=1.0)


def test_the_far_end_grows_step_by_step():
    border, dist = BorderStabilizer(), lines_at()
    border.update(upright(50)[:6], True, dist)
    tops = [border.update(upright(50), True, dist)[-1, 1] for _ in range(6)]
    steps = -np.diff(tops)
    assert (steps >= -1e-6).all() and steps.max() <= border.end_step + 1.0
    assert tops[-1] < tops[0]


def test_starts_afresh_after_the_lane_was_away():
    found = detections(CLIPS[0])
    borders, fresh = SteadyBorders(), SteadyBorders()
    borders.update(found[0].borders)
    for _ in range(borders.forget_after + 1):
        borders.missed()
    assert borders.update(found[6].borders) == fresh.update(found[6].borders)


def test_odd_borders_never_raise():
    """The overlay thread stops the run on an exception."""
    rng = np.random.default_rng(0)
    border = BorderStabilizer()
    for i in range(400):
        n = int(rng.integers(2, 30))
        pts = rng.uniform((-200, -40), (W + 200, H + 40), (n, 2))
        if i % 5 == 0:
            pts[:] = pts[0]  # no length at all
        shown = border.update(pts, bool(i % 3), lines_at(*rng.integers(0, W, i % 4)))
        assert np.isfinite(shown).all() and shown.shape[1] == 2


def test_lost_frames_draw_no_borders():
    assert OverlayRenderer().steady_borders(DetectionResult.lost()) == ((), ())
