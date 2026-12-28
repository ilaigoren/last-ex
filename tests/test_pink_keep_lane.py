"""Pink live detector, run 2026-12-28_13-46-25: at the lobe the trace hopped one line over in a single
frame - the lane's left border became the center line, the stop sign beside the lane its left border -
the offset fell from +0.86 to +0.06 and the wheel steered off the sheet. ``color_keep_lane`` keeps last
frame's line when the better-scoring trace lies past a border that line still sees.

tests/data/pink_stop_sign_hop.jpg: frames 238-240 of that run below row 210, stacked. The detector is
started from its state after frame 237 (lane widths and center line, logged from the replay).
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

import main
from src.vision.corridor_tracker import (AMBIGUOUS, DASH, NONE, SOLID, CorridorGeometry, CorridorTracker,
                                         Trace, TraceRow)
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig

FRAMES = Path(__file__).parent / "data" / "pink_stop_sign_hop.jpg"
WIDTHS = (2.121, 5.941, 2.033, 3.434)
LINE = [(71, 335.7), (65, 318.0), (59, 289.5), (53, 266.0), (47, 242.0), (41, 223.2), (35, 205.0),
        (29, 191.2), (23, 190.0)]
CUT, HEIGHT = 210, 360


def _detector(theme="pink", **overrides):
    det = CVLaneDetector(LaneDetectorConfig(**{**main.LIVE_CAMERA, **overrides}).with_theme(theme))
    det._corridor = CorridorTracker(CorridorGeometry(*WIDTHS))
    det._corridor_line = np.array(LINE, float)
    det._corridor_age = 0
    return det


def _offsets(**overrides):
    strip = cv2.imdecode(np.fromfile(FRAMES, np.uint8), cv2.IMREAD_COLOR)  # non-ASCII paths
    det, out = _detector(**overrides), []
    for part in np.split(strip, 3):
        frame = np.zeros((HEIGHT, 640, 3), np.uint8)
        frame[CUT:] = part
        result = det.detect(frame)
        assert result.found
        out.append(result.offset)
    return out


def test_the_stop_sign_does_not_take_the_lane():
    assert min(_offsets(color_keep_lane=False)) < 0.2  # the old trace: "on the center line"
    assert min(_offsets()) > 0.7                       # the car is far left of it, all three frames


def _trace(center, left=None, right=None, dash=None, left_kind=SOLID, n=24):
    """Vertical lines on n rows from the bottom; ``dash``: kind of the center line (None = not seen)."""
    return Trace([TraceRow(row=71.0 - 2 * i, center=center, left=left, right=right,
                           dash=center if dash is not None else None, dash_kind=dash if dash is not None else NONE,
                           left_kind=left_kind if left is not None else NONE,
                           right_kind=SOLID if right is not None else NONE) for i in range(n)])


@pytest.mark.parametrize("mirror", [False, True])
def test_a_hop_onto_a_tracked_border_is_refused_on_both_sides(mirror):
    stay = _trace(200.0, right=330.0, dash=DASH) if mirror else _trace(200.0, left=70.0, dash=DASH)
    hop = _trace(330.0 if mirror else 70.0, dash=AMBIGUOUS)
    assert _detector()._keeps_lane(stay, hop)


@pytest.mark.parametrize("stay, hop", [
    (_trace(200.0, left=70.0, dash=DASH), _trace(70.0, dash=DASH)),        # the new line has real dashes
    (_trace(200.0, left=70.0), _trace(70.0, dash=AMBIGUOUS)),              # no dashes on the old one
    (_trace(200.0, left=70.0, dash=SOLID), _trace(70.0, dash=AMBIGUOUS)),  # the old one follows a border
    (_trace(200.0, left=70.0, dash=DASH), _trace(160.0, dash=AMBIGUOUS)),  # still inside the same lane
    (_trace(200.0, dash=DASH), _trace(70.0, dash=AMBIGUOUS)),              # no border in between
])
def test_recovering_from_a_wrong_line_stays_possible(stay, hop):
    assert not _detector()._keeps_lane(stay, hop)


@pytest.mark.parametrize("theme, center", [("pink", 200.0), ("light", 70.0)])
def test_only_pink_keeps_the_lane(monkeypatch, theme, center):
    # The same two candidates: last frame's line, and a better-scoring one on its left border.
    det = _detector(theme)
    stay, hop = _trace(200.0, left=70.0, dash=DASH), _trace(70.0, left=-60.0, right=200.0, dash=AMBIGUOUS)
    for row in stay.rows[:4]:
        row.left_kind = DASH  # a doubtful frame (> 2 mismatches): the retries run
    assert hop.score() > stay.score()
    traces = iter([stay, hop])
    monkeypatch.setattr(det._corridor, "trace", lambda *a, **k: next(traces))
    crossings = [([70.0], [DASH], [1])] * len(stay.rows)  # one dash-sized blob: one retry
    rows = np.array([int(t.row) for t in stay.rows])
    assert det._corridor_trace(rows, crossings, 320, fresh=False).rows[0].center == center
