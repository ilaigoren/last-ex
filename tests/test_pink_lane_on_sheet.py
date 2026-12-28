"""Pink live detector, run 2026-12-28_15-59-26: off the lane's left side only the lane's left border is in
view, and the trace took it for the right one. The lane then lay on the bare floor beside the sheet and read
"nearly centered" with the car half a lane outside (first corner, frames 223-231; finger hairpin, from 651,
where the corner lock let go). ``color_lane_on_sheet`` puts such a lane on the border's sheet side.

tests/data/pink_lane_on_floor.jpg: frames 224-227 and 656-660 of that run below row 210, stacked. The
detector is started from its state one frame before each (lane widths and center line, from the replay).
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

import main
from src.vision.corridor_tracker import DASH, NONE, SOLID, CorridorGeometry, CorridorTracker, Trace, TraceRow
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig

FRAMES = Path(__file__).parent / "data" / "pink_lane_on_floor.jpg"
CUT, HEIGHT = 210, 360
CORNER = (slice(0, 4), (1.469, 5.599, 1.644, 26.519),
          [(71, 122.3), (69, 130.0), (67, 136.3), (65, 143.6), (63, 151.4), (61, 158.2), (59, 164.5), (57, 163.8),
           (55, 176.6), (53, 183.9), (51, 191.1), (49, 196.4), (47, 197.2), (45, 210.5), (43, 216.8), (41, 221.6),
           (39, 222.4), (37, 231.7)])
FINGER = (slice(4, 9), (1.646, 7.093, 1.939, -4.687),
          [(71, 146.5), (69, 146.0), (67, 148.5), (65, 154.5), (63, 152.0), (61, 157.9), (59, 163.3), (57, 170.1),
           (55, 175.0), (53, 175.9), (51, 186.3), (49, 192.1), (47, 198.5), (45, 203.9), (43, 208.3), (41, 213.2),
           (39, 219.0), (37, 227.9), (35, 230.8), (33, 252.7), (31, 253.5)])


def _detector(theme="pink", widths=CORNER[1], **overrides):
    det = CVLaneDetector(LaneDetectorConfig(**{**main.LIVE_CAMERA, **overrides}).with_theme(theme))
    det._corridor = CorridorTracker(CorridorGeometry(*widths))
    return det


def _offsets(case, **overrides):
    part, widths, line = case
    strip = cv2.imdecode(np.fromfile(FRAMES, np.uint8), cv2.IMREAD_COLOR)  # non-ASCII paths
    det = _detector(widths=widths, **overrides)
    det._corridor_line, det._corridor_age = np.array(line, float), 0
    out = []
    for rows in np.split(strip, 9)[part]:
        frame = np.zeros((HEIGHT, 640, 3), np.uint8)
        frame[CUT:] = rows
        result = det.detect(frame)
        assert result.found
        out.append(result.offset)
    return out


def test_the_lane_is_not_put_on_the_floor_in_the_first_corner():
    assert max(map(abs, _offsets(CORNER, color_lane_on_sheet=False))) < 0.1  # as driven: "on the line"
    assert min(_offsets(CORNER)) > 0.8                                       # the car is far left of it


def test_the_lane_comes_back_onto_the_sheet_in_the_finger_hairpin():
    assert max(map(abs, _offsets(FINGER, color_lane_on_sheet=False))) < 0.1
    assert min(_offsets(FINGER)[2:]) > 0.6                                   # within three frames


H, W = 72, 320


def _trace(center, dash=False, **borders):
    """Vertical lines on 20 rows; ``left`` / ``right``: border x."""
    return Trace([TraceRow(row=71.0 - 2 * i, center=center, dash=center if dash else None,
                           dash_kind=DASH if dash else NONE, **borders,
                           **{f"{side}_kind": SOLID for side in borders}) for i in range(20)])


def _sheet(from_x, to_x):
    sheet = np.zeros((H, W), np.uint8)
    sheet[:, from_x:to_x] = 255
    return sheet


@pytest.mark.parametrize("side, other, center, sheet, sign", [
    ("right", "left", 60.0, _sheet(150, W), 1),
    ("left", "right", 260.0, _sheet(0, 170), -1),
])
def test_a_border_with_its_lane_on_the_floor_changes_role_on_both_sides(side, other, center, sheet, sign):
    moved = _detector()._onto_sheet(_trace(center, **{side: 160.0}), sheet)
    for row in moved.rows:
        assert getattr(row, other) == 160.0 and getattr(row, side) is None
        assert (row.center - 160.0) * sign > 0


@pytest.mark.parametrize("trace, sheet", [
    (_trace(60.0, dash=True, right=160.0), _sheet(150, W)),   # real dashes: the lane is certain
    (_trace(60.0, left=10.0, right=160.0), _sheet(150, W)),   # both borders
    (_trace(60.0), _sheet(150, W)),                           # no border
    (_trace(60.0, right=160.0), _sheet(0, W)),                # the lane lies on the sheet
    (_trace(60.0, right=160.0), _sheet(0, 0)),                # floor on both sides
    (_trace(-40.0, right=30.0), _sheet(20, W)),               # the lane is out of view: no evidence
])
def test_any_other_trace_is_kept(trace, sheet):
    assert _detector()._onto_sheet(trace, sheet) is trace


@pytest.mark.parametrize("theme, calls", [("pink", True), ("light", False), ("dark", False)])
def test_only_pink_checks_the_sheet(monkeypatch, theme, calls):
    seen = []
    det = _detector(theme)
    monkeypatch.setattr(det, "_onto_sheet", lambda trace, sheet: seen.append(1) or trace)
    frame = np.full((HEIGHT, 640, 3), (200, 160, 235) if theme == "pink" else (235, 235, 235), np.uint8)
    for y in range(CUT, HEIGHT, 30):  # a dashed center line between two solid borders
        cv2.rectangle(frame, (314, y), (326, y + 16), (30, 30, 30), -1)
    for x in (120, 520):
        cv2.line(frame, (320 + (x - 320) // 3, CUT), (x, HEIGHT), (30, 30, 30), 9)
    found = any([det.detect(frame).found for _ in range(4)])
    assert bool(seen) == calls and (found or theme == "dark")
