"""Draws the detected yellow center line and the Wheel/Speed HUD on a frame.

The HUD numbers are for people: at 25 fps they would flicker too fast to read,
so the renderer shows the average of the last ``hud_refresh_frames`` commands
and updates the text only that often. This is display only: the commands sent
to the car and written to log.csv are untouched. "LANE LOST" appears at once.

The green steering arrow is smoothed the same way (display only): its angle is an
exponential moving average of the commanded wheel, so it glides instead of twitching.

On the light track the detector also reports the two lane borders: they are drawn as thin
rails (left cyan, right green) with a faint fill of the lane between them, steadied over time
(``border_stabilizer.py``; display only). With no borders (the dark track, the simulator) the frame
is drawn exactly as before.
"""

from __future__ import annotations

from collections import deque
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from src.io.border_stabilizer import SteadyBorders
from src.models.data_models import ControlCommand, DetectionResult

YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
RED = (40, 40, 230)
GREEN = (60, 200, 60)
CYAN = (255, 230, 0)
RAIL_GREEN = (90, 230, 120)

Points = Sequence[Tuple[int, int]]


class OverlayRenderer:
    """Turns (frame, detection, command) into the annotated overlay frame."""

    def __init__(self, show_roi: bool = True, hud_refresh_frames: int = 5,
                 arrow_smoothing_alpha: float = 0.20, show_rails: bool = True,
                 corridor_fill_alpha: float = 0.14) -> None:
        self.show_roi = show_roi
        self.show_rails = show_rails
        self.corridor_fill_alpha = float(np.clip(corridor_fill_alpha, 0.0, 1.0))
        self.arrow_smoothing_alpha = float(np.clip(arrow_smoothing_alpha, 0.01, 1.0))
        self.arrow_wheel: Optional[float] = None  # smoothed wheel (-100..100) the arrow shows
        self._borders = SteadyBorders()
        self.hud_refresh_frames = max(1, hud_refresh_frames)
        self._recent: deque = deque(maxlen=self.hud_refresh_frames)  # (wheel %, speed %)
        self._frames = 0
        self.hud_values: Optional[Tuple[float, float]] = None  # what the HUD shows now

    def _update_hud(self, command: ControlCommand) -> Tuple[float, float]:
        """Short-window average, refreshed every ``hud_refresh_frames`` frames."""
        self._recent.append((command.wheel_percent, command.speed))
        if self.hud_values is None or self._frames % self.hud_refresh_frames == 0:
            wheels, speeds = zip(*self._recent)
            self.hud_values = (sum(wheels) / len(wheels), sum(speeds) / len(speeds))
        self._frames += 1
        return self.hud_values

    def _update_arrow(self, command: ControlCommand) -> float:
        """EMA of the wheel for the arrow angle; the command itself is never changed."""
        if self.arrow_wheel is None:
            self.arrow_wheel = float(command.wheel)
        else:
            a = self.arrow_smoothing_alpha
            self.arrow_wheel = a * float(command.wheel) + (1 - a) * self.arrow_wheel
        return self.arrow_wheel

    def render(self, frame: np.ndarray, detection: DetectionResult,
               command: ControlCommand, extra_lines: Optional[Sequence[str]] = None) -> np.ndarray:
        """``extra_lines``: more HUD text under Wheel/Speed (live mode: stream fps / delay)."""
        out = frame.copy()
        h, w = out.shape[:2]
        s = w / 640.0  # scale line widths / fonts with resolution
        thick = max(2, int(round(4 * s)))

        if self.show_roi and detection.roi_top > 0:
            cv2.line(out, (0, detection.roi_top), (w, detection.roi_top), (200, 200, 200), max(1, thick // 3))

        if self.show_rails:
            left, right = self.steady_borders(detection)
            if left or right:
                out = self._draw_rails(out, left, right, max(1, thick // 2))

        # Drawn also for a few frames after the lane is lost (the detector holds the last line).
        if len(detection.center_points) >= 2:
            pts = np.array(detection.center_points, np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], False, YELLOW, thick * 2, cv2.LINE_AA)

        # Heading arrow: where the car is being steered.
        base = (w // 2, h - int(10 * s))
        angle = np.radians(self._update_arrow(command) * 0.45)  # +-45 deg at full lock
        tip = (int(base[0] + np.sin(angle) * 70 * s), int(base[1] - np.cos(angle) * 70 * s))
        cv2.arrowedLine(out, base, tip, GREEN, thick, cv2.LINE_AA, tipLength=0.25)

        # HUD box
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s
        wheel_pct, speed = self._update_hud(command)
        lines = [f"Wheel: {wheel_pct:.0f}%", f"Speed: {speed:.0f}%"]
        if not detection.found:
            lines.append("LANE LOST")
        extra = list(extra_lines or ())
        line_h, small_h = int(34 * s), int(24 * s)
        box_w, box_h = int(230 * s), line_h * len(lines) + small_h * len(extra) + int(12 * s)
        overlay = out.copy()
        cv2.rectangle(overlay, (int(8 * s), int(8 * s)), (int(8 * s) + box_w, int(8 * s) + box_h), (0, 0, 0), -1)
        out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
        for i, text in enumerate(lines):
            color = RED if text == "LANE LOST" else WHITE
            org = (int(18 * s), int(8 * s) + line_h * (i + 1) - int(4 * s))
            cv2.putText(out, text, org, font, scale, color, max(1, thick // 2), cv2.LINE_AA)
        for i, text in enumerate(extra):
            org = (int(18 * s), int(8 * s) + line_h * len(lines) + small_h * (i + 1) - int(2 * s))
            cv2.putText(out, text, org, font, scale * 0.62, WHITE, 1, cv2.LINE_AA)
        return out

    def steady_borders(self, detection: DetectionResult) -> Tuple[Points, Points]:
        """The left / right border to draw for this frame (call once a frame, in order)."""
        if not detection.found:
            self._borders.missed()
            return (), ()
        if detection.borders is None:
            return detection.left_points, detection.right_points
        return self._borders.update(detection.borders)

    def _draw_rails(self, out: np.ndarray, left: Points, right: Points, thick: int) -> np.ndarray:
        """Left / right lane borders, and a faint fill between their along-the-lane parts."""
        if self.corridor_fill_alpha > 0.0 and len(left) >= 2 and len(right) >= 2:
            lp, rp = _ahead(left), _ahead(right)
            if len(lp) >= 2 and len(rp) >= 2:
                poly = np.array(list(lp) + list(rp)[::-1], np.int32).reshape(-1, 1, 2)
                layer = out.copy()
                cv2.fillPoly(layer, [poly], CYAN, cv2.LINE_AA)
                out = cv2.addWeighted(layer, self.corridor_fill_alpha, out, 1.0 - self.corridor_fill_alpha, 0)
        for pts, color in ((left, CYAN), (right, RAIL_GREEN)):
            if len(pts) >= 2:
                cv2.polylines(out, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, color, thick, cv2.LINE_AA)
        return out


def _ahead(points: Sequence[Tuple[int, int]]) -> Sequence[Tuple[int, int]]:
    """The leading points that keep moving up the image (the border along the lane, without the
    sideways run at a corner), so the fill polygon does not fold over itself."""
    out = [points[0]]
    for p in points[1:]:
        if p[1] >= out[-1][1]:
            break
        out.append(p)
    return out
