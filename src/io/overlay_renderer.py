"""Draws the detected yellow center line and the Wheel/Speed HUD on a frame.

The HUD numbers are for people: at 25 fps they would flicker too fast to read,
so the renderer shows the average of the last ``hud_refresh_frames`` commands
and updates the text only that often. This is display only: the commands sent
to the car and written to log.csv are untouched. "LANE LOST" appears at once.

The green steering arrow is smoothed the same way (display only): its angle is an
exponential moving average of the commanded wheel, so it glides instead of twitching.
"""

from __future__ import annotations

from collections import deque
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from src.models.data_models import ControlCommand, DetectionResult

YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
RED = (40, 40, 230)
GREEN = (60, 200, 60)


class OverlayRenderer:
    """Turns (frame, detection, command) into the annotated overlay frame."""

    def __init__(self, show_roi: bool = True, hud_refresh_frames: int = 5,
                 arrow_smoothing_alpha: float = 0.20) -> None:
        self.show_roi = show_roi
        self.arrow_smoothing_alpha = float(np.clip(arrow_smoothing_alpha, 0.01, 1.0))
        self.arrow_wheel: Optional[float] = None  # smoothed wheel (-100..100) the arrow shows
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
