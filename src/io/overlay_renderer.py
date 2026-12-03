"""Draws the detected yellow center line and the Wheel/Speed HUD on a frame."""

from __future__ import annotations

import cv2
import numpy as np

from src.models.data_models import ControlCommand, DetectionResult

YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
RED = (40, 40, 230)
GREEN = (60, 200, 60)


class OverlayRenderer:
    """Turns (frame, detection, command) into the annotated overlay frame."""

    def __init__(self, show_roi: bool = True) -> None:
        self.show_roi = show_roi

    def render(self, frame: np.ndarray, detection: DetectionResult,
               command: ControlCommand) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        s = w / 640.0  # scale line widths / fonts with resolution
        thick = max(2, int(round(4 * s)))

        if self.show_roi and detection.roi_top > 0:
            cv2.line(out, (0, detection.roi_top), (w, detection.roi_top), (200, 200, 200), max(1, thick // 3))

        if detection.found and len(detection.center_points) >= 2:
            pts = np.array(detection.center_points, np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], False, YELLOW, thick * 2, cv2.LINE_AA)

        # Heading arrow: where the car is being steered.
        base = (w // 2, h - int(10 * s))
        angle = np.radians(command.wheel * 0.45)  # +-45 deg at full lock
        tip = (int(base[0] + np.sin(angle) * 70 * s), int(base[1] - np.cos(angle) * 70 * s))
        cv2.arrowedLine(out, base, tip, GREEN, thick, cv2.LINE_AA, tipLength=0.25)

        # HUD box
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s
        lines = [f"Wheel: {command.wheel_percent:.0f}%", f"Speed: {command.speed:.0f}%"]
        if not detection.found:
            lines.append("LANE LOST")
        line_h = int(34 * s)
        box_w, box_h = int(230 * s), line_h * len(lines) + int(12 * s)
        overlay = out.copy()
        cv2.rectangle(overlay, (int(8 * s), int(8 * s)), (int(8 * s) + box_w, int(8 * s) + box_h), (0, 0, 0), -1)
        out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
        for i, text in enumerate(lines):
            color = RED if text == "LANE LOST" else WHITE
            org = (int(18 * s), int(8 * s) + line_h * (i + 1) - int(4 * s))
            cv2.putText(out, text, org, font, scale, color, max(1, thick // 2), cv2.LINE_AA)
        return out
