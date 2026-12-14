"""Race-day colour calibration with OpenCV trackbars (no extra dependencies).

Lighting and the mat can differ on race day. ``python main.py calibrate``
shows the road mask next to the overlay while you move six HSV sliders and
the ROI slider. Keys: S = save, SPACE = pause/resume, Q/Esc = quit.

The HSV sliders set the road surface of the active track theme: the navy asphalt
range (``dark``) or the white mat range (``light``). With ``auto`` the theme is
decided on the first second of video first, and the saved JSON records it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Optional

import cv2
import numpy as np

from src.control.pid_controller import PIDController
from src.interfaces.video_source import VideoSource
from src.io.overlay_renderer import OverlayRenderer
from src.models.data_models import ControlCommand
from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig

WINDOW = "calibrate  (S = save, SPACE = pause, Q = quit)"
# (trackbar name, max value) - order: H/S/V lower, H/S/V upper, ROI top in %
SLIDERS = (("H low", 179), ("S low", 255), ("V low", 255),
           ("H high", 179), ("S high", 255), ("V high", 255), ("ROI top %", 95))
PREVIEW_WIDTH = 640


def config_from_sliders(base: LaneDetectorConfig, values: tuple) -> LaneDetectorConfig:
    """Seven slider values -> a new detector config (pure function, easy to test)."""
    h_lo, s_lo, v_lo, h_hi, s_hi, v_hi, roi = (int(v) for v in values)
    lower, upper = (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi)
    if base.track_theme == "light":
        return replace(base, light_lower=lower, light_upper=upper, roi_top=max(5, roi) / 100.0)
    if base.track_theme == "pink":  # the sheet's range; H low > H high wraps past 179
        return replace(base, color_sheet_lower=lower, color_sheet_upper=upper, roi_top=max(5, roi) / 100.0)
    return replace(base, asphalt_lower=lower, asphalt_upper=upper, roi_top=max(5, roi) / 100.0)


def sliders_from_config(cfg: LaneDetectorConfig) -> tuple:
    lower, upper = {"light": (cfg.light_lower, cfg.light_upper),
                    "pink": (cfg.color_sheet_lower, cfg.color_sheet_upper)}.get(
        cfg.track_theme, (cfg.asphalt_lower, cfg.asphalt_upper))
    return (*lower, *upper, int(round(cfg.roi_top * 100)))


def resolve_theme(config: LaneDetectorConfig, source: VideoSource) -> LaneDetectorConfig:
    """``auto`` -> the theme the detector locks onto over the first frames of ``source``."""
    if config.track_theme != "auto":
        return config
    detector = CVLaneDetector(config)
    # Off-mat frames do not vote, so read on until the vote locks (bounded: ~10 s of video).
    for _ in range(10 * config.auto_theme_frames):
        if detector.theme_locked:
            break
        packet = source.read_frame()
        if packet is None:
            break
        detector.detect(packet.image)
    print(f"track theme: {detector.theme_summary()}")
    return config.with_theme(detector.theme)


def side_by_side(frame: np.ndarray, detector: CVLaneDetector, renderer: OverlayRenderer,
                 controller: Optional[PIDController] = None, dt: float = 0.04) -> np.ndarray:
    """Overlay with the command the car would get (left) and the road mask (right).

    In the mask, the road is grey and the detected center-line dashes are white.
    """
    detection = detector.detect(frame)
    command = controller.compute_controls(detection, dt) if controller else ControlCommand.stop()
    overlay = renderer.render(frame, detection, command)
    mask, y0 = detector.road_mask(frame)
    dashes, _ = detector.dash_mask(frame)
    mask = mask // 2  # road grey, accepted center-line dashes white
    mask[dashes > 0] = 255
    pw = mask.shape[1]
    full = np.zeros((int(round(frame.shape[0] * pw / frame.shape[1])), pw), np.uint8)
    full[y0:y0 + mask.shape[0]] = mask[: full.shape[0] - y0]
    h = int(round(frame.shape[0] * PREVIEW_WIDTH / frame.shape[1]))
    left = cv2.resize(overlay, (PREVIEW_WIDTH, h), interpolation=cv2.INTER_AREA)
    right = cv2.cvtColor(cv2.resize(full, (PREVIEW_WIDTH, h), interpolation=cv2.INTER_NEAREST),
                         cv2.COLOR_GRAY2BGR)
    return np.hstack([left, right])


class VisionCalibrator:
    """Interactive HSV/ROI tuning on a video file (looped) or the live stream."""

    def __init__(self, open_source: Callable[[], VideoSource], save_path: str,
                 config: Optional[LaneDetectorConfig] = None) -> None:
        self.open_source = open_source  # called again to loop a video file
        self.save_path = save_path
        self.config = config or LaneDetectorConfig()
        self.renderer = OverlayRenderer()

    def run(self) -> LaneDetectorConfig:
        source = self.open_source()
        self.config = resolve_theme(self.config, source)  # the sliders edit one theme's range
        source.release()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        for (name, maximum), value in zip(SLIDERS, sliders_from_config(self.config)):
            cv2.createTrackbar(name, WINDOW, int(value), maximum, lambda _v: None)
        source = self.open_source()
        detector, controller = CVLaneDetector(self.config), PIDController()
        frame, paused = None, False
        try:
            while True:
                if not paused or frame is None:
                    packet = source.read_frame()
                    if packet is None:  # end of the video: start it again
                        source.release()
                        source = self.open_source()
                        packet = source.read_frame()
                        if packet is None:
                            raise ValueError("the video source gives no frames")
                    frame = packet.image
                values = tuple(cv2.getTrackbarPos(name, WINDOW) for name, _ in SLIDERS)
                new_config = config_from_sliders(self.config, values)
                if new_config != self.config:
                    self.config, detector = new_config, CVLaneDetector(new_config)
                cv2.imshow(WINDOW, side_by_side(frame, detector, self.renderer, controller,
                                                1.0 / source.get_fps()))
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                if key in (ord("s"), ord("S")):
                    self.config.save(self.save_path)
                    print(f"saved {self.save_path}  (use it with: --vision-config {self.save_path})")
        finally:
            source.release()
            cv2.destroyWindow(WINDOW)
        return self.config
