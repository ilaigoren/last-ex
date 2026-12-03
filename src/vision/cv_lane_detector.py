"""OpenCV lane detector tuned on the real FPV footage in ``videos/``.

What the real track looks like (measured from the course videos, 1920x1080 @ 25 fps):
  * The road is a dark navy play-mat: HSV hue 100-125, saturation 35-150, value 20-110.
  * Road markings are white (low saturation, value > 170): dashed center line + edge lines.
  * Next to the road: sand/yellow areas, green grass, red/white kerbs, then a wooden floor.
  * The camera sits a few cm above the mat, so the road only starts ~55% down the frame.

How the detector works (simple on purpose):
  1. Shrink the frame to ``process_width`` pixels wide (speed).
  2. Keep only the region of interest (ROI): the lower part of the image.
  3. Mark "asphalt" pixels with an HSV colour range, then close small gaps
     (white dashes, glare speckles) with a wide morphological kernel.
  4. Walk a handful of horizontal scanlines from the bottom up. On each one,
     find the run of road pixels that continues the run below it, and take its
     middle as the lane center. If only one road edge is visible we estimate
     the other edge from the expected road width at that row (perspective).
  5. Fit a straight line through the centers for the near and far offsets
     (stable steering), and a gentle curve for the drawn yellow center line.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.interfaces.lane_detector import LaneDetector
from src.models.data_models import DetectionResult


@dataclass
class LaneDetectorConfig:
    process_width: int = 320
    roi_top: float = 0.55          # ROI starts at this fraction of image height
    roi_bottom: float = 1.0        # ...and ends here
    horizon: float = 0.48          # where the road would vanish (fraction of height)
    n_scanlines: int = 12
    near_row: float = 0.85         # where "offset" is measured, as fraction of the ROI
    far_row: float = 0.20          # where "lookahead_offset" is measured
    # HSV range of the dark navy road (OpenCV hue is 0-179)
    asphalt_lower: Tuple[int, int, int] = (95, 25, 10)
    asphalt_upper: Tuple[int, int, int] = (135, 190, 120)
    # White markings / glare count as road when asphalt is on BOTH sides of them
    # (the dashed center line, glare spots) but not at the road edge.
    white_max_saturation: int = 60
    white_min_value: int = 160
    white_bridge_px: int = 45
    close_kernel: Tuple[int, int] = (9, 3)  # (width, height) at process_width resolution
    min_run_fraction: float = 0.06    # ignore road runs narrower than this fraction of width
    max_jump_fraction: float = 0.25   # max center shift between neighbouring scanlines
    min_valid_rows: int = 3
    # Perspective: road width in pixels at row y is width_slope * (y - horizon_y),
    # with width_slope = road_width / camera_height. Measured on the real videos:
    # ~2.2 (11 cm road, 5 cm camera height). Refined online from rows where both
    # road edges are visible.
    width_slope: float = 2.2
    width_learning_rate: float = 0.1
    # The drawn yellow line only (steering offsets are NOT smoothed, so the PID stays
    # responsive): exponential moving average over frames, weight of the newest frame.
    draw_smoothing_alpha: float = 0.18
    # Each drawn point may move at most this fraction of the image width per frame, so
    # a glitch frame (glare, intersection, the quadratic snapping) cannot snap the line.
    draw_max_step_fraction: float = 0.012
    draw_n_points: int = 16
    # When the lane drops out for a frame or two, keep drawing the last line this many
    # frames (the frame is still reported as lost: found=False, the PID sees no line).
    draw_hold_frames: int = 3
    draw_reset_after_lost: int = 3    # forget the smoothed line after this many lost frames
    # A drawn line that suddenly lands this far away (mean shift, fraction of the width)
    # for ONE frame is probably a detection glitch: it gets only draw_outlier_damping of
    # the normal weight. If the jump is still there next frame, it is real and is followed.
    draw_outlier_fraction: float = 0.12
    draw_outlier_damping: float = 0.25

    # --------------------------------------------------- save / load (calibrate mode)
    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Optional[str]) -> "LaneDetectorConfig":
        """Config from a JSON file (e.g. made by ``main.py calibrate``), else defaults."""
        if not path:
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items() if k in known}
        return cls(**values)


class CVLaneDetector(LaneDetector):
    """Classical-CV lane-center detector (no training data needed)."""

    def __init__(self, config: Optional[LaneDetectorConfig] = None) -> None:
        self.config = config or LaneDetectorConfig()
        self._width_slope = self.config.width_slope
        self._last_bottom_x: Optional[float] = None  # in normalised [0, 1] image coords
        self._draw_state: Optional[np.ndarray] = None  # smoothed [a, b, c, y_lo, y_hi] of the drawn line
        self._lost_frames = 0
        self._jump_frames = 0  # consecutive frames whose drawn line jumped far
        self._drawn: Optional[np.ndarray] = None  # last drawn points (x, y), process resolution
        self._drawn_scale = 1.0
        self._drawn_y0 = 0
        kw, kh = self.config.close_kernel
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._bridge_kernel = np.ones((1, self.config.white_bridge_px), np.uint8)

    def reset(self) -> None:
        self._width_slope = self.config.width_slope
        self._last_bottom_x = None
        self._draw_state = None
        self._drawn = None
        self._lost_frames = 0
        self._jump_frames = 0

    # ------------------------------------------------------------------ public
    def road_mask(self, frame: np.ndarray) -> Tuple[np.ndarray, int]:
        """Binary road mask of the ROI (at process resolution) and its top row."""
        cfg = self.config
        h0, w0 = frame.shape[:2]
        w = cfg.process_width
        h = max(1, int(round(h0 * w / w0)))
        small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        y0, y1 = int(cfg.roi_top * h), int(cfg.roi_bottom * h)
        hsv = cv2.cvtColor(small[y0:y1], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(cfg.asphalt_lower), np.array(cfg.asphalt_upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel)
        white = (hsv[..., 1] <= cfg.white_max_saturation) & (hsv[..., 2] >= cfg.white_min_value)
        asphalt_on_right = cv2.dilate(mask, self._bridge_kernel, anchor=(0, 0)) > 0
        asphalt_on_left = cv2.dilate(mask, self._bridge_kernel, anchor=(cfg.white_bridge_px - 1, 0)) > 0
        mask[white & asphalt_on_left & asphalt_on_right] = 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        return mask, y0

    def detect(self, frame: np.ndarray) -> DetectionResult:
        cfg = self.config
        h0, w0 = frame.shape[:2]
        mask, y0 = self.road_mask(frame)
        rh, w = mask.shape
        scale = w0 / float(w)
        roi_top_px = int(round(y0 * scale))
        if rh < 2:
            return self._lost(roi_top_px)
        horizon_y = cfg.horizon * (h0 / scale)

        rows = np.linspace(rh - 1, 0, cfg.n_scanlines).astype(int)  # bottom -> top
        ref_x = (self._last_bottom_x if self._last_bottom_x is not None else 0.5) * w
        centers: List[Tuple[float, float, float]] = []  # (x, row, weight)
        road_rows = 0
        for r in rows:
            found = self._center_on_row(mask[r], ref_x, (y0 + r) - horizon_y)
            if found is None:
                if road_rows:  # road ended (e.g. the mat border) -> stop climbing
                    break
                continue
            road_rows += 1
            cx, weight = found
            if weight == 0.0:  # road fills the whole row: no lateral information
                continue
            if centers and abs(cx - ref_x) > cfg.max_jump_fraction * w:
                if len(centers) > 1:
                    break  # an established trace jumped: keep what we have
                centers = []  # a single near row disagreed: it was the wrong run, start over
            centers.append((cx, float(r), weight))
            ref_x = cx

        if len(centers) < cfg.min_valid_rows:
            self._last_bottom_x = None
            return self._lost(roi_top_px)

        xs = np.array([c[0] for c in centers])
        ys = np.array([c[1] for c in centers])
        # A weighted straight line is plenty for steering and never produces wild
        # curves at the far end. Rows that saw both road edges count the most.
        coeffs = np.polyfit(ys, xs, 1, w=np.array([c[2] for c in centers]))  # for steering
        # Only interpolate inside the rows we actually measured: extrapolating a
        # far-away curve down to the car's nose would exaggerate the error.
        y_lo, y_hi = float(ys.min()), float(ys.max())
        y_near = float(np.clip(cfg.near_row * (rh - 1), y_lo, y_hi))
        y_far = float(np.clip(cfg.far_row * (rh - 1), y_lo, y_hi))
        half = w / 2.0
        near_x = float(np.clip(np.polyval(coeffs, y_near), 0, w - 1))
        far_x = float(np.clip(np.polyval(coeffs, y_far), 0, w - 1))
        self._last_bottom_x = float(np.clip(xs[0], 0, w - 1)) / w

        # The drawn yellow line may bend with the road: a weighted quadratic through
        # the measured centers, drawn only between the measured rows (no extrapolation).
        weights = np.array([c[2] for c in centers])
        draw_coeffs = (np.polyfit(ys, xs, 2, w=weights) if len(centers) >= 4
                       else np.concatenate(([0.0], coeffs)))  # a straight line as a quadratic
        a, b, c, y_lo_s, y_hi_s = self._smooth_drawn_line(np.array([*draw_coeffs, y_lo, y_hi]), w)
        y_draw = np.linspace(y_lo_s, y_hi_s, cfg.draw_n_points)
        x_draw = np.clip(np.polyval((a, b, c), y_draw), 0, w - 1)
        points = self._rate_limited_points(np.column_stack((x_draw, y_draw)), w, scale, y0)
        return DetectionResult(
            found=True,
            offset=(near_x - half) / half,
            lookahead_offset=(far_x - half) / half,
            confidence=road_rows / float(cfg.n_scanlines),
            center_points=points,
            roi_top=roi_top_px,
        )

    # ----------------------------------------------------------------- helpers
    def _lost(self, roi_top_px: int) -> DetectionResult:
        self._lost_frames += 1
        if self._lost_frames > self.config.draw_reset_after_lost:
            self._draw_state = None  # the road may look completely different when it comes back
            self._drawn = None
        held: Tuple[Tuple[int, int], ...] = ()
        if self._drawn is not None and self._lost_frames <= self.config.draw_hold_frames:
            held = self._to_frame_points(self._drawn, self._drawn_scale, self._drawn_y0)
        # found=False and zero offsets as before: the held points are for drawing only.
        return DetectionResult(found=False, center_points=held, roi_top=roi_top_px)

    def _rate_limited_points(self, pts: np.ndarray, width: int, scale: float,
                             y0: int) -> Tuple[Tuple[int, int], ...]:
        """Clamp how far each drawn point may move since the previous frame (display only)."""
        if self._drawn is not None and self._drawn.shape == pts.shape:
            step = self.config.draw_max_step_fraction * width
            pts = self._drawn + np.clip(pts - self._drawn, -step, step)
        self._drawn, self._drawn_scale, self._drawn_y0 = pts, scale, y0
        return self._to_frame_points(pts, scale, y0)

    @staticmethod
    def _to_frame_points(pts: np.ndarray, scale: float, y0: int) -> Tuple[Tuple[int, int], ...]:
        return tuple((int(round(x * scale)), int(round((y + y0) * scale))) for x, y in pts)

    def _smooth_drawn_line(self, state: np.ndarray, width: int) -> np.ndarray:
        """EMA of the drawn curve (coefficients + row range) so the yellow line glides.

        Display only: the steering offsets never go through here.
        """
        cfg = self.config
        self._lost_frames = 0
        if self._draw_state is None:
            self._draw_state = state
            return self._draw_state
        rows = np.linspace(self._draw_state[3], self._draw_state[4], 8)
        shift = np.abs(np.polyval(state[:3], rows) - np.polyval(self._draw_state[:3], rows)).mean()
        alpha = cfg.draw_smoothing_alpha
        if shift > cfg.draw_outlier_fraction * width:
            self._jump_frames += 1
            if self._jump_frames == 1:  # a single-frame jump: barely move
                alpha *= cfg.draw_outlier_damping
        else:
            self._jump_frames = 0
        self._draw_state = alpha * state + (1 - alpha) * self._draw_state
        return self._draw_state

    @staticmethod
    def _runs(row: np.ndarray) -> List[Tuple[int, int]]:
        """Return [start, end) index pairs of consecutive non-zero pixels."""
        on = (row > 0).astype(np.int8)
        edges = np.diff(np.concatenate(([0], on, [0])))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        return list(zip(starts.tolist(), ends.tolist()))

    def _center_on_row(self, row: np.ndarray, ref_x: float,
                       depth: float) -> Optional[Tuple[float, float]]:
        """Lane center on one scanline as ``(x, weight)``, or ``None`` if no road.

        Follows the road run closest to ``ref_x`` (the center found one row
        below), so side roads and other mat areas are ignored.
        weight 1.0 = both road edges seen, 0.4 = one edge seen (other edge
        estimated from perspective), 0.0 = road fills the whole row.
        """
        cfg = self.config
        w = row.shape[0]
        runs = [r for r in self._runs(row) if (r[1] - r[0]) >= cfg.min_run_fraction * w]
        if not runs:
            return None

        def distance(run: Tuple[int, int]) -> float:
            start, end = run
            if start <= ref_x < end:
                return 0.0
            return min(abs(start - ref_x), abs(end - 1 - ref_x))

        start, end = min(runs, key=distance)
        touches_left, touches_right = start == 0, end == w

        if touches_left and touches_right:
            return (w - 1) / 2.0, 0.0
        if not touches_left and not touches_right:
            if depth > 1:  # learn how wide the road looks at this depth
                lr = cfg.width_learning_rate
                observed = (end - start) / depth
                self._width_slope = float(np.clip((1 - lr) * self._width_slope + lr * observed, 1.0, 8.0))
            return (start + end - 1) / 2.0, 1.0
        if depth <= 1:
            return (start + end - 1) / 2.0, 0.4
        half_width = self._width_slope * depth / 2.0
        if touches_left:  # only the right edge is visible
            return (end - 1) - half_width, 0.4
        return start + half_width, 0.4  # only the left edge is visible
