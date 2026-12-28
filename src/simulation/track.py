"""2D race tracks: a closed center line plus a road width (units: meters).

Scale matches the real course: a 1:64 toy car on a kids' play-mat whose
two-lane road is ~11 cm wide (measured from the FPV videos, see
docs/simulation_review.md).

Ready-made tracks:  ``board`` (the track our car raced on), ``oval``, ``stadium``, ``bean``, ``playmat``, ``random:<seed>``
Custom tracks:      ``Track.from_json("my_track.json")`` with
                    ``{"name": "...", "road_width": 0.11, "kerbs": false, "points": [[x, y], ...]}``
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# Colours (BGR) taken from the real play-mat footage (see docs/simulation_review.md).
ROAD_HSV = (113, 80, 58)      # dark navy asphalt
SAND_HSV = (22, 120, 200)     # sand / yellow areas next to the road
GRASS_HSV = (55, 170, 150)    # green grass patches
WHITE_BGR = (235, 235, 235)   # road markings
KERB_RED_BGR = (45, 40, 200)  # red half of the red/white kerbs on the mat's sharp curves
FLOOR_BGR = (120, 170, 205)   # wooden floor around the mat


def hsv_to_bgr(hsv: Tuple[int, int, int]) -> Tuple[int, int, int]:
    pixel = np.uint8([[hsv]])
    b, g, r = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


@dataclass(frozen=True)
class TrackColors:
    """Colours (BGR) to paint a track in, instead of the real mat's (see ``simulation/palette.py``)."""

    road: Tuple[int, int, int]
    line: Tuple[int, int, int]    # edge lines, center dashes and the light half of the kerbs
    ground: Tuple[int, int, int]  # around the road
    patch: Tuple[int, int, int]   # the blobs scattered on the ground
    kerb: Tuple[int, int, int]

    @classmethod
    def mat(cls) -> "TrackColors":
        return cls(hsv_to_bgr(ROAD_HSV), WHITE_BGR, hsv_to_bgr(SAND_HSV), hsv_to_bgr(GRASS_HSV), KERB_RED_BGR)


class Track:
    """A closed track described by its center line."""

    def __init__(self, points: np.ndarray, road_width: float = 0.11, name: str = "custom",
                 spacing: float = 0.005, kerbs: bool = False, dash: float = 0.03) -> None:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
            raise ValueError("points must be an (N, 2) array with N >= 4")
        if np.allclose(points[0], points[-1]):
            points = points[:-1]
        self.name = name
        self.road_width = float(road_width)
        self.kerbs = kerbs  # draw red/white kerbs on the outside of sharp curves
        self.dash = dash    # length of the center dashes and of the gaps between them (m)
        self.points = self._resample(points, spacing)
        seg = np.diff(np.vstack([self.points, self.points[:1]]), axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.length = float(self.seg_len.sum())
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])  # arc length per point
        self.tangents = seg / self.seg_len[:, None]
        self._texture: Optional[Tuple[np.ndarray, float, Tuple[float, float]]] = None

    # ---------------------------------------------------------------- geometry
    @staticmethod
    def _resample(points: np.ndarray, spacing: float) -> np.ndarray:
        closed = np.vstack([points, points[:1]])
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(8, int(s[-1] / spacing))
        targets = np.linspace(0.0, s[-1], n, endpoint=False)
        return np.column_stack([np.interp(targets, s, closed[:, 0]), np.interp(targets, s, closed[:, 1])])

    @property
    def half_width(self) -> float:
        return self.road_width / 2.0

    def nearest(self, x: float, y: float) -> Tuple[int, float]:
        """Index of the closest center-line point and the signed lateral offset (m, + = left)."""
        d = self.points - (x, y)
        i = int(np.argmin(np.einsum("ij,ij->i", d, d)))
        tx, ty = self.tangents[i]
        lateral = (x - self.points[i, 0]) * -ty + (y - self.points[i, 1]) * tx
        return i, float(lateral)

    def start_pose(self) -> Tuple[float, float, float]:
        """(x, y, yaw) at the start line, facing along the track."""
        tx, ty = self.tangents[0]
        return float(self.points[0, 0]), float(self.points[0, 1]), float(np.arctan2(ty, tx))

    def curvature(self) -> np.ndarray:
        """Signed curvature (1/m) at every center-line point: + = left turn, - = right turn."""
        p = self.points
        a, b, c = np.roll(p, 1, axis=0), p, np.roll(p, -1, axis=0)
        ab, bc, ca = (np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1),
                      np.linalg.norm(c - a, axis=1))
        cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
        return 2.0 * cross / (ab * bc * ca)

    def min_turn_radius(self) -> float:
        """Smallest radius of curvature along the center line (m)."""
        with np.errstate(divide="ignore"):
            return float(np.min(1.0 / np.abs(self.curvature())))

    def turn_angles_deg(self, min_curvature: float = 1.0) -> Tuple[float, float]:
        """Total (left, right) heading change in degrees, over curves tighter than 1/min_curvature m."""
        k = self.curvature()
        dtheta = np.degrees(k * self.seg_len)
        sharp = np.abs(k) >= min_curvature
        return float(dtheta[sharp & (k > 0)].sum()), float(-dtheta[sharp & (k < 0)].sum())

    # --------------------------------------------------------------- rendering
    def texture(self, px_per_m: float = 1000.0,
                colors: Optional[TrackColors] = None) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """Top-down picture of the mat. Returns (image, px_per_m, (x_min, y_max)).

        ``colors``: paint it in other colours (a new picture each time; only the mat's own is kept)."""
        if colors is None and self._texture is not None and self._texture[1] == px_per_m:
            return self._texture
        c = colors or TrackColors.mat()
        margin = self.road_width + 0.3
        x_min, y_min = self.points.min(axis=0) - margin
        x_max, y_max = self.points.max(axis=0) + margin
        w = int((x_max - x_min) * px_per_m)
        h = int((y_max - y_min) * px_per_m)
        rng = np.random.default_rng(7)
        img = np.full((h, w, 3), c.ground, np.uint8)
        for _ in range(int(w * h / (px_per_m ** 2) * 25)):  # scattered grass blobs (distractors)
            cx, cy = int(rng.uniform(0, w)), int(rng.uniform(0, h))
            r = int(rng.uniform(0.02, 0.07) * px_per_m)
            cv2.circle(img, (cx, cy), r, c.patch, -1, cv2.LINE_AA)

        def to_px(pts: np.ndarray) -> np.ndarray:
            return np.column_stack([(pts[:, 0] - x_min) * px_per_m, (y_max - pts[:, 1]) * px_per_m])

        center = to_px(self.points).astype(np.int32)
        line = max(2, int(0.006 * px_per_m))  # ~6 mm wide markings
        road_px = int(self.road_width * px_per_m)
        cv2.polylines(img, [center], True, c.line, road_px + 2 * line, cv2.LINE_AA)  # edge lines
        cv2.polylines(img, [center], True, c.road, road_px, cv2.LINE_AA)  # asphalt
        # fine speckle like the real mat's fabric texture
        road_mask = np.zeros((h, w), np.uint8)
        cv2.polylines(road_mask, [center], True, 255, road_px, cv2.LINE_AA)
        noise = rng.normal(0, 6, (h, w, 1))
        img = np.where(road_mask[..., None] > 0, np.clip(img + noise, 0, 255), img).astype(np.uint8)
        if self.kerbs:
            if c.kerb != c.ground:  # a kerb in the ground's colour: a track without kerbs
                self._draw_kerbs(img, to_px, line, px_per_m, c)
        # dashed center line
        dash_pts = max(1, int(self.dash / (self.length / len(self.points))))
        for start in range(0, len(center), 2 * dash_pts):
            seg = center[start:start + dash_pts]
            if len(seg) > 1:
                cv2.polylines(img, [seg], False, c.line, line, cv2.LINE_AA)
        picture = (img, px_per_m, (float(x_min), float(y_max)))
        if colors is None:
            self._texture = picture
        return picture

    def _draw_kerbs(self, img: np.ndarray, to_px, line_px: int, px_per_m: float, colors: TrackColors,
                    max_radius: float = 0.4, kerb_w: float = 0.015, block: float = 0.02) -> None:
        """Alternating kerb / line coloured (red / white) blocks just outside the edge line, on the outer side of sharp curves."""
        k = self.curvature()
        sharp = np.abs(k) >= 1.0 / max_radius
        # The outside of a left turn (+k) is to the right of the direction of travel, and vice versa.
        left_normal = np.column_stack([-self.tangents[:, 1], self.tangents[:, 0]])
        offset = self.half_width + line_px / px_per_m + kerb_w / 2.0
        kerb_pts = to_px(self.points - np.sign(k)[:, None] * offset * left_normal)
        thickness = max(2, int(kerb_w * px_per_m))
        step = self.length / len(self.points)
        block_idx = (self.s / block).astype(int)
        for i in np.flatnonzero(sharp & np.roll(sharp, -1)):
            j = (i + 1) % len(self.points)
            color = colors.kerb if block_idx[i] % 2 == 0 else colors.line
            if np.hypot(*(kerb_pts[j] - kerb_pts[i])) < 3 * step * px_per_m:  # skip the wrap seam
                cv2.line(img, tuple(np.round(kerb_pts[i]).astype(int)),
                         tuple(np.round(kerb_pts[j]).astype(int)), color, thickness, cv2.LINE_AA)

    # ------------------------------------------------------------ constructors
    @classmethod
    def oval(cls, a: float = 0.8, b: float = 0.5, road_width: float = 0.11) -> "Track":
        t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        return cls(np.column_stack([a * np.cos(t), b * np.sin(t)]), road_width, "oval")

    @classmethod
    def stadium(cls, straight: float = 1.0, radius: float = 0.4, road_width: float = 0.11) -> "Track":
        pts = []
        for xc, start in ((straight / 2, -np.pi / 2), (-straight / 2, np.pi / 2)):
            for t in np.linspace(start, start + np.pi, 100, endpoint=False):
                pts.append((xc + radius * np.cos(t), radius * np.sin(t)))
        return cls(np.array(pts), road_width, "stadium")

    @classmethod
    def from_polar(cls, harmonics, scale=(0.8, 0.55), road_width=0.11, name="polar") -> "Track":
        t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
        r = np.ones_like(t)
        for k, amp, phase in harmonics:
            r += amp * np.cos(k * t + phase)
        return cls(np.column_stack([scale[0] * r * np.cos(t), scale[1] * r * np.sin(t)]), road_width, name)

    @classmethod
    def bean(cls, road_width: float = 0.11) -> "Track":
        return cls.from_polar([(2, 0.12, 0.0), (3, 0.10, 0.6)], (0.85, 0.6), road_width, "bean")

    @classmethod
    def random(cls, seed: int = 0, road_width: float = 0.11, min_radius: float = 0.25) -> "Track":
        """A smooth random closed track whose tightest curve is still drivable."""
        rng = np.random.default_rng(seed)
        harmonics = [(k, rng.uniform(0.03, 0.14), rng.uniform(0, 2 * np.pi)) for k in (2, 3, 4)]
        scale = (rng.uniform(0.75, 1.0), rng.uniform(0.5, 0.7))
        for _ in range(20):  # soften until every curve is wide enough
            track = cls.from_polar(harmonics, scale, road_width, f"random:{seed}")
            if track.min_turn_radius() >= min_radius:
                return track
            harmonics = [(k, a * 0.8, p) for k, a, p in harmonics]
        return track

    @staticmethod
    def _from_segments(segments, step: float = 0.005) -> np.ndarray:
        """Center line drawn "turtle style": ("S", length), ("L" | "R", radius, degrees)."""
        x = y = heading = 0.0
        pts = [(x, y)]
        for seg in segments:
            if seg[0] == "S":
                n = max(1, int(seg[1] / step))
                for _ in range(n):
                    x += np.cos(heading) * seg[1] / n
                    y += np.sin(heading) * seg[1] / n
                    pts.append((x, y))
            else:
                turn = 1.0 if seg[0] == "L" else -1.0
                radius, angle = seg[1], np.radians(seg[2])
                cx, cy = x - turn * radius * np.sin(heading), y + turn * radius * np.cos(heading)
                n = max(2, int(radius * angle / step))
                for i in range(1, n + 1):
                    h = heading + turn * angle * i / n
                    pts.append((cx + turn * radius * np.sin(h), cy - turn * radius * np.cos(h)))
                heading += turn * angle
                x, y = pts[-1]
        return np.array(pts)

    @classmethod
    def playmat(cls, road_width: float = 0.11) -> "Track":
        """Layout of the real assignment play-mat: sharp turns to BOTH sides.

        Driven counter-clockwise: a start straight and a long climb on the right, a
        right/left chicane on the top straight, then an inner S - a 180 deg LEFT hairpin
        straight into a 180 deg RIGHT hairpin (same 22 cm radius, so the two steering
        directions are tested on identical curves) - and back down to the start.
        The two "closing" straights are solved so the loop closes exactly.
        """
        def segments(back: float, down: float):
            return [("S", 0.9), ("L", 0.3, 90), ("S", 1.15), ("L", 0.3, 90),          # outer loop
                    ("S", 0.3), ("R", 0.3, 45), ("L", 0.3, 45), ("S", 0.2),            # chicane
                    ("L", 0.22, 180), ("S", 0.35), ("R", 0.22, 180),                   # the S
                    ("S", back), ("L", 0.3, 90), ("S", down), ("L", 0.3, 90)]          # back to start

        end = cls._from_segments(segments(0.0, 0.0))[-1]
        back, down = float(end[0]), float(end[1])  # "back" runs west (-x), "down" runs south (-y)
        if back <= 0 or down <= 0:
            raise AssertionError("playmat layout does not close")  # pragma: no cover - fixed geometry
        return cls(cls._from_segments(segments(back, down))[:-1], road_width, "playmat", kerbs=True)

    @classmethod
    def board(cls) -> "Track":
        """Our own white board, 100 x 70 cm: the track of the race videos, driven the same way round.

        Measured in a picture stitched from the phone video and straightened to the board's size: every
        bend is an arc of the same 13.4 cm radius, and the two border lines are 16.2 cm apart (center to
        center; ``road_width`` is the space between them). Starts halfway down the long straight.
        """
        r, short = 0.134, 0.233
        points = cls._from_segments([("S", 2 * r), ("L", r, 90), ("S", short), ("L", r, 180), ("R", r, 180),
                                     ("L", r, 180), ("S", short), ("L", r, 90), ("S", 2 * r)])
        down = np.column_stack([points[:, 1], -points[:, 0]])  # drawn heading east, driven heading down
        return cls(down[:-1], 0.156, "board", dash=0.018)

    @classmethod
    def from_json(cls, path: str) -> "Track":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(data["points"]), data.get("road_width", 0.11), data.get("name", Path(path).stem),
                   kerbs=bool(data.get("kerbs", False)))

    def to_json(self, path: str) -> None:
        data = {"name": self.name, "road_width": self.road_width, "kerbs": self.kerbs,
                "points": self.points[::5].round(4).tolist()}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def by_name(cls, name: str) -> "Track":
        """Build a track from a short name, a ``random:<seed>`` spec or a JSON file path."""
        if name.endswith(".json"):
            return cls.from_json(name)
        if name.startswith("random"):
            seed = int(name.split(":", 1)[1]) if ":" in name else 0
            return cls.random(seed)
        presets = {"board": cls.board, "oval": cls.oval, "stadium": cls.stadium, "bean": cls.bean, "playmat": cls.playmat}
        if name not in presets:
            raise ValueError(f"unknown track '{name}', choose from {sorted(presets)} or random:<seed>")
        return presets[name]()
