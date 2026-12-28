"""Steady lane borders for the overlay (display only).

The detector reports the borders it traced in each single frame. That trace may hop one line over
for a few frames, and drawn as it is the borders jump about. ``OverlayRenderer`` runs them through
this module first; in live mode that is the background thread, so neither the control values nor
the control loop's time depend on it.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from src.models.data_models import BorderView


class SteadyBorders:
    """Both borders of the lane, steadied; ``update`` takes one frame's ``BorderView``."""

    def __init__(self, forget_after: int = 8) -> None:
        self.forget_after = forget_after  # frames without a lane until the borders start afresh
        self._missed = 0
        self._sides = (BorderStabilizer(), BorderStabilizer())
        self._beside = np.ones((9, 9), np.uint8)

    def missed(self) -> None:
        """A frame without a lane."""
        self._missed += 1
        if self._missed > self.forget_after:
            for side in self._sides:
                side.reset()

    def update(self, view: BorderView) -> Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]:
        """Left and right border as (x, y) pixels of the original frame, near the car first."""
        self._missed = 0
        # Painted lines have sheet beside them; the foot of a wall or a table leg has not.
        painted = cv2.bitwise_and(view.line, view.line, mask=cv2.dilate(view.sheet, self._beside))
        line_dist = cv2.distanceTransform(1 - painted, cv2.DIST_L2, 3)
        out = []
        for side, points, seen in zip(self._sides, (view.left, view.right), (view.left_seen, view.right_seen)):
            if len(points) < 2:
                out.append(())
                continue
            steady = side.update(points, seen, line_dist)
            out.append(tuple((int(round(x * view.scale)), int(round((y + view.top) * view.scale)))
                             for x, y in steady.tolist()))
        return out[0], out[1]


class BorderStabilizer:
    """Steadies ONE drawn lane border from frame to frame.

    The per-frame trace may hop one line over for a few frames, mostly at full lock. The control
    values are filtered against that; the drawn borders used to follow it at once. Here the border
    shown last is first moved along with the painted line it lies on (the camera turns ~10 px a frame
    in a corner), then compared with this frame's border:

    * close to it: blended in, so it glides without lagging behind the turn;
    * far from it: another line. The shown border stays on its own painted line until
      ``confirm_on_line`` frames in a row agree on the new one. Lying on no line itself, it gives way
      at once to a border that does, and to any other after ``confirm`` frames;
    * border not seen (``seen=False``, a guess from the lane's width): it never replaces a border that
      still lies on a painted line.

    Its ends glide too: a stretch found (or missed) past an end is taken in (or given up) by at most
    ``end_step`` px a frame, except one still lying on a painted line, which stays.
    """

    def __init__(self, alpha: float = 0.5, guess_alpha: float = 0.25, gate: float = 9.0,
                 confirm: int = 3, confirm_on_line: int = 5, on_line: float = 0.6, n_points: int = 28,
                 end_step: float = 12.0) -> None:
        self.alpha, self.guess_alpha, self.gate = alpha, guess_alpha, gate
        self.confirm, self.confirm_on_line, self.on_line = confirm, confirm_on_line, on_line
        self.n_points = n_points
        self.end_step = end_step
        self.reset()

    def reset(self) -> None:
        self.state: Optional[np.ndarray] = None  # shown border, (n, 2) x, row, near the car first
        self._shift = np.zeros(2)                # its last move (px a frame)
        self._pending: Optional[np.ndarray] = None
        self._agreed = 0

    def update(self, points: np.ndarray, seen: bool, line_dist: np.ndarray) -> np.ndarray:
        """``points``: this frame's border; ``line_dist``: each pixel's distance to the nearest line."""
        new = _resample(np.asarray(points, float), self.n_points)
        if self.state is None:
            self.state = new
            return new
        old, share = self._follow_line(self.state, line_dist)
        held = share >= self.on_line
        if not seen and held:
            self.state = old  # a guess says nothing about a border that is still in view
            return old
        dist, nearest, beyond = _to_polyline(new, old)
        inside = _in_view(new, line_dist.shape)
        if not inside.any():
            inside = np.ones(len(new), bool)
        body = inside & ~beyond
        if not body.any():
            body = inside
        if _most(dist[body]) <= self.gate:
            self._pending, self._agreed = None, 0
            self.state = self._blend(new, old, dist, nearest, beyond, self.alpha if seen else self.guess_alpha,
                                     line_dist)
            return self.state
        same = self._pending is not None and _most(_to_polyline(new, self._pending)[0]) <= 2.0 * self.gate
        self._agreed = self._agreed + 1 if same else 1
        self._pending = new
        if held:
            needed = self.confirm_on_line
        else:  # the shown border has nothing under it: a border on a painted line replaces it at once
            needed = 1 if seen and _on_line(new, line_dist)[inside].mean() >= self.on_line else self.confirm
        if self._agreed >= needed:
            self._pending, self._agreed = None, 0
            self._shift = np.zeros(2)
            self.state = new
        else:
            self.state = old
        return self.state

    def _follow_line(self, pts: np.ndarray, line_dist: np.ndarray) -> Tuple[np.ndarray, float]:
        """``pts`` moved by the small shift that puts them best on the painted lines, and the share of
        them then on a line. No line under them: they stay where they are."""
        view = pts[_in_view(pts, line_dist.shape)]
        if len(view) < 5:
            return pts, 0.0
        best, d = np.round(self._shift), None
        rh, w = line_dist.shape
        for moves in (_SHIFTS, _NUDGES):  # coarse, then to the pixel
            shifts = best + moves
            x = np.rint(view[:, 0] + shifts[:, :1]).astype(int)
            y = np.rint(view[:, 1] + shifts[:, 1:]).astype(int)
            out = (x < 0) | (x >= w) | (y < 0) | (y >= rh)
            dist = np.minimum(line_dist.ravel().take(y * w + x, mode="clip"), 4.0)
            dist[out] = 4.0
            cost = dist.mean(axis=1) + 0.03 * np.abs(shifts - self._shift).sum(axis=1)
            k = int(cost.argmin())
            best, d = shifts[k], dist[k]
        share = float((d <= 2.0).mean())
        if share < self.on_line:
            self._shift = 0.5 * self._shift
            return pts, share
        self._shift = 0.5 * self._shift + 0.5 * best
        return pts + best, share

    def _blend(self, new: np.ndarray, old: np.ndarray, dist: np.ndarray, nearest: np.ndarray,
               beyond: np.ndarray, alpha: float, line_dist: np.ndarray) -> np.ndarray:
        # A stretch gone astray (a fold, a few rows on another line) hardly counts.
        pull = np.where(beyond, 0.0, np.where(dist <= self.gate, 1.0 - alpha, 0.85))
        out = new + pull[:, None] * (nearest - new)
        if not beyond.all():  # new stretches past the shown border's ends: a step a frame
            first, last = int(np.argmin(beyond)), len(beyond) - int(np.argmin(beyond[::-1]))
            out = np.vstack([self._reach(out[:first + 1][::-1], line_dist)[::-1], out[first + 1:last - 1],
                             self._reach(out[last - 1:], line_dist)])
        # The shown border may run on where this frame's stops short.
        past = _to_polyline(old, new)[2]
        if past.all():
            return _resample(out, self.n_points)
        lined = _on_line(old, line_dist)
        near, far = int(np.argmin(past)), int(np.argmin(past[::-1]))
        head = self._leave(old[:near][::-1], lined[:near][::-1])[::-1]
        tail = self._leave(old[len(old) - far:], lined[len(old) - far:])
        return _resample(np.vstack([head, out, tail]), self.n_points)

    def _reach(self, end: np.ndarray, line_dist: np.ndarray) -> np.ndarray:
        """What is taken in of a new stretch (ordered away from the border): a step, or a third of it if
        it lies on a painted line (the turning camera would carry the end back as fast as it grows)."""
        if len(end) < 2:
            return end
        step = self.end_step
        if _on_line(end, line_dist).mean() >= self.on_line:
            step = max(step, 0.35 * float(np.hypot(*np.diff(end, axis=0).T).sum()))
        return _cut(end, step)

    def _leave(self, end: np.ndarray, lined: np.ndarray) -> np.ndarray:
        """What stays of a stretch this frame's border does not reach (ordered away from it): all that
        lies on a painted line, and the rest less one step."""
        if len(end) < 2:
            return end if lined.all() else end[:0]
        on = len(end) if lined.all() else int(np.argmin(lined))
        length = float(np.hypot(*np.diff(end, axis=0).T).sum())
        return end[:on] if length <= self.end_step else max(end[:on], _cut(end, length - self.end_step), key=len)


_SHIFTS = np.array([(dx, dy) for dx in range(-8, 9, 2) for dy in range(-2, 3)], float)
_NUDGES = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], float)


def _in_view(pts: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    rh, w = shape
    return (pts[:, 0] >= 0) & (pts[:, 0] <= w - 1) & (pts[:, 1] >= 0) & (pts[:, 1] <= rh - 1)


def _most(dist: np.ndarray) -> float:
    """The distance 80 % of the points stay within."""
    return float(np.sort(dist)[int(0.8 * (len(dist) - 1))])


def _cut(pts: np.ndarray, length: float) -> np.ndarray:
    """The first ``length`` px of the polyline."""
    if len(pts) < 2:
        return pts
    step = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate(([0.0], np.cumsum(step)))
    if cum[-1] <= length:
        return pts
    k = int(np.searchsorted(cum, length, side="right"))
    end = pts[k - 1] + (length - cum[k - 1]) / max(step[k - 1], 1e-9) * (pts[k] - pts[k - 1])
    return np.vstack([pts[:k], end])


def _on_line(pts: np.ndarray, line_dist: np.ndarray) -> np.ndarray:
    rh, w = line_dist.shape
    x, y = np.rint(pts[:, 0]).astype(int), np.rint(pts[:, 1]).astype(int)
    return _in_view(pts, line_dist.shape) & (line_dist[np.clip(y, 0, rh - 1), np.clip(x, 0, w - 1)] <= 2.0)


def _resample(pts: np.ndarray, n: int) -> np.ndarray:
    """``n`` points evenly spaced along the polyline, lightly smoothed (its ends stay)."""
    cum = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))))
    s = np.linspace(0.0, cum[-1], n)
    out = np.column_stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])])
    out[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
    return out


def _to_polyline(pts: np.ndarray, line: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every point: its distance to ``line``, the nearest point there, and whether it lies past
    one of the line's ends (the line says nothing about it)."""
    a, ab = line[:-1], np.diff(line, axis=0)
    ap = pts[:, None, :] - a[None]
    raw = (ap * ab).sum(axis=2) / np.maximum((ab * ab).sum(axis=1), 1e-9)
    near = a[None] + np.clip(raw, 0.0, 1.0)[..., None] * ab
    d = np.hypot(pts[:, None, 0] - near[..., 0], pts[:, None, 1] - near[..., 1])
    k = d.argmin(axis=1)
    i = np.arange(len(pts))
    beyond = ((k == 0) & (raw[i, k] < 0.0)) | ((k == len(a) - 1) & (raw[i, k] > 1.0))
    return d[i, k], near[i, k], beyond
