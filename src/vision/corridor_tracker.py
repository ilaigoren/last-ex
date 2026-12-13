"""Three-line corridor tracker for the light track: thin BLACK lines on a WHITE sheet.

The real light track (outputs/live, Dec 2026) is a white sheet on a darker, textured floor:

  * left and right lane borders: continuous thin black lines,
  * the center line: a thin black DASHED line (the line the car follows),
  * straights, sharp ~90 degree corners and two 180 degree hairpins.

Measured on the latest live run: the dashes are NOT half-way between the borders (dash to left
border ~1.6-1.9 x the depth below the horizon, dash to right border ~0.9-1.2 x), and the horizon
moves with the car's pitch (0.555 .. 0.61 of the frame height). So the lane geometry is learned
online instead of assumed.

Pipeline (all at the detector's process resolution, ROI only):

1. ``extract_thin_lines`` - black-hat: (morphological closing - image) responds to dark strokes
   NARROWER than the kernel with bright surface around them. Wide dark areas (the floor or
   wall beyond the sheet, shadows) give ~0 inside, and a straight sheet edge gives 0 (closing
   keeps step edges), so only real thin lines survive. The local white level (the closing) must
   also reach a share of the ROI's bright level (the floor is darker than the sheet).
2. ``CorridorTracker.trace`` - bottom-up scanlines. Each scanline crossing is a candidate for
   one of three roles: LEFT border, CENTER dash, RIGHT border. The predicted center (trend of
   the rows below, or last frame's line) plus the learned half-widths ``hl(y)``, ``hr(y)`` give
   the expected x of each role; the nearest crossing of the right kind wins (dash-like blobs
   prefer the center role, long lines the border roles). The center of the row is the dash; in
   a dash GAP it is the border(s) offset inward by the learned half-width, shifted by the
   dash-vs-border bias measured on nearby rows of the same frame (no jump between dash and gap
   rows); with one border only (sharp curve) it is that border offset inward.
3. ``CorridorGeometry.learn`` - half-widths are straight lines in the row, ``h(y) = p * y + q``
   (their zero is the horizon), fitted on rows that saw the dash and a border, smoothed over
   frames. Learned on straight stretches only (in a bend a row cuts the lane obliquely).
4. ``CorridorTracker.sweeps`` - where a tracked border ends because it turns SIDEWAYS (a 90
   degree corner, the outer border of a hairpin sweeping across the frame), the same line (or a
   line touching its end) runs on sideways: a strong, early "turn left/right" signal, rated by
   how near the turn is.
5. ``SignalFilter`` - innovation-gated EMA of the control values: a one-frame jump is damped
   unless the next frame confirms it; the turn signal rises fast and decays slowly.

Everything here is plain numpy / Python on a few hundred points: ~1-2 ms per frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Blob kinds (per connected component of the line mask)
NONE, DASH, AMBIGUOUS, SOLID = 0, 1, 2, 3
# Cost multipliers when a crossing of this kind takes the center / a border role
_CENTER_COST = {DASH: 1.0, AMBIGUOUS: 1.4, SOLID: 3.0}
_BORDER_COST = {SOLID: 1.0, AMBIGUOUS: 1.25, DASH: 3.0}
_CENTER_WEIGHT = {DASH: 1.0, AMBIGUOUS: 0.8, SOLID: 0.4}


def extract_thin_lines(gray: np.ndarray, kernel: np.ndarray, min_contrast: float, rel_contrast: float,
                       sheet_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    """Boolean mask of thin dark lines on a bright surface (see the module docstring, step 1),
    and the black-hat response itself (0 off the sheet), for the faint-line search."""
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)  # local white level
    depth = cv2.subtract(background, gray)                         # black-hat
    level = float(np.percentile(gray, 90)) if gray.size else 0.0
    bg = background.astype(np.float32)
    on_sheet = bg >= sheet_fraction * level
    depth[~on_sheet] = 0
    return (depth >= np.maximum(min_contrast, rel_contrast * bg)) & on_sheet, depth


def classify_blobs(stats: np.ndarray, centroids: np.ndarray, roi_top: int, horizon_y: float,
                   dash_len_base: float, dash_len_per_d2: float, min_area: int) -> np.ndarray:
    """Kind of every connected component: DASH (short for its depth), SOLID (long) or AMBIGUOUS.

    A dash's image length grows with the square of its depth below the horizon (ground length
    seen at distance Z shrinks as 1/Z^2); a border is much longer than a dash at any depth.
    """
    extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]).astype(float)
    depth = np.maximum(roi_top + centroids[:, 1] - horizon_y, 1.0)
    dash_len = dash_len_base + dash_len_per_d2 * depth ** 2
    kinds = np.full(len(stats), AMBIGUOUS, np.int8)
    kinds[extent <= 1.8 * dash_len] = DASH
    kinds[(extent >= 3.0 * dash_len) & (extent >= 20.0)] = SOLID
    kinds[stats[:, cv2.CC_STAT_AREA] < min_area] = NONE
    kinds[0] = NONE  # background
    return kinds


# ---------------------------------------------------------------------------- geometry
@dataclass
class CorridorGeometry:
    """Half-widths of the corridor (dash to left / right border) in pixels, linear in the ROI row.

    ``h(y) = p * y + q``; ``-q / p`` is the horizon row. Starts symmetric from the camera prior
    (``width_slope`` / 2 per side, the configured horizon) and is refined by ``learn``.
    """

    pl: float
    ql: float
    pr: float
    qr: float
    rate: float = 0.3
    min_slope: float = 0.4
    max_slope: float = 3.2
    horizon_lo: float = -30.0   # allowed horizon, in ROI rows (0 = ROI top)
    horizon_hi: float = 8.0
    min_total: float = 1.2      # allowed left + right slope (full lane width / depth)
    max_total: float = 4.8
    learned_frames: int = 0

    @classmethod
    def prior(cls, width_slope: float, horizon_row: float, rate: float = 0.3) -> "CorridorGeometry":
        p = width_slope / 2.0
        return cls(p, -p * horizon_row, p, -p * horizon_row, rate=rate,
                   min_total=0.55 * width_slope, max_total=1.9 * width_slope)

    def hl(self, y: float) -> float:
        return max(self.pl * y + self.ql, 1.5)

    def hr(self, y: float) -> float:
        return max(self.pr * y + self.qr, 1.5)

    @property
    def horizon_row(self) -> float:
        return -0.5 * (self.ql / self.pl + self.qr / self.pr)

    def learn(self, left: Sequence[Tuple[float, float]], right: Sequence[Tuple[float, float]]) -> None:
        """``left`` / ``right``: (row, observed half-width) samples of one frame."""
        changed = False
        fits = {"l": self._fit(left, self.pl, self.ql), "r": self._fit(right, self.pr, self.qr)}
        pl = fits["l"][0] if fits["l"] else self.pl
        pr = fits["r"][0] if fits["r"] else self.pr
        if not (self.min_total <= pl + pr <= self.max_total and 1 / 3.2 <= pl / pr <= 3.2):
            return  # not this lane (a border taken from another track part): learn nothing
        for side in ("l", "r"):
            fit = fits[side]
            if fit is None:
                continue
            p, q = fit
            a = self.rate
            if side == "l":
                self.pl, self.ql = (1 - a) * self.pl + a * p, (1 - a) * self.ql + a * q
            else:
                self.pr, self.qr = (1 - a) * self.pr + a * p, (1 - a) * self.qr + a * q
            changed = True
        if changed:
            self.learned_frames += 1

    def _fit(self, samples: Sequence[Tuple[float, float]], p0: float, q0: float) -> Optional[Tuple[float, float]]:
        if len(samples) < 3:
            return None
        rows = np.array([s[0] for s in samples], float)
        widths = np.array([s[1] for s in samples], float)
        span = rows.max() - rows.min()
        if len(samples) >= 5 and span >= 12.0:
            p, q = np.polyfit(rows, widths, 1)
        else:  # too few / too close rows for a slope: scale the current model (keeps its horizon)
            model = np.maximum(p0 * rows + q0, 1.0)
            k = float(np.median(widths / model))
            p, q = p0 * k, q0 * k
        if not (self.min_slope <= p <= self.max_slope):
            return None
        horizon = -q / p
        if not (self.horizon_lo <= horizon <= self.horizon_hi):
            return None
        return float(p), float(q)


# ---------------------------------------------------------------------------- trace
@dataclass
class TraceRow:
    row: float
    center: float
    left: Optional[float] = None    # observed border crossings (x)
    right: Optional[float] = None
    dash: Optional[float] = None    # observed center-line crossing (x)
    dash_kind: int = NONE
    left_kind: int = NONE
    right_kind: int = NONE
    left_label: int = 0
    right_label: int = 0
    dash_label: int = 0


@dataclass
class Trace:
    rows: List[TraceRow] = field(default_factory=list)

    @property
    def n_dash_rows(self) -> int:
        return sum(r.dash is not None for r in self.rows)

    @property
    def dash_labels(self) -> set:
        return {r.dash_label for r in self.rows if r.dash is not None and r.dash_kind == DASH}

    @property
    def n_left(self) -> int:
        return sum(r.left is not None for r in self.rows)

    @property
    def n_right(self) -> int:
        return sum(r.right is not None for r in self.rows)

    @property
    def mismatches(self) -> int:
        """Rows where a role took the wrong kind of line: a long solid line as the dashed center,
        or a dash as a border - the signature of a trace shifted over by one line."""
        bad = sum(r.dash is not None and r.dash_kind == SOLID for r in self.rows)
        return bad + sum(k == DASH for r in self.rows for k in (r.left_kind, r.right_kind))

    def near_mismatches(self, min_row: float) -> int:
        """``mismatches`` on rows at or below ``min_row`` only: far away the dashes merge into one
        long line (a SOLID center there is normal), near the car they never do."""
        near = [r for r in self.rows if r.row >= min_row]
        bad = sum(r.dash is not None and r.dash_kind == SOLID for r in near)
        return bad + sum(k == DASH for r in near for k in (r.left_kind, r.right_kind))

    @property
    def n_true_dash_rows(self) -> int:
        return sum(r.dash is not None and r.dash_kind == DASH for r in self.rows)

    def score(self) -> float:
        good = self.n_true_dash_rows + 0.5 * (self.n_dash_rows - self.n_true_dash_rows)
        borders = sum(k == SOLID for r in self.rows for k in (r.left_kind, r.right_kind))
        return 3.0 * len(self.dash_labels) + good + 0.5 * borders - 2.0 * self.mismatches

    def consistent(self) -> bool:
        return self.n_true_dash_rows >= 3 and self.mismatches <= 2


@dataclass
class Sweep:
    """A tracked line running on sideways: the corridor turns."""

    direction: int      # +1 = right, -1 = left
    row: float          # ROI row where the line turns
    extent: float       # how far it runs sideways (px)
    side: str           # "left" / "right" / "center"
    points: np.ndarray  # (n, 2) x, row of the sideways part, ordered away from the turn
    faint: bool = False  # found as a faint ridge in the black-hat (not in the line mask)


Crossings = List[Tuple[List[float], List[int], List[int]]]  # per row: xs, kinds, labels


class CorridorTracker:
    """Per-frame 3-line trace + the state carried between frames (geometry, last line)."""

    def __init__(self, geometry: CorridorGeometry, gate_fraction: float = 0.3,
                 first_gate_fraction: float = 0.5, max_miss_rows: int = 6) -> None:
        self.geometry = geometry
        self.gate_fraction = gate_fraction
        self.first_gate_fraction = first_gate_fraction
        self.max_miss_rows = max_miss_rows

    # -------------------------------------------------------------- trace
    def trace(self, rows: Sequence[int], crossings: Crossings, start: Sequence[float],
              prior: Optional[np.ndarray] = None) -> Trace:
        """Bottom-up trace. ``start``: center x to expect on the first rows (one per row of
        ``rows``, e.g. last frame's line), used until two rows have matched."""
        geo = self.geometry
        out = Trace()
        miss = 0
        for i, (r, (xs, kinds, labels)) in enumerate(zip(rows, crossings)):
            hl, hr = geo.hl(r), geo.hr(r)
            hmin = min(hl, hr)
            tracking = len(out.rows) >= 2
            pred = self._extrapolate([(t.row, t.center) for t in out.rows[-5:]], r) if tracking else start[i]
            gate_c = max(3.0, (self.gate_fraction if tracking else self.first_gate_fraction) * hmin)
            if not xs:
                miss += 1
                if out.rows and miss > self.max_miss_rows:
                    break
                continue
            pred_l = self._side_prediction(out.rows, "left", r, pred - hl)
            pred_r = self._side_prediction(out.rows, "right", r, pred + hr)
            c = self._nearest(xs, kinds, pred, gate_c, _CENTER_COST, exclude=-1)
            mid = xs[c] if c >= 0 else pred
            gate_l = max(3.0, (self.gate_fraction if pred_l[1] else self.first_gate_fraction) * hl)
            gate_r = max(3.0, (self.gate_fraction if pred_r[1] else self.first_gate_fraction) * hr)
            # A border is the FIRST line out from the center (nothing lies between the dash and
            # its border): a farther line that fits the prediction better is another track part.
            # Untracked: anywhere from 0.3 to 1.6 half-widths out, so a wrongly learned width
            # cannot lock the true (nearer) border out; tracked: near its own trend.
            lft = self._first_outward(xs, kinds, mid - 0.3 * hl, -1, pred_l[0], gate_l, exclude=c,
                                      span=None if pred_l[1] else (mid - 1.6 * hl, mid - 0.3 * hl))
            rgt = self._first_outward(xs, kinds, mid + 0.3 * hr, +1, pred_r[0], gate_r, exclude=c,
                                      span=None if pred_r[1] else (mid + 0.3 * hr, mid + 1.6 * hr))
            xc = xs[c] if c >= 0 else None
            xl = xs[lft] if lft >= 0 else None
            xr = xs[rgt] if rgt >= 0 else None
            # Consistency. With the dash seen, the borders are simply the first lines out from it
            # (their distance is what the geometry learns from - it may differ from the model:
            # the dash is not mid-way and the lane looks wider when the car is yawed). Without
            # it, two borders must agree on where the center is.
            tol = max(4.0, 0.35 * hmin)
            cl = xl + hl if xl is not None else None
            cr = xr - hr if xr is not None else None
            if xc is None and cl is not None and cr is not None and abs(cl - cr) > tol:
                if abs(cl - pred) <= abs(cr - pred):
                    xr = cr = None
                else:
                    xl = cl = None
            if xc is None and xl is None and xr is None:
                miss += 1
                if out.rows and miss > self.max_miss_rows:
                    break
                continue
            miss = 0
            if xc is not None:
                center = xc
            else:
                parts = [v for v in (cl, cr) if v is not None]
                center = sum(parts) / len(parts)
            out.rows.append(TraceRow(
                row=float(r), center=float(center), left=xl, right=xr, dash=xc,
                dash_kind=int(kinds[c]) if xc is not None else NONE,
                left_kind=int(kinds[lft]) if xl is not None else NONE,
                right_kind=int(kinds[rgt]) if xr is not None else NONE,
                left_label=int(labels[lft]) if xl is not None else 0,
                right_label=int(labels[rgt]) if xr is not None else 0,
                dash_label=int(labels[c]) if xc is not None else 0))
        self._align_gap_rows(out)
        return out

    @staticmethod
    def _extrapolate(points: List[Tuple[float, float]], row: float) -> float:
        if len(points) == 1:
            return points[0][1]
        n = len(points)
        rm = sum(p[0] for p in points) / n
        xm = sum(p[1] for p in points) / n
        var = sum((p[0] - rm) ** 2 for p in points)
        if var < 1e-9:
            return xm
        slope = sum((p[0] - rm) * (p[1] - xm) for p in points) / var
        return xm + slope * (row - rm)

    def _side_prediction(self, rows: List[TraceRow], side: str, row: float,
                         fallback: float, max_rows_ago: float = 7.0) -> Tuple[float, bool]:
        """(predicted x, tracked?) of a border: its own trend if seen on the last rows."""
        pts = [(t.row, getattr(t, side)) for t in rows[-6:] if getattr(t, side) is not None]
        if len(pts) >= 2 and pts[-1][0] - row <= max_rows_ago:
            return self._extrapolate(pts[-4:], row), True
        return fallback, False

    @staticmethod
    def _first_outward(xs: List[float], kinds: List[int], start: float, direction: int, pred: float,
                       gate: float, exclude: int, span: Optional[Tuple[float, float]] = None) -> int:
        """Index of the first line beyond ``start`` going ``direction`` if it is near ``pred``
        (or, with ``span`` = (lo, hi), anywhere inside that x range)."""
        best, best_d = -1, None
        for k, x in enumerate(xs):
            if k == exclude or kinds[k] == DASH and abs(x - pred) > 0.5 * gate:
                continue
            d = (x - start) * direction
            if d > 0 and (best_d is None or d < best_d):
                best, best_d = k, d
        if best < 0:
            return -1
        x = xs[best]
        if span is not None:
            return best if min(span) <= x <= max(span) else -1
        return best if abs(x - pred) <= gate else -1

    @staticmethod
    def _nearest(xs: List[float], kinds: List[int], pred: float, gate: float, costs: dict, exclude: int) -> int:
        best, best_cost = -1, None
        for k, x in enumerate(xs):
            if k == exclude:
                continue
            dist = abs(x - pred)
            if dist > gate:
                continue
            cost = (dist + 1.0) * costs.get(kinds[k], 9.0)
            if best_cost is None or cost < best_cost:
                best, best_cost = k, cost
        return best

    def _align_gap_rows(self, trace: Trace) -> None:
        """Rows without a dash take the dash-vs-border bias of the nearest rows with both.

        The learned half-width is never exact; without this the center would hop sideways
        whenever a dash scrolls out of a scanline (the yellow line's jitter)."""
        geo = self.geometry
        pairs = []
        for t in trace.rows:
            if t.dash is None:
                continue
            implied = [v for v in ((t.left + geo.hl(t.row)) if t.left is not None else None,
                                   (t.right - geo.hr(t.row)) if t.right is not None else None) if v is not None]
            if implied:
                pairs.append((t.row, t.dash - sum(implied) / len(implied)))
        if not pairs:
            return
        pairs.sort()
        rows = np.array([p[0] for p in pairs])
        bias = np.array([p[1] for p in pairs])
        for t in trace.rows:
            if t.dash is None:
                t.center += float(np.interp(t.row, rows, bias))

    # -------------------------------------------------------------- geometry learning
    def learn(self, trace: Trace) -> bool:
        """Refine the half-widths from rows that saw the dash and a border (straight lanes only)."""
        rows = trace.rows
        if len(rows) < 5:
            return False
        r = np.array([t.row for t in rows])
        x = np.array([t.center for t in rows])
        coef = np.polyfit(r, x, 1)
        if float(np.sqrt(np.mean((np.polyval(coef, r) - x) ** 2))) > 4.0:
            return False  # bent: a scanline cuts the lane obliquely, its widths are inflated
        left = [(t.row, t.dash - t.left) for t in rows if t.dash is not None and t.left is not None]
        right = [(t.row, t.right - t.dash) for t in rows if t.dash is not None and t.right is not None]
        self.geometry.learn(left, right)
        return bool(left or right)

    # -------------------------------------------------------------- sweeps
    def sweeps(self, trace: Trace, labels: np.ndarray, kinds: np.ndarray, min_extent: float = 8.0,
               min_row: float = 8.0, depth: Optional[np.ndarray] = None,
               faint_level: float = 6.0, sheet: Optional[np.ndarray] = None) -> List[Sweep]:
        """Borders that turn sideways where their scanline trace ends (see the module docstring).

        Only the border's own blob counts (a corner is one continuous black line), and only its
        pixels near the end of the trace: they must leave the border's own straight trend
        sideways by at least 0.7 half-widths while staying within a few rows (a line running
        on toward the vanishing point, or blobs merging near the horizon, are not a turn). The
        top ``min_row`` rows hold the far sheet edge (a long thin dark band): no turns there.
        With ``sheet`` (the white-sheet mask) a turning line must also have sheet on BOTH sides
        (above and below it), as every track line has; the far edge of the sheet has not."""
        found: List[Sweep] = []
        rh, w = labels.shape
        for side, label_attr in (("left", "left_label"), ("right", "right_label")):
            seen = [t for t in trace.rows if getattr(t, side) is not None]
            if len(seen) < 3:
                continue
            top = seen[-1]
            x_t, r_t = float(getattr(top, side)), top.row
            lab = int(getattr(top, label_attr))
            if r_t < min_row or lab <= 0 or kinds[lab] == NONE:
                continue  # the top rows: the far sheet edge and everything merging at the horizon
            h = self.geometry.hl(r_t) if side == "left" else self.geometry.hr(r_t)
            band = max(6.0, 0.6 * h)
            r0, r1 = int(max(r_t - band, 0)), int(min(r_t + band, rh))
            sub = labels[r0:r1]
            # The border's own course: a line through its pixels below the end of the trace
            # (steadier than the scanline points for a slanted line). Not the rows of the turn
            # itself: the sideways part of the line there would bend the fit toward it.
            oy, ox = np.nonzero(sub == lab)
            oy = oy + r0
            # ... and only pixels on the traced border itself: the same blob may run on (a hairpin's
            # outer line comes back down beside the lane).
            tr = np.array([(t.row, float(getattr(t, side))) for t in seen[::-1]])  # ascending rows
            along = np.abs(ox - np.interp(oy, tr[:, 0], tr[:, 1])) <= 3.0
            below = (oy >= r_t + 2.0) & along
            if below.sum() >= 4 and np.ptp(oy[below]) >= 3:
                slope, icpt = np.polyfit(oy[below], ox[below], 1)
            else:
                slope, icpt = 0.0, x_t
                pts = [(t.row, float(getattr(t, side))) for t in seen[-6:]]
                if pts[0][0] - pts[-1][0] > 1e-6:
                    slope = (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])
                icpt = x_t - slope * r_t
            # The border's own blob, or one starting right at its end (the mask may break at the
            # corner, where the far line is thinnest).
            ri, xi = int(round(r_t)), int(round(x_t))
            near = labels[max(ri - 6, 0):ri + 2, max(xi - 8, 0):xi + 9]
            cands = {lab} | {int(v) for v in np.unique(near) if v and kinds[int(v)] != NONE}
            best: Optional[Sweep] = None
            for cand in cands:
                ys, xs = (oy, ox) if cand == lab else np.nonzero(sub == cand)
                if cand != lab:
                    ys = ys + r0
                up = ys <= r_t + 1.0
                ys, xs = ys[up], xs[up]
                if xs.size < 4:
                    continue
                trend = icpt + slope * ys
                for direction in (1, -1):
                    dev = (xs - trend) * direction
                    sel = dev > 2.0
                    if sel.sum() < 4:
                        continue
                    ext = float(dev[sel].max())
                    if ext < max(min_extent + 2.0, 0.7 * h):
                        continue
                    sx, sy = xs[sel], ys[sel]
                    if float(np.ptp(sy)) > 0.6 * float(np.ptp(sx)) + 2.0:
                        continue  # rises as much as it runs sideways: not a turn
                    if cand != lab and np.hypot(sx - x_t, sy - r_t).min() > 8.0:
                        continue  # a neighbour must start at the corner, not just pass nearby
                    if _crosses_center(trace, sx, sy, x_t, direction):
                        continue  # runs into the traced center: lines converging, not a corner
                    if best is None or ext > best.extent:
                        best = Sweep(direction, r_t, ext, side, _polyline(sx, sy, direction, x_t))
            if best is None and depth is not None and trace.rows and r_t - trace.rows[-1].row >= 4.0:
                # This border stops well below the rest of the corridor: an INNER corner, which
                # always turns away from the lane (right border -> right). Far away its sideways
                # part may be too faint for the line mask (1 px, blurred): look for a ridge.
                outward = 1 if side == "right" else -1
                ridge = _faint_ridge(depth, x_t, r_t, h, outward, faint_level, side)
                if ridge is not None and not _crosses_center(trace, ridge.points[:, 0], ridge.points[:, 1],
                                                             x_t, outward):
                    best = ridge
            if best is not None and (sheet is None or _between_sheet(sheet, best.points)):
                found.append(best)
        return found


def _crosses_center(trace: Trace, xs: np.ndarray, ys: np.ndarray, x0: float, direction: int) -> bool:
    """Does a sideways run from ``x0`` pass over the traced center line on the same rows?"""
    if xs.size == 0:
        return False
    lo, hi = float(ys.min()) - 1.0, float(ys.max()) + 1.0
    far = float(((xs - x0) * direction).max())
    for t in trace.rows:
        if lo <= t.row <= hi and t.dash is not None and 0.0 < (t.center - x0) * direction < far:
            return True
    return False


def _between_sheet(sheet: np.ndarray, points: np.ndarray, gap: int = 2, reach: int = 7,
                   need: float = 0.6) -> bool:
    """Is there white sheet just above AND just below most points of a sideways line?"""
    if len(points) == 0:
        return False
    rh, w = sheet.shape
    xs = np.clip(np.round(points[:, 0]).astype(int), 0, w - 1)
    ys = np.round(points[:, 1]).astype(int)
    ok = 0
    for x, y in zip(xs.tolist(), ys.tolist()):
        up = sheet[max(y - reach, 0):max(y - gap, 0), x]
        down = sheet[min(y + gap + 1, rh):min(y + reach + 1, rh), x]
        ok += bool(up.any()) and bool(down.any())
    return ok >= need * len(xs)


def _faint_ridge(depth: np.ndarray, x_t: float, r_t: float, h: float, direction: int, level: float,
                 side: str) -> Optional[Sweep]:
    """A faint line running sideways from ``(x_t, r_t)``: along at least half a half-width of
    columns, most columns have a black-hat response >= ``level`` within a few rows of the turn
    row, on a row that drifts smoothly (one line, not scattered specks)."""
    rh, w = depth.shape
    win = int(max(4.0, 0.4 * h))
    r0, r1 = max(int(r_t) - win, 0), min(int(r_t) + 2, rh)
    need = int(max(12.0, 0.6 * h))
    xs = (np.round(x_t) + direction * np.arange(4, 4 + need)).astype(int)
    xs = xs[(xs >= 0) & (xs < w)]
    if len(xs) < need or r1 - r0 < 2:
        return None
    block = depth[r0:r1, xs]
    prof = block.max(axis=0)
    rows = block.argmax(axis=0) + r0
    hit = prof >= level
    if hit.mean() < 0.75 or not hit[:4].any():
        return None  # must be continuous and start at the corner
    steps = np.abs(np.diff(rows[hit]))
    if steps.size and float(np.mean(steps)) > 1.5:
        return None
    return Sweep(direction, r_t, float(need), side, np.column_stack([xs[hit], rows[hit]]).astype(float), faint=True)


def _polyline(xs: np.ndarray, ys: np.ndarray, direction: int, x0: float, step: float = 6.0) -> np.ndarray:
    """Mean row of the pixels in x bins, ordered away from ``x0`` (the sideways part of a line)."""
    if xs.size == 0:
        return np.zeros((0, 2))
    dist = (xs - x0) * direction
    bins = (dist // step).astype(int)
    out = []
    for b in np.unique(bins):
        sel = bins == b
        out.append((float(xs[sel].mean()), float(ys[sel].mean())))
    return np.array(out, float)


# ---------------------------------------------------------------------------- filters
class SignalFilter:
    """Innovation-gated EMA for one control value.

    ``alpha`` while the value is steady; a jump larger than ``gate`` is damped to
    ``alpha * damping`` until a second sample within the next ``memory`` frames AGREES with it
    (within ``gate``) - then it is followed at full weight (so a real change costs one frame,
    while a single-frame glitch, or a spike of the opposite sign right after a real change, is
    damped; evidence seen only every other frame still confirms). ``release``
    (optional): a slower weight when the magnitude falls (the turn signal: commit fast, hold
    through a missed frame or a dash gap, let go gently).
    """

    def __init__(self, alpha: float, gate: float, damping: float = 0.2,
                 release: Optional[float] = None, memory: int = 2) -> None:
        self.alpha, self.gate, self.damping, self.release = alpha, gate, damping, release
        self.memory = memory
        self.value: Optional[float] = None
        self._pending: Optional[float] = None
        self._pending_age = 0

    def reset(self) -> None:
        self.value = None
        self._pending = None
        self._pending_age = 0

    def update(self, x: float) -> float:
        x = float(x)
        if self.value is None:
            self.value = x
            return self.value
        a = self.alpha
        if self.release is not None and abs(x) < abs(self.value):
            a = self.release
        if abs(x - self.value) > self.gate:
            confirmed = self._pending is not None and abs(x - self._pending) <= self.gate
            a = a if confirmed else a * self.damping
            self._pending, self._pending_age = x, 0
        elif self._pending is not None:
            self._pending_age += 1
            if self._pending_age >= self.memory:
                self._pending = None
        self.value = a * x + (1.0 - a) * self.value
        return self.value


class RailSmoother:
    """EMA of a border polyline sampled on fixed scanline rows (display only)."""

    def __init__(self, alpha: float = 0.45) -> None:
        self.alpha = alpha
        self.state: dict = {}

    def reset(self) -> None:
        self.state = {}

    def update(self, points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
        new = {}
        for x, r in points:
            key = int(round(r))
            old = self.state.get(key)
            new[key] = x if old is None or abs(old - x) > 25.0 else self.alpha * x + (1 - self.alpha) * old
        self.state = new
        return [(new[int(round(r))], r) for _, r in points]
