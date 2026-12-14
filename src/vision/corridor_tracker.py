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
# An outer border's faint bend across the lane counts only this near (depth ratio of its row,
# 0 = horizon, 1 = bottom of the ROI): farther, both borders and the dashes converge and any
# line across them looks like a bend (live run 6: false ones at 0.10-0.15, the real corner's
# bend from 0.27 on).
_OUTER_MIN_Q = 0.2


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


def demote_cut_dashes(kinds: np.ndarray, stats: np.ndarray, width: int) -> np.ndarray:
    """A DASH that touches the image's left or right edge becomes AMBIGUOUS: what is in view of a
    line cut by the edge says nothing of its length (a border's curved tip measures dash-sized)."""
    left = stats[:, cv2.CC_STAT_LEFT]
    cut = (left <= 0) | (left + stats[:, cv2.CC_STAT_WIDTH] >= width)
    kinds[(kinds == DASH) & cut] = AMBIGUOUS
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
    def learn(self, trace: Trace, straight_from_dashes: bool = False) -> bool:
        """Refine the half-widths from rows that saw the dash and a border (straight lanes only).

        ``straight_from_dashes``: judge "straight" by the dash crossings alone (when >= 5 rows saw
        one). A gap row's center comes FROM the half-widths, so with a prior far off (a lane
        wider than the camera prior: pink run 1, Dec 2026, half-widths 1.2-1.6x) the gap centers
        sit 20-30 px off the dashes, the line always looks bent - and the widths never learn."""
        rows = trace.rows
        if len(rows) < 5:
            return False
        ref = [t for t in rows if t.dash is not None] if straight_from_dashes else []
        ref = ref if len(ref) >= 5 else rows
        r = np.array([t.row for t in ref])
        x = np.array([t.dash if straight_from_dashes and t.dash is not None else t.center for t in ref])
        coef = np.polyfit(r, x, 1)
        if float(np.sqrt(np.mean((np.polyval(coef, r) - x) ** 2))) > 4.0:
            return False  # bent: a scanline cuts the lane obliquely, its widths are inflated
        left = [(t.row, t.dash - t.left) for t in rows if t.dash is not None and t.left is not None]
        right = [(t.row, t.right - t.dash) for t in rows if t.dash is not None and t.right is not None]
        self.geometry.learn(left, right)
        return bool(left or right)

    # -------------------------------------------------------------- turn timing
    def depth_ratio(self, row: float, rh: int) -> float:
        """q of a ROI row: its depth below the horizon / the bottom row's (1 = at the car)."""
        horizon = self.geometry.horizon_row
        return float((row - horizon) / max((rh - 1) - horizon, 1.0))

    @staticmethod
    def is_inner(sweep: Sweep) -> bool:
        """A border turning AWAY from the lane (right border -> right): the corner's inner apex."""
        return (sweep.side == "right") == (sweep.direction > 0)

    def apex_ratio(self, sweep: Sweep, rh: int, focal: float, lane_width: float) -> float:
        """Depth ratio of the corner's INNER apex, where the car must start turning.

        An inner sweep is the apex itself. An outer one (the far border running ACROSS the lane)
        lies a lane width farther along the ground: ground distance ``Z = focal / d`` (camera
        height 1), ``lane_width`` in the same units (the configured width: far rows make the
        learned one, and Z there, too sensitive to the horizon)."""
        q = self.depth_ratio(sweep.row, rh)
        if self.is_inner(sweep):
            return q
        geo = self.geometry
        d = max(sweep.row - geo.horizon_row, 1.0)
        z = focal / d - lane_width
        if z <= 1e-6:
            return 1.0
        return float(min(focal / max((rh - 1) - geo.horizon_row, 1.0) / z, 1.0))

    def inner_wall(self, trace: Trace, direction: int, rh: int, near_q: float, min_share: float = 0.6) -> bool:
        """The border on the INSIDE of a turn (right border for a right turn) still runs on beside
        the car: traced on most scanlines below depth ratio ``near_q`` AND on past it. The corner's
        apex is then still beyond the near zone: turning in now cuts across that border (live
        run 7: full lock 2-3 car lengths early, over the inner border into the blank middle)."""
        side = "right" if direction > 0 else "left"
        near = [t for t in trace.rows if self.depth_ratio(t.row, rh) >= near_q]
        if len(near) < 3:
            return False
        if sum(getattr(t, side) is not None for t in near) < min_share * len(near):
            return False
        beyond = [t for t in trace.rows if self.depth_ratio(t.row, rh) < near_q and getattr(t, side) is not None]
        return len(beyond) >= 2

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
            if best is None and depth is not None:
                best = self._faint_turn(trace, depth, side, x_t, r_t, slope, faint_level, min_row)
            if best is not None and (sheet is None or _between_sheet(sheet, best.points)):
                found.append(best)
        return found

    def _faint_turn(self, trace: Trace, depth: np.ndarray, side: str, x_t: float, r_t: float, slope: float,
                    level: float, min_row: float) -> Optional[Sweep]:
        """A corner whose sideways part is too faint for the line mask (1 px far away, or blurred
        by the car's motion): a ridge in the black-hat ``depth``, running sideways from where the
        border's line really ENDS.

        The scanline trace of a far, blurred border often stops before the line does, so the
        line is first followed on in the black-hat (``_line_end``). If it runs on toward the
        horizon there is no corner in view (live run 6, Dec 2026: the old search started at the
        trace's end and took the paper's own edge, converging on the outer border near the
        horizon, for a corner - a false hard "turn left" on two straights). Where it ends:

        * well below the rest of the corridor: an INNER corner, which turns away from the lane
          (right border -> right);
        * at or past the top of the dashes, and not far off near the vanishing point (depth ratio
          >= ``_OUTER_MIN_Q``): the OUTER border bending ACROSS the lane in front of the car
          (left border -> right). Its sideways part must pass above the dashes.

        Either way a corner is an L: the line leaves the border's end one way only. A ridge both
        ways is a line crossing past the end (a T: the far end of the straight seen across both
        borders, the band where everything converges near the horizon) and says nothing about
        which way to turn (live run 6: every such case near the horizon).
        """
        end = _line_end(depth, x_t, r_t, slope, level, min_row)
        if end is None:
            return None
        x_e, r_e = end
        geo = self.geometry
        h = geo.hl(r_e) if side == "left" else geo.hr(r_e)
        dash_rows = [t.row for t in trace.rows if t.dash is not None]
        dash_top = min(dash_rows) if dash_rows else None
        horizon = geo.horizon_row
        q = (r_e - horizon) / max(depth.shape[0] - 1 - horizon, 1.0)
        if r_e - trace.rows[-1].row >= 4.0:
            direction, outer = (1 if side == "right" else -1), False
        elif dash_top is not None and r_e <= dash_top + 2.0 and q >= _OUTER_MIN_Q:
            direction, outer = (-1 if side == "right" else 1), True
        else:
            return None
        ridge = _faint_ridge(depth, x_e, r_e, h, direction, level, side)
        if ridge is None or _crosses_center(trace, ridge.points[:, 0], ridge.points[:, 1], x_e, direction):
            return None
        if outer and float(ridge.points[:, 1].max()) > dash_top + 1.0:
            return None  # runs down into the lane: not the line across its far end
        if _faint_ridge(depth, x_e, r_e, h, -direction, level, side) is not None:
            return None  # a T, not an L
        return ridge


def _line_end(depth: np.ndarray, x_t: float, r_t: float, slope: float, level: float,
              min_row: float) -> Optional[Tuple[float, float]]:
    """Follow a border's line up from the end of its trace ``(x_t, r_t)`` in the black-hat:
    row by row along its slope (``slope`` = dx per row), re-centred on the response but never
    more than 1 px a row off its course (a corner bends it away faster), bridging single weak
    rows. Returns where it ends (x, row), or None if it runs on above ``min_row`` (toward the
    horizon: no corner in view)."""
    rh, w = depth.shape
    x, r = float(x_t), int(round(r_t))
    end = (x, float(r))
    misses = 0
    for y in range(r - 1, -1, -1):
        pred = x - slope  # one row up
        lo, hi = int(round(pred)) - 1, int(round(pred)) + 2
        if lo < 0 or hi > w:
            return end  # leaves the image sideways: ends here as far as we can see
        seg = depth[y, lo:hi]
        if float(seg.max()) >= level:
            x = float(lo + int(seg.argmax()))
            end = (x, float(y))
            misses = 0
        else:
            x = pred
            misses += 1
            if misses >= 2:
                break
        if y < min_row:
            return None
    return end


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
    row, on a row that drifts smoothly (one line, not scattered specks).

    The line must START at the border's end (its first columns within a few rows of ``r_t``) and
    is then FOLLOWED column by column, at most 2 rows up or down per column: a corner is the
    border itself bending sideways. Live run 6 (Dec 2026): every false ridge of the old
    per-column search began 7-21 rows above the border's end or hopped 3-22 rows between
    columns (the paper edge, carpet texture next to the sheet), and near a real corner the old
    search hopped between the corner's line and the sheet's far edge above it."""
    rh, w = depth.shape
    need = int(max(12.0, 0.6 * h))
    xs = (np.round(x_t) + direction * np.arange(4, 4 + need)).astype(int)
    xs = xs[(xs >= 0) & (xs < w)]
    if len(xs) < need:
        return None
    tol = int(round(max(3.0, 0.12 * h)))
    ri = int(round(r_t))
    r0, r1 = max(ri - tol, 0), min(ri + 3, rh)
    if r1 - r0 < 2:
        return None
    # The sideways part stays in a band from the turn row up (the old search window): never
    # down along the border's own slanted line below its end.
    band_lo, band_hi = max(ri - int(max(4.0, 0.4 * h)), 0), min(ri + 3, rh)
    # Start: the strongest response near the border's end in the first 4 columns.
    first = depth[r0:r1, xs[:4]]
    if float(first.max()) < level:
        return None
    row = r0 + int(np.unravel_index(int(first.argmax()), first.shape)[0])
    rows = np.empty(len(xs), int)
    hit = np.zeros(len(xs), bool)
    for k, x in enumerate(xs.tolist()):
        a, b = max(row - 2, band_lo), min(row + 3, band_hi)
        seg = depth[a:b, x]
        if float(seg.max()) >= level:
            row = a + int(seg.argmax())
            hit[k] = True
        rows[k] = row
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
