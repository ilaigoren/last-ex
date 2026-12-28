"""OpenCV lane detector tuned on the real FPV footage in ``videos/``.

What the real track looks like (measured from the course videos, 1920x1080 @ 25 fps):
  * The road is a dark navy play-mat: HSV hue 100-125, saturation 35-150, value 20-110.
  * Road markings are white (low saturation, bright): dashed center line + edge lines.
  * Next to the road: sand/yellow areas, green grass, red/white kerbs, then a wooden floor.
  * The camera sits a few cm above the mat, so the road only starts ~55% down the frame.

How the detector works:
  1. Shrink the frame to ``process_width`` pixels wide (speed).
  2. Keep only the region of interest (ROI): the lower part of the image.
  3. Mark "asphalt" pixels with an HSV colour range, then close small gaps
     (white dashes, glare speckles) with a wide morphological kernel.
  4. Find the white dashes of the center line: pixels that are unsaturated and
     much brighter than this frame's asphalt (a ratio, so dim dashes in dark clips
     count too) with asphalt on both sides of them. Connected blobs that are too
     small or too long to be a dash at their depth (speckles, edge lines, glare)
     are dropped.
  5. Walk dense horizontal scanlines from the bottom up. On each one, find the
     road run that continues the trace below it. If a dash lies on the scanline
     near the expected center, the center IS the dash centroid. Otherwise (a gap
     between dashes) use the middle of the asphalt run, shifted by the offset
     between dash and asphalt middle measured on nearby rows, so the gap rows
     line up with the dashes instead of pulling the line sideways.
     If the trace found (almost) no dashes, it is retried from the lowest dash of
     the longest dash chain in the lower ROI.
  6. Where the scanlines stop (sharp bend, road running sideways across the
     image), follow the dashes as a 2D chain: from the last dash, hop to the
     next dash blob roughly in the direction of travel (or along the last dash's
     own axis, when the road turns sideways).
  7. Steering: a straight line through the scanline centers gives the near and
     far offsets (not smoothed). Drawing: a smooth parametric curve x(s), y(s)
     along the arc length through all points (so it can run sideways), with an
     adaptive exponential moving average over time.

Track colour themes (``track_theme``):
  * ``dark``  - the play-mat above: navy road, WHITE dashed center line (default).
  * ``light`` - inverted mats: a WHITE road with a BLACK dashed center line and solid black
    edge lines, on a dark floor. Only the mask step (2-4) differs: the road is the white
    surface (HSV range ``light_lower``/``light_upper``) and dashes are dark blobs inside
    it. Dark pixels are NOT bridged into the road like white ones are in the dark theme
    (the mat continues past the black edge line), so the edge lines stay road borders;
    only accepted dashes and tiny specks are filled in. The white run's middle is no guide
    (the mat continues past the edges), so the line is built from the dashes alone, and a
    frame only counts as found when the scanlines locked onto at least ``light_min_dashes``
    dashes and white fills at least ``light_min_road_fraction`` of the ROI (a white wall or
    a hand in front of the lens is not a lane).
  * ``pink``  - a PINK sheet with thin WHITE lines (black ones work too) on a floor of any
    brightness: the same three-line corridor tracker as ``light`` (centering, inner-wall guard,
    turn commit, hairpin), fed by colour instead of brightness - the sheet is its hue range
    (``color_sheet_lower``/``color_sheet_upper``), and a line is anything thin that is less
    coloured or darker than the sheet (see ``color_line_level``). Set it explicitly.
  * ``auto``  - votes over the first ``auto_theme_frames`` frames that show a mat (navy vs
    white pixels in the ROI; frames with neither, e.g. the car still in someone's hand,
    abstain) and then locks, so a moment of the camera pointing elsewhere cannot flip it.
    It chooses between ``dark`` and ``light`` only.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple

import cv2
import numpy as np

from src.interfaces.lane_detector import LaneDetector
from src.models.data_models import BorderView, DetectionResult
from src.vision.corridor_tracker import (AMBIGUOUS, DASH, NONE, CorridorGeometry, CorridorTracker,
                                         SignalFilter, Trace, TraceRow, classify_blobs, demote_cut_dashes,
                                         extract_thin_lines)


@dataclass
class LaneDetectorConfig:
    process_width: int = 320
    roi_top: float = 0.55          # ROI starts at this fraction of image height
    roi_bottom: float = 1.0        # ...and ends here
    horizon: float = 0.48          # where the road would vanish (fraction of height)
    n_scanlines: int = 28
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
    # Learn width_slope online from rows that show both road edges. On a light mat the white
    # run is the whole mat (and a light floor), not the lane, so learning drifts (2.2 -> 5.6 on
    # the real car) and inflates dash sizes, margins and chain hops: the live preset turns it
    # off and uses the lane width measured on the car's camera instead.
    learn_width: bool = True

    # ---- dashed center line (all pixel sizes at process_width resolution)
    dash_max_saturation: int = 80     # dashes are white / light grey
    # Brightness relative to the frame's own road (median V of the road mask): dashes are
    # ~3x brighter than the asphalt, the grey chevrons and the mat texture only ~2x. This
    # keeps dim dashes in dark clips and drops chevrons in bright ones.
    dash_value_ratio: float = 2.3
    dash_min_value: int = 80          # absolute floor
    dash_vertical_bridge_px: int = 10  # asphalt above AND below (dashes of sideways roads)
    dash_min_area: int = 2
    dash_area_per_depth2: float = 0.004  # near dashes are big: min area = this * depth^2
    dash_min_on_road_fraction: float = 0.5  # share of a blob with asphalt on both sides
    dash_max_length_fraction: float = 0.17  # longer blobs are edge lines, not dashes
    # A dash on a scanline is used when it lies within this fraction of the road width
    # (at that depth) of the expected center.
    dash_margin_fraction: float = 0.35
    dash_min_margin_px: float = 5.0
    # Gap rows (asphalt middles) farther than this fraction of the road width from the
    # line through the dash points are dropped.
    gap_tolerance_fraction: float = 0.2
    # Weight of a dash row in the fits: the same as a row that saw both road edges. Gap
    # rows are already shifted onto the dash line, and equal weights keep the fit from
    # wobbling as the dashes scroll past the scanlines (steadier steering).
    dash_weight: float = 1.0
    # 2D dash chain beyond the scanlines (sharp curves, sideways road):
    chain_max_dashes: int = 8
    chain_gap_factor: float = 1.1     # max step = factor * road width at that depth
    chain_min_gap_px: float = 8.0
    chain_max_turn_deg: float = 50.0  # max change of direction from one dash to the next
    chain_max_total_turn_deg: float = 100.0  # ...and over the whole chain (no hooks)
    # A dash is elongated along the road: for blobs at least this elongated (major/minor
    # axis), the step to it must agree with its own axis within chain_axis_tolerance_deg.
    chain_axis_min_elongation: float = 1.8
    chain_axis_tolerance_deg: float = 35.0

    # The drawn yellow line only (steering offsets are NOT smoothed, so the PID stays
    # responsive): an exponential moving average of the curve, taken point by point at
    # the same arc length from the car, so the whole line glides instead of snaking.
    # The EMA weight of the newest frame adapts to how far the line moved (mean shift):
    # draw_smoothing_alpha while it is steady (no twitching), rising linearly to
    # draw_fast_alpha between the two shift thresholds (fractions of the width), so the
    # line keeps up with real turns instead of lagging behind them.
    draw_smoothing_alpha: float = 0.3
    draw_fast_alpha: float = 0.6
    draw_fast_from_fraction: float = 0.015
    draw_fast_full_fraction: float = 0.08
    draw_n_points: int = 24
    draw_extend_fraction: float = 0.35  # max gap (of the ROI height) bridged to the bottom
    # When the lane drops out for a frame or two, keep drawing the last line this many
    # frames (the frame is still reported as lost: found=False, the PID sees no line).
    draw_hold_frames: int = 3
    draw_reset_after_lost: int = 3    # forget the smoothed line after this many lost frames
    # A drawn line that suddenly lands this far away (mean shift, fraction of the width)
    # for ONE frame is probably a detection glitch: it gets only draw_outlier_damping of
    # the normal weight. If the jump is still there next frame, it is real and is followed.
    draw_outlier_fraction: float = 0.15
    draw_outlier_damping: float = 0.25

    # ---- track colour theme (see the module docstring)
    track_theme: str = "dark"         # "dark" | "light" | "pink" | "auto"
    auto_theme_frames: int = 25       # auto: votes needed (1 s at 25 fps), then locked
    # auto, lane votes (False = colour votes, below): a frame votes only for a theme whose LANE it shows -
    # light: the light sheet (its own gate) carrying >= 2 dash-sized thin dark lines with sheet across
    # them; dark: navy road carrying >= 2 accepted white dashes. Anything else abstains. Colour alone voted
    # for whatever filled the view before the car was on the track: on the first 400 frames of the 30
    # archived live runs it locked dark 6 times (the bluish grey floor is inside the navy range) and voted
    # light for white walls, and on a dim white sheet (V ~104, below the white range) it locked dark.
    auto_lane_vote: bool = False
    # ... a light vote's dashes are INK: at their darkest at most this share of the sheet's median
    # brightness (black lines on the live frames and white_track.mp4: median 0.12-0.57; the sheet
    # being found by its own level, a plain bluish grey floor is a "sheet" too, and its noise
    # specks pass as dashes - but at 0.75-0.88: they voted light on every frame).
    auto_light_dash_ratio: float = 0.6
    # auto: a frame only votes when it shows enough of a mat - navy road covering this share of
    # the ROI (>= 45 % on the real play-mat videos), or white covering light_min_road_fraction
    # (>= 74 % on white_track.mp4). Off-mat frames (car in a hand, wall, floor) abstain, so they
    # cannot lock the wrong theme.
    auto_min_navy_fraction: float = 0.15
    # light theme: HSV range of the white road surface (measured on white_track.mp4: mat
    # S 5-30, V 155-170; dark floor V 40-75)
    light_lower: Tuple[int, int, int] = (0, 0, 110)
    light_upper: Tuple[int, int, int] = (179, 70, 255)
    light_dash_value_ratio: float = 0.5  # dashes are darker than this * the road's median V
    light_min_dashes: int = 2         # scanline dash rows needed for a light frame to count as found
    # The car sits ON the mat, so white road fills most of the ROI (>= 55 % on every driving
    # frame of white_track.mp4); hand-held shots of white walls fill ~30 %. Below this: lost.
    light_min_road_fraction: float = 0.45
    # light theme: white-road pixels must also reach this fraction of the ROI's 90th-percentile
    # brightness (0 = off). The real car's mat lies on a LIGHT grey floor that passes the
    # absolute HSV range (mat V 142-188, floor 91-125: always ~0.65x the mat in the same frame),
    # so without it the mat border looks like road and a car facing off the mat "sees" a lane.
    light_relative_value: float = 0.0
    # light theme: an elongated dash must have mat on both sides PERPENDICULAR to its own axis
    # (a dash of a sideways lane: mat above and below). Off = either direction counts, which
    # also lets pieces of the mat border pass (mat beside them along the border, floor beyond).
    light_perpendicular_dash_test: bool = False
    # light theme, adaptive sheet (False = the HSV range above): the white sheet is found by its OWN
    # level in each frame instead of absolute thresholds. Whiteness W = V - light_sheet_sat_weight * S
    # (bright AND neutral); sheet = W >= light_sheet_ratio * W_ref, W_ref = the ROI's 90th percentile of W
    # over pixels that are not blown out (V < 250, so ceiling-light glare cannot raise it), and V >=
    # light_sheet_min_value, S <= light_upper's S. The line image is the brightness scaled so the sheet's
    # median sits at light_line_level (exposure-independent contrast, as on pink).
    # On the four live light-track frames in tests/data (weight 1, ratio 0.68) it keeps ~85 % of the old
    # mask (the vignetted sheet corners drop out) and drops even a floor at 0.74 x the sheet, S 22.
    # Why (Dec 2026, white_track.mp4 under the real car's conditions): 38 % darker exposure puts the
    # sheet at V ~104, under light_lower's absolute 110 - the lane was found on 11 % of the on-lane
    # frames, and auto locked DARK and drove the white sheet at full lock; a light grey floor (S 22-33,
    # V 0.65-0.74 x the sheet) passed the white range and the relative gate (0.75 x p90), so hand-held
    # views over it were taken for a lane on 56-74 % of their frames. The archived room's floor is bluish
    # grey (H 95, S 29, V 99): neutral enough for S <= 70, but its whiteness is ~0.4 x the sheet's.
    light_adaptive_sheet: bool = False
    light_sheet_ratio: float = 0.68
    light_sheet_sat_weight: float = 1.0
    light_sheet_min_value: int = 60
    light_line_level: float = 180.0
    # ... and a white sheet is the brightest surface in view: its median V must reach this share of the
    # ROI's 75th-percentile V (blown-out pixels aside), else there is no white sheet in view. Without it
    # the most neutral surface won whatever its brightness: beside the pink sheet (S ~118) the bluish grey
    # floor became "the white sheet" on all 30 archived pink runs. Measured: a white sheet's median is
    # >= 0.88 x that level (5th percentile, white_track.mp4 under every emulated live condition, and the
    # live test frames 0.97); the floor/wall candidates beside the pink sheet 0.77 (median).
    light_sheet_brightest: float = 0.85
    # light corridor: the on-the-sheet gate (0 = light_min_road_fraction). The lane widths are still
    # learned only with the sheet filling light_min_road_fraction of the ROI. With the live camera the
    # sheet's share of the ROI falls under 0.45 wherever the car runs along the sheet's edge or faces an
    # outer corner, the lines in plain view: lost at 0.45, and the car stopped (white_track.mp4 frames
    # 358-366; on the 30 archived pink runs the sheet filled < 45 % of the ROI on 14 % of the driving
    # frames, < 30 % on 7 %). It cannot go much lower: a car lifted off the sheet and turned on its side
    # sees white walls and hands at 0.17-0.32, and the tracker follows their edges (white_track.mp4's
    # hand-held frames 696-790: taken for a lane on 43 % at 0.15, 8 % at 0.3).
    light_min_sheet_fraction: float = 0.0
    # light corridor, fresh start: a lane found with ONE dash only needs BOTH borders traced (>= 3 rows
    # each) - or one border all along the trace (>= 3/4 of its rows: in a corner the inner border is
    # out of view) - not 6 border rows on any side. With the lower sheet gate, the car on the mat's
    # margin facing a lane that runs ACROSS the view (live_mat_border.png: 6 + 2 border rows of 11)
    # otherwise started on one sideways dash plus the mat border's pieces.
    light_fresh_both_borders: bool = False

    # ---- pink theme: a COLOURED sheet with thin lines on it - white (or black) - on a floor of any
    # brightness. Brightness cannot tell this sheet from its lines (white ink V ~255 vs pink ~238)
    # nor from a light grey floor (V 150-190), but colour can: the sheet is the only strongly
    # coloured surface, and ink of either colour is not (pink_track photo, Dec 2026: sheet hue 172,
    # S 111-117; floor tiles hue 17-22, S 25; black marker and white paint both neutral).
    # The sheet: HSV range; a lower hue above the upper one wraps past 179 (pink: 140..179 + 0..8;
    # 140 keeps pink lit by the car's blue underbody LEDs, which pulls it toward purple).
    color_sheet_lower: Tuple[int, int, int] = (140, 50, 60)
    color_sheet_upper: Tuple[int, int, int] = (8, 255, 255)
    # The image the thin-line step runs on: min(brightness, chroma), each scaled so the sheet sits
    # at color_line_level - a line is anything thin that is darker OR less coloured than the sheet.
    # chroma = S * V / (V + color_chroma_soft): black ink's hue is noise, so dark pixels count as
    # uncoloured however saturated OpenCV calls them.
    color_line_level: float = 180.0
    color_chroma_soft: float = 60.0
    # On the sheet at all: the sheet's share of the ROI (pink's light_min_road_fraction). Colour
    # keeps the floor out of the sheet, so this share is honest - and on a sheet whose outer
    # border runs close to its edge it falls to 0.14-0.3 at every outer corner, the lines still
    # in plain view (pink run 1, Dec 2026: lost at 0.45 at four corners, and the car stopped).
    # Off the sheet, carried, or a hand in front of the lens: 0-0.1.
    color_min_sheet_fraction: float = 0.1
    # The sheet is ONE colour: the hue of its pixels spreads little (inter-quartile range 2-9 on
    # the driving frames of pink run 1, <= 12 at worst, blue LED glow included). Skin passes the
    # pink hue range too, but spreads widely (10-33, median 26): a hand in front of the lens. Wider
    # than this = not the sheet, lost at once (0 = off). Run 1 reported a lane on 74 of 111 frames
    # of a hand at the lens, and its widths learned from them stuck (right side 59 px of 148).
    color_max_hue_spread: float = 14.0
    # Pink only: a blob cut by the image's side edge is never a DASH (see _detect_corridor). Pink's
    # dashes are long for the dash model (1.0x its length, median; light's 0.6-0.75x), so a cut
    # border tip passes as one. Off for light / dark: their behaviour stays exactly as it was.
    color_cut_blobs_not_dashes: bool = True
    # Pink only: the lane does not hop over its own border from one frame to the next (_keeps_lane). A
    # doubtful frame retries the trace from every dash-sized blob, and the best score could be a trace
    # shifted one line over: at the lobe the left border became the center and the stop sign beside it
    # the left border (run 2026-12-28_13-46-25 frame 238: center x 327 -> 145 px in one frame, offset
    # +0.73 -> +0.06, the wheel steered off the sheet). Off for light / dark.
    color_keep_lane: bool = True
    # Pink only: the lane lies on the sheet (_onto_sheet). Off the lane's outer side only its outer
    # border is left in view, and the trace took it for the inner one: the center then lay a half-width
    # out on the bare floor and read "nearly centered" with the car over a half-lane outside (run
    # 2026-12-28_15-59-26: 58 such frames; the corner lock let go in the lobe at frame 822 and in the finger
    # at 659, both times off the sheet). A one-border center on the floor moves to the border's sheet side.
    color_lane_on_sheet: bool = True

    # ---- light theme: three-line corridor tracker (src/vision/corridor_tracker.py). Off = the
    # dash-only light detector above (kept for comparison / regression).
    light_corridor: bool = True
    corridor_line_kernel: int = 11        # black-hat window: dark strokes thinner than this are lines
    corridor_min_contrast: int = 18       # a line is at least this much darker than the white around it
    # A corner's far sideways line can be 1 px and blurred (black-hat 7-19 on the live run): where a
    # border ends early, a sideways ridge this strong (and 3x the sheet's noise) still counts.
    corridor_faint_contrast: float = 6.0
    corridor_rel_contrast: float = 0.22   # ...and at least this fraction of that white level
    # The white around a line must reach this share of the ROI's bright level: the floor beyond the
    # sheet is ~0.3-0.55x, the sheet's own vignetted corners ~0.6x (live run).
    corridor_sheet_fraction: float = 0.55
    # A turning border must have sheet (V >= this * p90) just above AND below it; the far edge
    # of the sheet (floor or wall beyond) is a long sideways dark line too.
    corridor_sweep_sheet: float = 0.65
    # More line pixels than this share of the ROI = a textured floor / carpet (22-30 %), not the
    # sheet (2-10 %): lost.
    corridor_max_line_density: float = 0.15
    corridor_row_step: int = 2            # scanline spacing in ROI rows
    corridor_dash_len: float = 4.0        # image length of a dash: base + per_d2 * depth^2 (px)
    corridor_dash_len_per_d2: float = 0.0055
    corridor_min_rows: int = 4            # scanlines that must see the corridor
    corridor_memory_frames: int = 8       # last frame's line guides the next for this long
    corridor_coast_frames: int = 2        # a lost frame right after a steady lane repeats it
    corridor_geometry_rate: float = 0.3   # how fast the learned half-widths follow a new frame
    # Focal length in process pixels (~100 deg horizontal view at 320 px): only scales how far
    # ahead along the ground the lookahead point sits (see _along_path).
    corridor_focal_px: float = 130.0
    # Turn signal (curvature): a border running sideways at depth ratio q (turn row's depth /
    # the bottom row's, 1 = at the car) gives turn_min at q <= turn_far, rising to 1 at turn_near.
    corridor_turn_far: float = 0.12
    corridor_turn_near: float = 0.45
    corridor_turn_min: float = 0.35
    # Rate a sweep by the depth ratio of the corner's INNER apex (an outer border running across
    # the lane lies a lane width beyond it) instead of its own row.
    corridor_turn_apex: bool = False
    # Inner-wall guard (0 = off): while the border on the inside of the turn is still traced below
    # depth ratio wall_q and on past it, that turn's signal is capped at wall_cap (below the live
    # controller's full-lock commit), so the offset terms keep the car in its lane until the apex.
    corridor_wall_q: float = 0.0
    corridor_wall_cap: float = 0.35
    # Hairpin (0 = off): the inner-wall guard does not hold a turn back once the OUTER border of
    # the same turn, running across the lane in front, places the corner's apex at or past this
    # depth ratio. Two apex estimates then disagree, and the inner border running on is a hairpin's
    # island (its rounded tip lies beyond where a U-turn must start), not a wall beside a straight.
    corridor_wall_outer_q: float = 0.0
    # ... and only once the inner border's trace (the island) ends at this depth ratio or nearer:
    # turning in while the tip is still far cuts across the island (closed-loop model).
    corridor_wall_tip_q: float = 0.0
    # ... and only while the (filtered) lookahead already leans into the turn by this much: the
    # dashed centre line curves round a hairpin's island tip, so the lane ahead bends with it
    # (live run 9: +0.35 .. +0.43), while in front of a 90-degree corner the dashes still run
    # straight up to the corner (closed-loop model: +0.04 .. +0.22 - lifted there, it turned in early).
    corridor_wall_lead: float = 0.0
    # Hairpin hold (0 = off): once such a turn is committed (filtered signal >= uturn_arm), the
    # signal stays at its peak for up to this many frames after the hairpin was last seen - a
    # U-turn needs full lock for its whole 180 degrees, but its borders sweep only at the start.
    # It ends early once the car has turned past the lane (the lane ahead lies the other way:
    # lookahead * direction < -uturn_exit), cut inside (offset * direction < -uturn_inside), or the
    # other way turns (signal <= -uturn_arm). While it holds, no hairpin the other way is recognised.
    corridor_uturn_frames: int = 0
    corridor_uturn_arm: float = 0.4
    corridor_uturn_exit: float = 0.15
    corridor_uturn_inside: float = 0.35
    # ... or (0 = off) once the lookahead has fallen this far below its peak since the hold began:
    # the lane ahead swings back to straight, so the turn is done. Round a hairpin it keeps leaning
    # in until the exit; after a 90-degree corner taken for one it falls at once (closed-loop model).
    corridor_uturn_settle: float = 0.0
    # Control-value filters: EMA weight of a new frame; jumps beyond the gate wait one frame.
    corridor_offset_alpha: float = 0.65
    corridor_lookahead_alpha: float = 0.55
    corridor_gate: float = 0.35
    corridor_turn_attack: float = 0.75
    corridor_turn_release: float = 0.3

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

    def with_theme(self, theme: Optional[str]) -> "LaneDetectorConfig":
        """This config with ``track_theme`` replaced (``None`` keeps it)."""
        if theme is None:
            return self
        return replace(self, track_theme=theme)


THEMES = ("auto", "dark", "light", "pink")
# Themes driven by the three-line corridor tracker (thin lines on a sheet; see _sheet_and_lines).
SHEET_THEMES = ("light", "pink")


def _fit_line(rows, xs, weights) -> Optional[Tuple[float, float]]:
    """Weighted least-squares line x = slope * row + intercept.

    Closed form in plain Python: it runs once per scanline on a handful of points,
    where numpy's call overhead would dominate.
    """
    sw = sum(weights)
    if len(rows) < 2 or sw <= 0:
        return None
    rm = sum(w * r for w, r in zip(weights, rows)) / sw
    xm = sum(w * x for w, x in zip(weights, xs)) / sw
    var = sum(w * (r - rm) ** 2 for w, r in zip(weights, rows))
    if var < 1e-9:
        return None
    slope = sum(w * (r - rm) * (x - xm) for w, r, x in zip(weights, rows, xs)) / var
    return slope, xm - slope * rm


class _Masks(NamedTuple):
    road: np.ndarray       # uint8 road mask of the ROI
    dash: np.ndarray       # bool, pixels of accepted dash blobs
    labels: np.ndarray     # int32 blob label of every bright pixel (0 = none)
    centroids: np.ndarray  # (n_labels, 2) blob centroids (x, row); only accepted ones are used
    accepted: np.ndarray   # bool per label
    roi_top: int           # first ROI row at process resolution
    axes: np.ndarray       # (n_labels, 2) unit main axis of each blob (x, row)
    elongation: np.ndarray  # major / minor axis length per blob


class _Point(NamedTuple):
    x: float
    row: float
    weight: float
    is_dash: bool
    asphalt_x: Optional[float]  # asphalt-run middle on this row (None if not informative)


class CVLaneDetector(LaneDetector):
    """Classical-CV lane-center detector that locks onto the dashed center line
    (white on a dark road, or black on a light road - see ``track_theme``)."""

    def __init__(self, config: Optional[LaneDetectorConfig] = None) -> None:
        self.config = config or LaneDetectorConfig()
        cfg = self.config
        self._width_slope = cfg.width_slope
        self._last_bottom_x: Optional[float] = None  # in normalised [0, 1] image coords
        self._draw_state: Optional[np.ndarray] = None  # smoothed (n, 2) drawn points, near -> far
        self._lost_frames = 0
        self._jump_frames = 0  # consecutive frames whose drawn line jumped far
        self._drawn: Tuple[Tuple[int, int], ...] = ()  # last drawn points (held while lost)
        kw, kh = cfg.close_kernel
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._bridge_kernel = np.ones((1, cfg.white_bridge_px), np.uint8)
        self._vbridge_kernel = np.ones((cfg.dash_vertical_bridge_px, 1), np.uint8)
        self._cos_max_turn = float(np.cos(np.radians(cfg.chain_max_turn_deg)))
        if cfg.track_theme not in THEMES:
            raise ValueError(f"track_theme must be one of {THEMES}, not '{cfg.track_theme}'")
        self._theme_votes = [0, 0]  # auto: frames that looked (dark, light)
        self._theme_abstained = 0   # auto: frames that showed no mat (did not vote)
        self._frame_theme = cfg.track_theme if cfg.track_theme != "auto" else "dark"
        k = max(3, int(cfg.corridor_line_kernel))
        self._line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        self._sheet_h_kernel = np.ones((1, cfg.dash_vertical_bridge_px), np.uint8)
        self._reset_corridor()

    def reset(self) -> None:
        self._width_slope = self.config.width_slope
        self._last_bottom_x = None
        self._draw_state = None
        self._drawn = ()
        self._lost_frames = 0
        self._jump_frames = 0
        self._reset_corridor()

    def _reset_corridor(self) -> None:
        """State of the light-track corridor tracker (geometry, last line, filters)."""
        cfg = self.config
        self._corridor: Optional[CorridorTracker] = None  # built on the first light frame (needs h)
        self._corridor_line: Optional[np.ndarray] = None  # last trace (row, center x), bottom -> top
        self._corridor_age = 10 ** 6       # frames since the corridor was last found
        self._corridor_coasted = 0
        self._corridor_last: Optional[DetectionResult] = None
        self._filters = (SignalFilter(cfg.corridor_offset_alpha, cfg.corridor_gate),
                         SignalFilter(cfg.corridor_lookahead_alpha, cfg.corridor_gate),
                         SignalFilter(cfg.corridor_turn_attack, 0.3, release=cfg.corridor_turn_release))
        self._uturn_dir = 0       # hairpin hold: direction (+1 right), frames left, held signal
        self._uturn_left = 0
        self._uturn_level = 0.0
        self._uturn_lead = 0.0
        self.corridor_debug: dict = {}  # last frame's trace / sweeps (tests, diagnostics)

    # ------------------------------------------------------------------ public
    @property
    def theme(self) -> str:
        """The theme in use: ``dark``, ``light`` or ``pink`` (in auto mode: the current majority)."""
        return self._frame_theme

    @property
    def theme_locked(self) -> bool:
        return self.config.track_theme != "auto" or sum(self._theme_votes) >= self.config.auto_theme_frames

    def theme_summary(self) -> str:
        """E.g. ``light (auto: 25/25 frames looked light)`` - for the console."""
        if self.config.track_theme != "auto":
            return f"{self._frame_theme} (set manually)"
        n = sum(self._theme_votes)
        skipped = f", {self._theme_abstained} off-mat frames ignored" if self._theme_abstained else ""
        return (f"{self._frame_theme} (auto: {self._theme_votes[self._frame_theme == 'light']}/{n} "
                f"frames looked {self._frame_theme}{skipped}{', locked' if self.theme_locked else ''})")

    def road_mask(self, frame: np.ndarray) -> Tuple[np.ndarray, int]:
        """Binary road mask of the ROI (at process resolution) and its top row."""
        masks = self._masks(frame)
        return masks.road, masks.roi_top

    def dash_mask(self, frame: np.ndarray) -> Tuple[np.ndarray, int]:
        """Binary mask of the accepted center-line dashes in the ROI, and its top row."""
        masks = self._masks(frame)
        return masks.dash.astype(np.uint8) * 255, masks.roi_top

    def detect(self, frame: np.ndarray) -> DetectionResult:
        cfg = self.config
        h0, w0 = frame.shape[:2]
        hsv, y0, h, w = self._prepare(frame)
        if cfg.track_theme == "auto" and cfg.auto_lane_vote and not any(self._theme_votes):
            # No lane of either theme seen yet: nothing to follow. The dark detector ran here by
            # default and took blue jeans and laptops for a road (live_start_offmat.jpg).
            return self._lost(int(round(y0 * w0 / float(w))))
        if self._frame_theme == "pink" or (self._frame_theme == "light" and cfg.light_corridor):
            return self._detect_corridor(hsv, y0, h, w, frame.shape)
        masks = self._masks_from(hsv, y0, h, w)
        mask, y0 = masks.road, masks.roi_top
        rh, w = mask.shape
        scale = w0 / float(w)
        roi_top_px = int(round(y0 * scale))
        if rh < 2:
            return self._lost(roi_top_px)
        horizon_y = cfg.horizon * (h0 / scale)
        if self._frame_theme == "light" and cv2.countNonZero(mask) < cfg.light_min_road_fraction * mask.size:
            self._last_bottom_x = None  # not standing on a white mat (walls, hands, floor)
            return self._lost(roi_top_px)

        centers, road_rows, used_labels = self._scan(masks, horizon_y)
        if sum(c.is_dash for c in centers) < 2:
            # The trace missed the dashes (e.g. it started on a dark border pattern, or
            # followed last frame's wrong line): retry from the longest dash chain.
            seed = self._dash_seed(masks, horizon_y)
            if seed is not None:
                retry = self._scan(masks, horizon_y, seed_x=seed)
                if sum(c.is_dash for c in retry[0]) > sum(c.is_dash for c in centers):
                    centers, road_rows, used_labels = retry
        if self._frame_theme == "light":
            # On a white mat the "road" run also spans the mat beyond the edge lines, so its
            # middle (or a one-edge perspective guess) is no guide: the line is built from
            # the dashes the scanlines locked onto, and without enough of them the frame is
            # lost (a dash chain must not hang off a guessed start point either).
            centers = [c for c in centers if c.is_dash]
            if len(centers) < cfg.light_min_dashes:
                self._last_bottom_x = None
                return self._lost(roi_top_px)
        if len(centers) < cfg.min_valid_rows:
            self._last_bottom_x = None
            return self._lost(roi_top_px)

        xs = np.array([c.x for c in centers])
        ys = np.array([c.row for c in centers])
        weights = np.array([c.weight for c in centers])
        # A weighted straight line is plenty for steering and never produces wild
        # curves at the far end. Dash rows and rows that saw both road edges count most;
        # rows that saw one edge only count less.
        coeffs = np.polyfit(ys, xs, 1, w=weights)
        # Only interpolate inside the rows we actually measured: extrapolating a
        # far-away curve down to the car's nose would exaggerate the error.
        y_lo, y_hi = float(ys.min()), float(ys.max())
        y_near = float(np.clip(cfg.near_row * (rh - 1), y_lo, y_hi))
        y_far = float(np.clip(cfg.far_row * (rh - 1), y_lo, y_hi))
        half = w / 2.0
        near_x = float(np.clip(np.polyval(coeffs, y_near), 0, w - 1))
        far_x = float(np.clip(np.polyval(coeffs, y_far), 0, w - 1))
        self._last_bottom_x = float(np.clip(xs[0], 0, w - 1)) / w

        # The drawn yellow line: scanline centers, then the dash chain beyond them,
        # joined by a smooth curve along the arc length (so it may bend sideways).
        # The chain starts at the last dash the scanlines found; where it finds more
        # dashes, they replace the asphalt-only rows above that dash (when the road
        # turns sideways those rows just run straight on).
        start = max((i for i, c in enumerate(centers) if c.is_dash), default=len(centers) - 1)
        chain = self._follow_dashes(masks, centers[:start + 1], used_labels, horizon_y)
        base = centers[:start + 1] if chain else centers
        path = np.array([(c.x, c.row) for c in base] + [(p[0], p[1]) for p in chain], float)
        path_w = np.concatenate([[c.weight for c in base], np.full(len(chain), cfg.dash_weight)])
        curve = self._extend_to_bottom(self._fit_path(path, path_w, bendy=len(chain) >= 2), rh)
        smoothed = self._smooth_drawn_line(curve, w)
        smoothed = np.clip(smoothed, [0, 0], [w - 1, rh - 1])
        # Original-frame pixels, far end first so the last point is the one nearest the car.
        points = tuple(
            (int(round(x * scale)), int(round((y + y0) * scale))) for x, y in smoothed[::-1]
        )
        self._drawn = points
        return DetectionResult(
            found=True,
            offset=(near_x - half) / half,
            lookahead_offset=(far_x - half) / half,
            confidence=min(1.0, road_rows / float(cfg.n_scanlines)),
            center_points=points,
            roi_top=roi_top_px,
        )

    # ----------------------------------------------------- light: corridor tracker
    def _detect_corridor(self, hsv: np.ndarray, y0: int, h: int, w: int, shape) -> DetectionResult:
        """Sheet track (light / pink): left border + dashed center + right border (see
        corridor_tracker.py). Only ``_sheet_and_lines`` knows the sheet's colours."""
        cfg = self.config
        h0, w0 = shape[:2]
        scale = w0 / float(w)
        roi_top_px = int(round(y0 * scale))
        rh = hsv.shape[0]
        if rh < 4:
            return self._corridor_lost(roi_top_px, hard=True)
        if self._corridor is None:
            self._corridor = CorridorTracker(CorridorGeometry.prior(
                cfg.width_slope, cfg.horizon * h - y0, rate=cfg.corridor_geometry_rate))
        tracker = self._corridor
        geo = tracker.geometry

        # Not standing on the sheet (walls, hands, the floor): lost at once.
        light, val = self._sheet_and_lines(hsv)
        pink = self._frame_theme == "pink"
        sheet_share = cv2.countNonZero(light) / float(max(light.size, 1))
        gate = (cfg.color_min_sheet_fraction if pink
                else (cfg.light_min_sheet_fraction or cfg.light_min_road_fraction))
        if sheet_share < gate:
            return self._corridor_lost(roi_top_px, hard=True)
        if pink and cfg.color_max_hue_spread > 0.0 and self._hue_spread(hsv, light) > cfg.color_max_hue_spread:
            return self._corridor_lost(roi_top_px, hard=True)  # skin, not the sheet: a hand at the lens
        line, depth = extract_thin_lines(val, self._line_kernel, cfg.corridor_min_contrast,
                                         cfg.corridor_rel_contrast, cfg.corridor_sheet_fraction)
        line_u8 = line.astype(np.uint8)
        if cv2.countNonZero(line_u8) > cfg.corridor_max_line_density * line.size:
            return self._corridor_lost(roi_top_px, hard=True)  # carpet / textured floor
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(line_u8, connectivity=8)
        horizon_y = y0 + geo.horizon_row  # absolute process rows
        kinds = classify_blobs(stats, centroids, y0, horizon_y, cfg.corridor_dash_len,
                               cfg.corridor_dash_len_per_d2, cfg.dash_min_area + 2)
        if pink and cfg.color_cut_blobs_not_dashes:
            # A blob cut by the image's left / right edge has an unknown length: not trusted as a dash
            # (as in the dash-only light detector). Pink run 1, hairpin 2: the island's curved tip,
            # cut by the edge, measured dash-sized, so the true lane counted 18 "dash on the border"
            # rows and lost to a trace shifted one line over (the left border taken as the center).
            demote_cut_dashes(kinds, stats, w)
        if n > 1:
            # A center dash lies inside the lane: white sheet on both sides of it (left/right, or
            # above/below for a sideways lane). Texture specks on the floor beside the sheet are
            # dash-sized too, but the floor is not "white" (the gate above), so they are demoted.
            vp = cfg.dash_vertical_bridge_px
            on_right = cv2.dilate(light, self._sheet_h_kernel, anchor=(0, 0)) > 0
            on_left = cv2.dilate(light, self._sheet_h_kernel, anchor=(vp - 1, 0)) > 0
            below = cv2.dilate(light, self._vbridge_kernel, anchor=(0, 0)) > 0
            above = cv2.dilate(light, self._vbridge_kernel, anchor=(0, vp - 1)) > 0
            area = np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
            if cfg.light_perpendicular_dash_test:
                # Sheet ACROSS the dash (live preset): beside a dash running up the image, above and
                # below one running sideways. Any two opposite sides let dark blobs against a white
                # wall or ceiling (people, window frames) pass as dashes.
                lr = np.bincount(labels[line], weights=(on_left & on_right)[line], minlength=n) / area
                ab = np.bincount(labels[line], weights=(above & below)[line], minlength=n) / area
                upright = stats[:, cv2.CC_STAT_HEIGHT] >= stats[:, cv2.CC_STAT_WIDTH]
                share = np.where(upright, lr, ab)
            else:
                inside = ((on_left & on_right) | (above & below))[line]
                share = np.bincount(labels[line], weights=inside, minlength=n) / area
            kinds[(kinds == DASH) & (share < cfg.dash_min_on_road_fraction)] = AMBIGUOUS

        # Scanline crossings: short runs only (a line crossing the row); a line running sideways
        # makes a long run and is left to the sweep / dash-chain steps.
        rows = np.arange(rh - 1, -1, -max(1, cfg.corridor_row_step))
        crossings = []
        for r, runs in zip(rows.tolist(), self._runs_per_row(line_u8[rows])):
            max_run = max(6.0, 0.6 * min(geo.hl(r), geo.hr(r)))
            xs, ks, ls = [], [], []
            for a, b in runs:
                if b - a > max_run:
                    continue
                lab = int(labels[r, (a + b - 1) // 2])
                if kinds[lab] == NONE:
                    continue
                xs.append((a + b - 1) / 2.0)
                ks.append(int(kinds[lab]))
                ls.append(lab)
            crossings.append((xs, ks, ls))

        fresh = self._corridor_age > cfg.corridor_memory_frames or self._corridor_line is None
        trace = self._corridor_trace(rows, crossings, w, fresh)
        if trace is None:
            return self._corridor_lost(roi_top_px, hard=False)
        if pink and cfg.color_lane_on_sheet:
            trace = self._onto_sheet(trace, light)
        if sheet_share >= cfg.light_min_road_fraction:
            # The lane's widths are learned only with the sheet filling the view (always so on the
            # light track, whose gate is this share): a pink view past the sheet's edge, or of a
            # sheet being carried, still steers but would teach a wrong width - and a side learned
            # too narrow never sees its border again (pink run 1: the right side stuck at 59 px of
            # 148). The straightness test uses the dashes on pink: see CorridorTracker.learn.
            tracker.learn(trace, straight_from_dashes=pink)

        # Path: the traced center rows, then the dash chain beyond them (sideways dashes in a turn).
        extent = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        accepted = ((kinds == DASH) | (kinds == AMBIGUOUS)) & (extent <= cfg.dash_max_length_fraction * w)
        axes, elongation = self._blob_axes(labels, centroids)
        masks = _Masks(light, accepted[labels], labels, centroids, accepted, y0, axes, elongation)
        centers = [_Point(t.center, t.row, 1.0, t.dash is not None, None) for t in trace.rows]
        start = max((i for i, c in enumerate(centers) if c.is_dash), default=len(centers) - 1)
        used = {t.dash_label for t in trace.rows if t.dash_label}
        chain = self._follow_dashes(masks, centers[:start + 1], used, horizon_y) if trace.n_dash_rows else []
        noise = float(np.median(depth[::2, ::2]))  # the sheet's own texture in the black-hat
        sweeps = tracker.sweeps(trace, labels, kinds, depth=depth,
                                faint_level=max(cfg.corridor_faint_contrast, 3.0 * noise),
                                sheet=val >= cfg.corridor_sweep_sheet * np.percentile(val, 90))
        base = centers[:start + 1] if chain else centers
        path = [(c.x, c.row) for c in base] + [(float(p[0]), float(p[1])) for p in chain]
        if not chain and sweeps:
            # No dashes visible past the bend: run on parallel to the border that turns, from
            # the top of the trace (display, and the lookahead point for the controller).
            sw = max(sweeps, key=lambda s: s.extent)
            if len(sw.points):
                top = np.array(path[-1])
                shifted = sw.points - sw.points[0] + top + np.array([sw.direction * 3.0, 0.0])
                path += [tuple(p) for p in shifted.tolist()]
        path_arr = self._forward_only(np.array(path, float))

        # ---- control values: TRUE lateral offset at the near row, and a lookahead taken ALONG the
        # path (so a corner that turns sideways moves the lookahead point sideways too).
        y_near = cfg.near_row * (rh - 1)
        y_far = cfg.far_row * (rh - 1)
        near_x = self._near_x(trace, y_near)
        far_x = self._along_path(path_arr, near_x, y_near, y_far, geo.horizon_row, cfg.corridor_focal_px, w / 2.0)
        half = w / 2.0
        offset = float(np.clip((near_x - half) / half, -1.0, 1.0))
        lookahead = float(np.clip((far_x - half) / half, -1.0, 1.0))
        offset = self._filters[0].update(offset)
        lookahead = self._filters[1].update(lookahead)
        turn, hairpin = self._turn_signal(sweeps, rh, trace, lookahead)
        turn_raw = turn
        turn = float(np.clip(self._filters[2].update(turn), -1.0, 1.0))
        turn = self._hairpin_hold(turn, hairpin, offset, lookahead)

        # ---- drawing: smooth yellow centerline from the bottom edge, and the two borders
        curve = self._extend_to_bottom(self._arc_smooth(path_arr, cfg.draw_n_points), rh)
        # The EMA blends last frame's line with this one; smoothing the blend again along its
        # length removes the kinks it can leave when the corner's shape changes (display only).
        smoothed = self._arc_smooth(self._smooth_drawn_line(curve, w), cfg.draw_n_points, sigma=3.0)
        smoothed = np.clip(smoothed, [0, 0], [w - 1, rh - 1])
        to_px = lambda pts: tuple((int(round(x * scale)), int(round((y + y0) * scale))) for x, y in pts)  # noqa: E731
        points = to_px(smoothed[::-1])
        self._drawn = points
        left, right, left_seen, right_seen = self._rail_points(trace, sweeps)

        n_rows = max(len(rows), 1)
        support = sum((1.0 if t.dash is not None else 0.6) for t in trace.rows)
        confidence = float(min(1.0, support / (0.4 * n_rows)))
        self._corridor_line = np.array([(t.row, t.center) for t in trace.rows], float)
        self._corridor_age = 0
        self._corridor_coasted = 0
        self.corridor_debug = {"trace": trace, "sweeps": sweeps, "chain": chain, "path": path_arr,
                               "turn_raw": turn_raw, "geometry": geo, "hairpin": hairpin,
                               "hairpin_hold": self._uturn_dir if self._uturn_left > 0 else 0}
        result = DetectionResult(found=True, offset=offset, lookahead_offset=lookahead, confidence=confidence,
                                 center_points=points, roi_top=roi_top_px, curvature=turn,
                                 left_points=to_px(left.tolist()), right_points=to_px(right.tolist()),
                                 borders=BorderView(left, right, left_seen, right_seen, line_u8, light, scale, y0))
        self._corridor_last = result
        return result

    def _corridor_trace(self, rows: np.ndarray, crossings, w: int, fresh: bool) -> Optional[Trace]:
        """Trace from last frame's line if there is one, else from the lowest dashes; None = lost."""
        cfg = self.config
        tracker = self._corridor
        tried: List[Trace] = []
        if not fresh:
            prev = self._corridor_line
            start = np.interp(rows, prev[::-1, 0], prev[::-1, 1])  # rows grow downward: sort ascending
            trace = tracker.trace(rows.tolist(), crossings, start.tolist())
            if self._corridor_ok(trace, fresh=False) and trace.consistent():
                return trace  # the usual case: last frame's line continues, roles look right
            tried.append(trace)
        # Seeds: dash crossings on the lower rows, nearest the last line / image center first.
        ref = float(self._corridor_line[0, 1]) if (not fresh and len(self._corridor_line)) else w / 2.0
        seeds: List[float] = []
        for xs, ks, _ in crossings[: max(1, int(0.7 * len(crossings)))]:
            for x, k in zip(xs, ks):
                if k == DASH and all(abs(x - s) > 10.0 for s in seeds):
                    seeds.append(x)
        seeds.sort(key=lambda x: abs(x - ref))
        for x in seeds[:4]:
            tried.append(tracker.trace(rows.tolist(), crossings, [x] * len(rows)))
        good = [t for t in tried if self._corridor_ok(t, fresh=fresh)]
        if not good:
            return None
        best = max(good, key=Trace.score)
        if (not fresh and cfg.color_keep_lane and self._frame_theme == "pink"
                and tried[0] in good and best is not tried[0] and self._keeps_lane(tried[0], best)):
            return tried[0]
        return best

    def _keeps_lane(self, stay: Trace, hop: Trace) -> bool:
        """Keep last frame's line (``stay``) although ``hop`` scored better: hop's center sits on or past
        a border that stay still traces (>= 3/4 of its rows), stay sees the center dashes (>= 1/3 of
        its rows) and hop does not (< 3 rows). A stay that is itself on the wrong line (its lines in
        the wrong roles near the car, or no dashes) does not hold the lane back from recovering."""
        rows = stay.rows
        horizon = self._corridor.geometry.horizon_row
        if (stay.n_dash_rows < len(rows) / 3.0 or hop.n_true_dash_rows >= 3
                or stay.near_mismatches(horizon + 0.35 * (rows[0].row - horizon)) > 5):
            return False
        centers = {t.row: t.center for t in hop.rows}
        for side, sign in (("left", -1), ("right", 1)):
            border = [(t.row, getattr(t, side)) for t in rows if getattr(t, side) is not None]
            if len(border) < 0.75 * len(rows):
                continue
            past = [(centers[r] - x) * sign for r, x in border[:8] if r in centers]  # nearest the car
            if len(past) >= 3 and float(np.median(past)) >= -4.0:
                return True
        return False

    def _onto_sheet(self, trace: Trace, sheet: np.ndarray) -> Trace:
        """``trace``, or - if it follows ONE border whose lane would lie on the bare floor while the
        sheet is on the border's other side - the same border in the other role (``color_lane_on_sheet``)."""
        if trace.n_true_dash_rows >= 3 or (trace.n_left >= 3) == (trace.n_right >= 3):
            return trace  # dashes in view, or both borders (or neither): the roles are not in doubt
        side, other, out = ("right", "left", 1) if trace.n_right >= 3 else ("left", "right", -1)
        geo = self._corridor.geometry
        rh, w = sheet.shape
        floor = seen = beyond = beyond_seen = 0
        moved: List[TraceRow] = []
        for t in trace.rows:
            x = getattr(t, side)
            if x is None:
                continue
            r = min(int(t.row), rh - 1)
            c = int(round(t.center))
            if 0 <= c < w:
                seen += 1
                floor += not sheet[r, max(c - 3, 0):c + 4].any()  # (a printed line is not floor)
            b = int(round(x)) + 8 * out
            if 3 <= b < w - 3:
                beyond_seen += 1
                beyond += bool(sheet[r, b - 3:b + 4].any())
            half = geo.hl(t.row) if out > 0 else geo.hr(t.row)
            moved.append(TraceRow(row=t.row, center=float(x + out * half), **{
                other: x, f"{other}_kind": getattr(t, f"{side}_kind"), f"{other}_label": getattr(t, f"{side}_label")}))
        if seen < 4 or floor < 0.6 * seen or beyond_seen < 3 or beyond < 0.6 * beyond_seen:
            return trace
        return Trace(moved)

    def _corridor_ok(self, trace: Trace, fresh: bool) -> bool:
        """Enough of a corridor? A fresh start needs real dashes (a white sheet with two black
        lines and no center line is not trusted) with every line in its role; a lane being tracked may bridge a dash gap
        or a bend on its borders alone."""
        cfg = self.config
        if len(trace.rows) < cfg.corridor_min_rows:
            return False
        dashes = len(trace.dash_labels)
        borders = trace.n_left + trace.n_right
        if fresh:
            horizon = self._corridor.geometry.horizon_row
            near = horizon + 0.35 * (trace.rows[0].row - horizon)
            if trace.near_mismatches(near) > 2:
                return False  # solid lines in the center's place / dashes on the borders: not a lane
            if dashes >= max(2, cfg.light_min_dashes):
                return True
            if cfg.light_fresh_both_borders and self._frame_theme == "light":
                along = max(trace.n_left, trace.n_right) >= 0.75 * len(trace.rows)  # one border, all the way
                return dashes >= 1 and ((trace.n_left >= 3 and trace.n_right >= 3) or along)
            return dashes >= 1 and borders >= 6
        return trace.n_dash_rows >= 1 or trace.n_left >= 3 or trace.n_right >= 3

    @staticmethod
    def _forward_only(path: np.ndarray, slack: float = 4.0) -> np.ndarray:
        """Cut the path where it comes back toward the car (rows grow downward): a dash chain
        that hopped onto another part of the track, or a hairpin's return leg beyond the bend."""
        if len(path) < 2:
            return path
        top = np.minimum.accumulate(path[:, 1])
        back = np.nonzero(path[:, 1] > top + slack)[0]
        return path[: back[0]] if len(back) and back[0] >= 2 else path

    def _arc_smooth(self, path: np.ndarray, n_out: int, step: float = 3.0, sigma: float = 2.5) -> np.ndarray:
        """Gaussian smoothing ALONG the path (near -> far), resampled to ``n_out`` evenly spaced
        points. Unlike a polynomial fit it follows an L-shaped corner (rounded by a few pixels)
        without overshooting or curling at the ends: the ends are padded by straight extension."""
        if len(path) < 2:
            return np.repeat(path[:1], n_out, axis=0)
        cum = self._length(path)
        if cum[-1] < 1e-6:
            return np.repeat(path[:1], n_out, axis=0)
        m = max(int(cum[-1] / step) + 1, 2)
        s = np.linspace(0.0, cum[-1], m)
        pts = np.column_stack([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])])
        k = int(3 * sigma)
        if m >= 3:
            g = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
            g /= g.sum()
            head = pts[0] + np.outer(np.arange(k, 0, -1), pts[0] - pts[1])
            tail = pts[-1] + np.outer(np.arange(1, k + 1), pts[-1] - pts[-2])
            padded = np.vstack([head, pts, tail])
            pts = np.column_stack([np.convolve(padded[:, 0], g, "valid"), np.convolve(padded[:, 1], g, "valid")])
        cum = self._length(pts)
        t = np.linspace(0.0, cum[-1], n_out)
        return np.column_stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])

    @staticmethod
    def _near_x(trace: Trace, y_near: float) -> float:
        """Center x at the near row: a line through the lowest traced rows (no extrapolation
        beyond the rows actually seen)."""
        pts = trace.rows[:8]
        if len(pts) == 1:
            return pts[0].center
        rows = np.array([t.row for t in pts])
        xs = np.array([t.center for t in pts])
        coef = np.polyfit(rows, xs, 1)
        return float(np.polyval(coef, np.clip(y_near, rows.min(), rows.max())))

    @staticmethod
    def _along_path(path: np.ndarray, near_x: float, y_near: float, y_far: float, horizon_row: float,
                    focal: float, cx: float) -> float:
        """x of the path point as far ALONG THE GROUND from the near row as a straight lane's far
        row is (its end if the path is shorter).

        Ground coordinates of an image point: Z = f / d, X = (x - cx) / d (d = rows below the
        horizon; camera height = 1). A lane running sideways in a corner covers little ground per
        row far away but a lot per pixel sideways, so the lookahead point swings out into the turn
        instead of stopping at the corner."""
        ahead = path[path[:, 1] < y_near - 1e-6] if len(path) else path
        pts = np.vstack([[near_x, min(y_near, float(path[0, 1]) if len(path) else y_near)], ahead])
        if len(pts) < 2:
            return float(pts[-1, 0])
        d = np.maximum(pts[:, 1] - horizon_row, 2.0)
        ground = np.column_stack([(pts[:, 0] - cx) / d, focal / d])
        cum = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(ground, axis=0).T))))
        target = focal / max(y_far - horizon_row, 2.0) - focal / max(pts[0, 1] - horizon_row, 2.0)
        return float(np.interp(min(max(target, 0.0), cum[-1]), cum, pts[:, 0]))

    def _turn_signal(self, sweeps, rh: int, trace: Optional[Trace] = None,
                     lookahead: float = 0.0) -> Tuple[float, int]:
        """-1 .. +1: a sharp turn ahead, from lane borders running sideways (``sweeps``), stronger
        the nearer the bend (depth ratio of its row - or of the corner's inner apex, with
        ``corridor_turn_apex`` - vs. the bottom row). The dash chain is NOT used here: it may hop
        onto another part of the track; it shapes the lookahead instead. With ``corridor_wall_q``
        a turn whose inner border still runs on beside the car stays below ``corridor_wall_cap`` -
        unless (``corridor_wall_outer_q``) the outer border places the apex at hand: a hairpin.

        Also returns the direction of a turn recognised as a hairpin this frame (+1 right, -1
        left, 0 none), for ``_hairpin_hold``.

        Hairpin (live run 9, Dec 2026, top-down video_1): the guard held the 180-degree right turn at
        0.35 on every frame it was in view, so it never committed and the wheel fell back to
        straight (48-55 %) halfway round - the car went on straight off the sheet. In a 90-degree
        corner the inner apex walks down into the near zone and the guard lets go (corner 1 of that
        run: apex at depth ratio 0.33 -> 0.66, commit at 0.66). A hairpin's island tip is rounded and
        lies about a lane width past where the U-turn must start: its apex stalled at 0.47-0.58 and
        then left the trace, while the outer border, running across the lane in front, already put
        the apex at 0.78-0.98."""
        cfg = self.config
        tracker = self._corridor

        def apex_q(s) -> float:
            return (tracker.apex_ratio(s, rh, cfg.corridor_focal_px, cfg.width_slope) if cfg.corridor_turn_apex
                    else tracker.depth_ratio(s.row, rh))

        def urgency(s) -> float:
            k = np.clip((apex_q(s) - cfg.corridor_turn_far)
                        / max(cfg.corridor_turn_near - cfg.corridor_turn_far, 1e-6), 0.0, 1.0)
            return cfg.corridor_turn_min + (1.0 - cfg.corridor_turn_min) * float(k)

        # Before the outer sweeps are dropped below: how near each turn's OUTER border puts the apex.
        outer_q = {d: max((tracker.apex_ratio(s, rh, cfg.corridor_focal_px, cfg.width_slope)
                           for s in sweeps if s.direction == d and not tracker.is_inner(s)), default=0.0)
                   for d in (1, -1)}
        if cfg.corridor_turn_apex:
            # Rated by the apex: where the inner border's own turn is seen, the outer border of the
            # same corner says nothing more (and its far row places the apex less exactly).
            inner_dirs = {s.direction for s in sweeps if tracker.is_inner(s)}
            sweeps = [s for s in sweeps if tracker.is_inner(s) or s.direction not in inner_dirs]
        evidence = [(s.direction, (0.85 if s.faint else 1.0) * urgency(s)) for s in sweeps]
        if not evidence:
            return 0.0, 0
        side = {1: 1.0 - float(np.prod([1.0 - u for d, u in evidence if d > 0] or [1.0])),
                -1: 1.0 - float(np.prod([1.0 - u for d, u in evidence if d < 0] or [1.0]))}
        hairpin = 0
        holding = self._uturn_dir if self._uturn_left > 0 else 0
        if cfg.corridor_wall_q > 0.0 and trace is not None:
            for d in (1, -1):
                if side[d] > cfg.corridor_wall_cap and tracker.inner_wall(trace, d, rh, cfg.corridor_wall_q):
                    # Never the other way while a hairpin is being held: seen sideways from inside the
                    # U, the lane coming back looks like a turn the other way (closed-loop model).
                    if (0.0 < cfg.corridor_wall_outer_q <= outer_q[d] and holding != -d
                            and lookahead * d >= cfg.corridor_wall_lead
                            and self._inner_end_q(trace, d, rh) >= cfg.corridor_wall_tip_q):
                        hairpin = d  # the inner border is a hairpin's island: no wall to wait for
                    else:
                        side[d] = cfg.corridor_wall_cap
        return side[1] - side[-1], hairpin

    def _inner_end_q(self, trace: Trace, direction: int, rh: int) -> float:
        """Depth ratio of the farthest traced row of the border on the inside of a ``direction`` turn
        (a hairpin's island: where its tip is), 0 if not traced."""
        side = "right" if direction > 0 else "left"
        rows = [t.row for t in trace.rows if getattr(t, side) is not None]
        return self._corridor.depth_ratio(min(rows), rh) if rows else 0.0

    def _hairpin_hold(self, turn: float, hairpin: int, offset: float, lookahead: float) -> float:
        """The filtered turn signal, held at its peak through a committed hairpin (see
        ``corridor_uturn_frames``). Live run 9: the hairpin's borders swept on the first ~10 frames
        only; then the turn signal decayed and the offset / lookahead terms alone (the car on the
        dashes, lookahead +0.35..+0.6) steered at 48-70 % for 0.36 s, half-way round the U."""
        cfg = self.config
        if cfg.corridor_uturn_frames <= 0:
            return turn
        if hairpin and turn * hairpin >= cfg.corridor_uturn_arm:
            if hairpin != self._uturn_dir or self._uturn_left <= 0:
                self._uturn_level = self._uturn_lead = 0.0
            self._uturn_dir, self._uturn_left = hairpin, cfg.corridor_uturn_frames
            self._uturn_level = max(self._uturn_level, abs(turn))
            self._uturn_lead = max(self._uturn_lead, lookahead * hairpin)
            return turn
        if self._uturn_left <= 0:
            return turn
        self._uturn_left -= 1
        d = self._uturn_dir
        # Not "the lane ahead looks straight": at the tip, with the car on the inside, it does so for
        # a frame or two mid-U (closed-loop model) - and letting go there is this run's failure.
        self._uturn_lead = max(self._uturn_lead, lookahead * d)
        settled = 0.0 < cfg.corridor_uturn_settle < self._uturn_lead - lookahead * d
        if (lookahead * d < -cfg.corridor_uturn_exit or offset * d < -cfg.corridor_uturn_inside
                or turn * d <= -cfg.corridor_uturn_arm or settled):
            self._uturn_left = 0  # turned past the lane (it lies the other way) or through, cut inside, or turning back
            return turn
        return d * max(turn * d, self._uturn_level)

    def _rail_points(self, trace: Trace, sweeps) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
        """Left / right border polylines (process px, near the car first) and whether each was seen,
        for drawing only: the seen crossings, interpolated between them, then the border's sideways
        run. Beyond the seen span the lane's center (a smooth curve through the traced rows) offset by
        the learned half-width, shifted to meet the nearest seen point. This is one frame's view; the
        overlay steadies it over time (``src/io/border_stabilizer.py``)."""
        geo = self._corridor.geometry
        rows = np.array([t.row for t in trace.rows], float)
        centers = np.array([t.center for t in trace.rows], float)
        if len(rows) >= 6:  # the traced centers wobble from row to row: no guide for a steady border
            u = (rows - rows.mean()) / max(float(np.ptp(rows)), 1.0)
            basis = np.stack([np.ones_like(u), u, u * u])
            centers = np.linalg.solve(basis @ basis.T, basis @ centers) @ basis  # least-squares parabola

        def rail(side: str, sign: float, half) -> Tuple[np.ndarray, bool]:
            prior = centers + sign * np.array([half(r) for r in rows])
            idx = [i for i, t in enumerate(trace.rows) if getattr(t, side) is not None]
            if len(idx) < 3:
                return np.column_stack([prior, rows]), False
            sx = np.array([getattr(trace.rows[i], side) for i in idx], float)
            xs = np.interp(rows, rows[idx][::-1], sx[::-1])
            lo, hi = idx[0], idx[-1]
            xs[:lo] = prior[:lo] + (sx[0] - prior[lo])
            xs[hi + 1:] = prior[hi + 1:] + (sx[-1] - prior[hi])
            run = [sw.points for sw in sweeps if sw.side == side and len(sw.points)]
            if run:  # it turns off at the last seen row: no guess straight on from there
                xs = xs[:hi + 1]
            return np.vstack([np.column_stack([xs, rows[:len(xs)]])] + run), True

        left, left_seen = rail("left", -1.0, geo.hl)
        right, right_seen = rail("right", 1.0, geo.hr)
        return left, right, left_seen, right_seen

    def _corridor_lost(self, roi_top_px: int, hard: bool) -> DetectionResult:
        """No corridor this frame. Right after a steady lane, a missed frame repeats the last
        result (``corridor_coast_frames``); off the sheet (``hard``) the lane is lost at once."""
        cfg = self.config
        self._corridor_age += 1
        self._uturn_left = max(self._uturn_left - 1, 0)  # a missed frame still counts (no time base here)
        last = self._corridor_last
        if (not hard and last is not None and self._corridor_age <= cfg.corridor_coast_frames
                and self._corridor_coasted < cfg.corridor_coast_frames and last.confidence >= 0.5):
            self._corridor_coasted += 1
            return replace(last, confidence=last.confidence * 0.7)
        if self._corridor_age > cfg.corridor_memory_frames:
            for f in self._filters:
                f.reset()
            self._uturn_left = 0
            # Forget the half-widths learned on the last lane too: a hand-drawn track is wider in
            # some parts than others, and a fresh start traced against another part's widths may
            # never match, so the lane would stay lost for good (nothing is learned while lost).
            self._corridor = None
        self._corridor_last = None
        return self._lost(roi_top_px)

    # ----------------------------------------------------------------- masks
    def _masks(self, frame: np.ndarray) -> _Masks:
        return self._masks_from(*self._prepare(frame))

    def _prepare(self, frame: np.ndarray) -> Tuple[np.ndarray, int, int, int]:
        """ROI at process resolution as HSV, its top row, the process height and width.

        Also decides the frame's theme (auto mode votes here)."""
        cfg = self.config
        h0, w0 = frame.shape[:2]
        w = cfg.process_width
        h = max(1, int(round(h0 * w / w0)))
        # Clamped so the ROI is never empty (roi_top = 1.0 in a hand-edited JSON, a 1-px frame).
        y0 = min(int(cfg.roi_top * h), h - 1)
        y1 = max(int(cfg.roi_bottom * h), y0 + 1)
        # Crop the ROI before shrinking: resizing the whole 1080p frame is the slowest step.
        r0 = min(int(round(y0 * h0 / h)), h0 - 1)
        r1 = max(int(round(y1 * h0 / h)), r0 + 1)
        small = cv2.resize(frame[r0:min(r1, h0)], (w, y1 - y0), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        self._update_theme(hsv, y0, h)
        return hsv, y0, h, w

    def _masks_from(self, hsv: np.ndarray, y0: int, h: int, w: int) -> _Masks:
        if self._frame_theme in SHEET_THEMES:
            return self._light_masks(hsv, y0, h, w)
        return self._dark_masks(hsv, y0, h, w)

    def _dark_masks(self, hsv: np.ndarray, y0: int, h: int, w: int) -> _Masks:
        """Masks for the dark play-mat: navy road, white dashes (see the module docstring)."""
        cfg = self.config
        asphalt = cv2.inRange(hsv, np.array(cfg.asphalt_lower), np.array(cfg.asphalt_upper))
        asphalt = cv2.morphologyEx(asphalt, cv2.MORPH_OPEN, self._open_kernel)
        bp = cfg.white_bridge_px
        on_right = cv2.dilate(asphalt, self._bridge_kernel, anchor=(0, 0)) > 0
        on_left = cv2.dilate(asphalt, self._bridge_kernel, anchor=(bp - 1, 0)) > 0

        road = asphalt.copy()
        sat, val = hsv[..., 1], hsv[..., 2]
        white = (sat <= cfg.white_max_saturation) & (val >= cfg.white_min_value)
        road[white & on_left & on_right] = 255
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, self._kernel)

        # Dashes: unsaturated, much brighter than this frame's asphalt, asphalt on both
        # sides (left/right, or above/below for dashes of a road running sideways).
        vp = cfg.dash_vertical_bridge_px
        below = cv2.dilate(asphalt, self._vbridge_kernel, anchor=(0, 0)) > 0
        above = cv2.dilate(asphalt, self._vbridge_kernel, anchor=(0, vp - 1)) > 0
        road_v = val[asphalt > 0]
        min_v = max(float(cfg.dash_min_value),
                    cfg.dash_value_ratio * float(np.median(road_v)) if road_v.size else 0.0)
        bright = (sat <= cfg.dash_max_saturation) & (val >= min_v)
        # Blobs are measured whole (before the asphalt test), so a glare spot or an edge
        # line is judged by its full size and never splits into dash-sized pieces.
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(bright.astype(np.uint8),
                                                                       connectivity=8)
        bw = stats[:, cv2.CC_STAT_WIDTH].astype(float)
        bh = stats[:, cv2.CC_STAT_HEIGHT].astype(float)
        area = stats[:, cv2.CC_STAT_AREA].astype(float)
        on_road = (on_left & on_right) | (above & below)
        on_road_fraction = np.bincount(labels[bright], weights=on_road[bright], minlength=n) / \
            np.maximum(area, 1.0)
        # Perspective: a dash near the car is big, far away only a few pixels; an edge
        # line or a glare spot is longer than a dash at any depth.
        depth = np.maximum(y0 + centroids[:, 1] - cfg.horizon * h, 1.0)
        min_area = np.maximum(cfg.dash_min_area, cfg.dash_area_per_depth2 * depth ** 2)
        max_length = np.minimum(cfg.dash_max_length_fraction * w, 4.0 + 0.6 * self._width_slope * depth)
        accepted = (area >= min_area) & (np.hypot(bw, bh) <= max_length) & \
                   (on_road_fraction >= cfg.dash_min_on_road_fraction)
        accepted[0] = False  # background
        dash = accepted[labels]
        axes, elongation = self._blob_axes(labels, centroids)
        return _Masks(road, dash, labels, centroids, accepted, y0, axes, elongation)

    def _update_theme(self, hsv: np.ndarray, y0: int = 0, h: int = 0) -> str:
        """The theme for this frame. In auto mode, vote until locked.

        A frame votes only when it clearly shows a mat (see ``auto_min_navy_fraction``) - or, with
        ``auto_lane_vote``, a lane of that theme; until the lock, the current majority is used (a
        tie, e.g. no votes yet, means dark).
        """
        cfg = self.config
        if self.theme_locked:
            return self._frame_theme
        if cfg.auto_lane_vote:
            vote = self._lane_vote(hsv, y0, h or hsv.shape[0])
        else:
            n = max(hsv.shape[0] * hsv.shape[1], 1)
            navy = cv2.countNonZero(cv2.inRange(hsv, np.array(cfg.asphalt_lower), np.array(cfg.asphalt_upper)))
            white = cv2.countNonZero(cv2.inRange(hsv, np.array(cfg.light_lower), np.array(cfg.light_upper)))
            if white > navy and white >= cfg.light_min_road_fraction * n:
                vote = 1
            elif navy >= white and navy >= cfg.auto_min_navy_fraction * n:
                vote = 0
            else:
                vote = None
        if vote is None:
            self._theme_abstained += 1  # no mat in view: no evidence either way
        else:
            self._theme_votes[vote] += 1
        self._frame_theme = "light" if self._theme_votes[1] > self._theme_votes[0] else "dark"
        return self._frame_theme

    def _lane_vote(self, hsv: np.ndarray, y0: int, h: int) -> Optional[int]:
        """``auto_lane_vote``: 1 (light) / 0 (dark) for the one theme whose lane this frame shows,
        None when it shows neither (or, ambiguously, both)."""
        light, dark = self._shows_light_lane(hsv, y0, h), self._shows_dark_lane(hsv, y0, h)
        if light != dark:
            return 1 if light else 0
        return None

    def _shows_light_lane(self, hsv: np.ndarray, y0: int, h: int) -> bool:
        """A white sheet (the light corridor's own gate) carrying at least two dash-sized thin dark
        lines with sheet across them (beside a dash running up the view, above and below one
        running sideways), on a sheet that is not a textured floor (line density)."""
        cfg = self.config
        sheet, val = self._sheet_and_lines(hsv, theme="light")
        size = float(max(sheet.size, 1))
        if cv2.countNonZero(sheet) < (cfg.light_min_sheet_fraction or cfg.light_min_road_fraction) * size:
            return False
        line, _ = extract_thin_lines(val, self._line_kernel, cfg.corridor_min_contrast,
                                     cfg.corridor_rel_contrast, cfg.corridor_sheet_fraction)
        line_u8 = line.astype(np.uint8)
        if cv2.countNonZero(line_u8) > cfg.corridor_max_line_density * size:
            return False
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(line_u8, connectivity=8)
        if n < 3:
            return False
        kinds = classify_blobs(stats, centroids, y0, cfg.horizon * h, cfg.corridor_dash_len,
                               cfg.corridor_dash_len_per_d2, cfg.dash_min_area + 2)
        demote_cut_dashes(kinds, stats, sheet.shape[1])
        vp = cfg.dash_vertical_bridge_px
        on_right = cv2.dilate(sheet, self._sheet_h_kernel, anchor=(0, 0)) > 0
        on_left = cv2.dilate(sheet, self._sheet_h_kernel, anchor=(vp - 1, 0)) > 0
        below = cv2.dilate(sheet, self._vbridge_kernel, anchor=(0, 0)) > 0
        above = cv2.dilate(sheet, self._vbridge_kernel, anchor=(0, vp - 1)) > 0
        area = np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
        lr = np.bincount(labels[line], weights=(on_left & on_right)[line], minlength=n) / area
        ab = np.bincount(labels[line], weights=(above & below)[line], minlength=n) / area
        across = np.where(stats[:, cv2.CC_STAT_HEIGHT] >= stats[:, cv2.CC_STAT_WIDTH], lr, ab)
        darkest = np.full(n, 255, np.uint8)
        np.minimum.at(darkest, labels[line], val[line])
        level = float(np.median(val[sheet > 0])) if cv2.countNonZero(sheet) else 255.0
        ink = darkest <= cfg.auto_light_dash_ratio * level
        return int(np.count_nonzero((kinds == DASH) & (across >= cfg.dash_min_on_road_fraction) & ink)) >= 2

    def _shows_dark_lane(self, hsv: np.ndarray, y0: int, h: int) -> bool:
        """Navy road covering ``auto_min_navy_fraction`` of the ROI and carrying at least two
        accepted white dashes (dash-sized, bright, with road on both sides)."""
        cfg = self.config
        masks = self._dark_masks(hsv, y0, h, hsv.shape[1])
        if cv2.countNonZero(masks.road) < cfg.auto_min_navy_fraction * max(masks.road.size, 1):
            return False
        return int(np.count_nonzero(masks.accepted)) >= 2

    def _sheet_and_lines(self, hsv: np.ndarray, theme: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """The sheet (uint8 mask) and the image its lines are DARK strokes in (uint8), per theme
        (``theme``, default: this frame's).

        light: the white HSV range, and brightness itself (black ink on white) - or, with
        ``light_adaptive_sheet``, the sheet by its own whiteness level (``_adaptive_white_sheet``).
        pink: the sheet's hue range, and min(brightness, chroma) scaled so the sheet's median sits
        at ``color_line_level``: white ink is as bright as the sheet but uncoloured, black ink is
        both dark and (with ``color_chroma_soft``) uncoloured - either is a dark stroke here. The
        floor is uncoloured too, so it reads dark, and the line step ignores it (``on_sheet``), as
        it ignores the dark floor beyond a white sheet."""
        cfg = self.config
        val = hsv[..., 2]
        if (theme or self._frame_theme) != "pink":
            if cfg.light_adaptive_sheet:
                return self._adaptive_white_sheet(hsv)
            lower = np.array(cfg.light_lower)
            if cfg.light_relative_value > 0.0 and hsv.size:
                lower[2] = max(int(lower[2]), int(cfg.light_relative_value * np.percentile(val, 90)))
            light = cv2.inRange(hsv, lower, np.array(cfg.light_upper))
            return cv2.morphologyEx(light, cv2.MORPH_OPEN, self._open_kernel), val
        (h_lo, s_lo, v_lo), (h_hi, s_hi, v_hi) = cfg.color_sheet_lower, cfg.color_sheet_upper
        if h_lo <= h_hi:
            sheet = cv2.inRange(hsv, np.array((h_lo, s_lo, v_lo)), np.array((h_hi, s_hi, v_hi)))
        else:  # the hue range wraps past 179 (pink / red)
            sheet = cv2.bitwise_or(cv2.inRange(hsv, np.array((h_lo, s_lo, v_lo)), np.array((179, s_hi, v_hi))),
                                   cv2.inRange(hsv, np.array((0, s_lo, v_lo)), np.array((h_hi, s_hi, v_hi))))
        sheet = cv2.morphologyEx(sheet, cv2.MORPH_OPEN, self._open_kernel)
        v = val.astype(np.float32)
        chroma = hsv[..., 1].astype(np.float32) * v / (v + cfg.color_chroma_soft)
        on = sheet[::2, ::2] > 0  # the sheet's own level (subsampled: plenty for a median)
        if np.count_nonzero(on) >= 16:
            v_ref, c_ref = float(np.median(v[::2, ::2][on])), float(np.median(chroma[::2, ::2][on]))
        else:  # off the sheet: lost anyway (the caller's sheet gate), any scale will do
            v_ref, c_ref = float(np.percentile(v, 90)), float(np.percentile(chroma, 90))
        lines = np.minimum(v * (cfg.color_line_level / max(v_ref, 1.0)),
                           chroma * (cfg.color_line_level / max(c_ref, 1.0)))
        return sheet, np.clip(lines, 0, 255).astype(np.uint8)

    def _adaptive_white_sheet(self, hsv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """White sheet by its own whiteness in this frame (see ``light_adaptive_sheet``), and the
        brightness scaled so the sheet's median sits at ``light_line_level`` (lines: dark strokes).

        Whiteness ``W = V - k * S``: the sheet bright whatever the exposure, a coloured or grey floor
        well below it (~0.4x for the archived room's floor), and the car's blue LED glow or a warm
        white balance on the sheet (V and S up together) about as white as the rest. ``W_ref``
        ignores blown-out pixels (V >= 250): a glare spot no longer decides what counts as white.
        The line image stays brightness (as without this option: the whiteness would turn the floor's
        colour noise into texture), only its scale follows the sheet."""
        cfg = self.config
        sat, val = hsv[..., 1], hsv[..., 2]
        white = cv2.addWeighted(val, 1.0, sat, -float(cfg.light_sheet_sat_weight), 0.0)  # uint8: >= 0
        w_sub, v_sub = white[::2, ::2], val[::2, ::2]
        unclipped = v_sub < 250
        if np.count_nonzero(unclipped) >= max(16, 0.1 * v_sub.size):
            ref = float(np.percentile(w_sub[unclipped], 90))
        else:  # (nearly) all blown out: whatever is that bright is the sheet
            ref = 250.0
        ref = max(ref, float(cfg.light_sheet_min_value))
        thr = int(np.ceil(cfg.light_sheet_ratio * ref))
        sheet = ((white >= thr) & (val >= cfg.light_sheet_min_value)
                 & (sat <= cfg.light_upper[1])).astype(np.uint8) * 255
        sheet = cv2.morphologyEx(sheet, cv2.MORPH_OPEN, self._open_kernel)
        on = sheet[::2, ::2] > 0
        bright = float(np.percentile(v_sub[unclipped] if unclipped.any() else v_sub, 75))
        if np.count_nonzero(on) >= 16:
            v_ref = float(np.median(v_sub[on]))
            if v_ref < cfg.light_sheet_brightest * bright:
                # The most neutral surface is not the brightest one: a grey floor beside a coloured
                # sheet (the pink track's floor, V ~99 beside the sheet's ~204), not a white sheet.
                sheet[:] = 0
        else:
            v_ref = float(np.percentile(v_sub, 90))
        lines = cv2.convertScaleAbs(val, alpha=cfg.light_line_level / max(v_ref, 1.0))  # saturates at 255
        return sheet, lines

    def _hue_spread(self, hsv: np.ndarray, sheet: np.ndarray) -> float:
        """Inter-quartile range of the hue over the sheet's pixels (subsampled), unwrapped past 179
        when the sheet's hue range wraps (pink: 140..179 + 0..8)."""
        on = sheet[::2, ::2] > 0
        if np.count_nonzero(on) < 16:
            return 0.0
        hue = hsv[::2, ::2, 0][on].astype(np.int16)
        lo, hi = self.config.color_sheet_lower[0], self.config.color_sheet_upper[0]
        if lo > hi:
            hue = np.where(hue < lo, hue + 180, hue)
        q25, q75 = np.percentile(hue, (25, 75))
        return float(q75 - q25)

    def _light_masks(self, hsv: np.ndarray, y0: int, h: int, w: int) -> _Masks:
        """Masks for a sheet track: a white (or pink) road with dark (or, on pink, white) dashes and
        edge lines - dark strokes in the theme's line image (see ``_sheet_and_lines``)."""
        cfg = self.config
        light, val = self._sheet_and_lines(hsv)
        road_v = val[light > 0]
        dark = (val <= cfg.light_dash_value_ratio * float(np.median(road_v)) if road_v.size else
                np.zeros_like(val, bool)) & (light == 0)
        # Same blob tests as the dark theme: dash-sized, with road on both sides. Solid edge
        # lines are longer than a dash at their depth; the floor and shoes are not "on road".
        bp, vp = cfg.white_bridge_px, cfg.dash_vertical_bridge_px
        on_right = cv2.dilate(light, self._bridge_kernel, anchor=(0, 0)) > 0
        on_left = cv2.dilate(light, self._bridge_kernel, anchor=(bp - 1, 0)) > 0
        below = cv2.dilate(light, self._vbridge_kernel, anchor=(0, 0)) > 0
        above = cv2.dilate(light, self._vbridge_kernel, anchor=(0, vp - 1)) > 0
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
        bw = stats[:, cv2.CC_STAT_WIDTH].astype(float)
        bh = stats[:, cv2.CC_STAT_HEIGHT].astype(float)
        area = stats[:, cv2.CC_STAT_AREA].astype(float)
        on_road = (on_left & on_right) | (above & below)
        on_road_fraction = np.bincount(labels[dark], weights=on_road[dark], minlength=n) / np.maximum(area, 1.0)
        if cfg.light_perpendicular_dash_test and n > 1:
            area1 = np.maximum(area, 1.0)
            side = np.bincount(labels[dark], weights=(on_left & on_right)[dark], minlength=n) / area1
            vert = np.bincount(labels[dark], weights=(above & below)[dark], minlength=n) / area1
            blob_axes, blob_elong = self._blob_axes(labels, centroids)
            lying = np.abs(blob_axes[:, 0]) > np.abs(blob_axes[:, 1])  # runs more across than up
            perpendicular = np.where(lying, vert, side)
            on_road_fraction = np.where(blob_elong >= cfg.chain_axis_min_elongation, perpendicular, on_road_fraction)
        depth = np.maximum(y0 + centroids[:, 1] - cfg.horizon * h, 1.0)
        min_area = np.maximum(cfg.dash_min_area, cfg.dash_area_per_depth2 * depth ** 2)
        max_length = np.minimum(cfg.dash_max_length_fraction * w, 4.0 + 0.6 * self._width_slope * depth)
        inside = on_road_fraction >= cfg.dash_min_on_road_fraction
        # A blob cut by the left/right image border may be the end of a thick edge line:
        # its real length is unknown, so it is not trusted as a dash.
        left_x = stats[:, cv2.CC_STAT_LEFT]
        cut = (left_x == 0) | (left_x + stats[:, cv2.CC_STAT_WIDTH] >= w)
        accepted = (area >= min_area) & (np.hypot(bw, bh) <= max_length) & inside & ~cut
        speck = (area < min_area) & inside  # dirt / tape too small to be a line
        accepted[0] = speck[0] = False  # background
        dash = accepted[labels]
        # Fill dashes and specks (plus their grey anti-aliased rim) into the road so they do
        # not split it. No closing: it would also erase the thin edge lines far away.
        fill = cv2.dilate((dash | speck[labels]).astype(np.uint8), self._open_kernel) > 0
        road = light.copy()
        road[fill] = 255
        axes, elongation = self._blob_axes(labels, centroids)
        return _Masks(road, dash, labels, centroids, accepted, y0, axes, elongation)

    @staticmethod
    def _blob_axes(labels: np.ndarray, centroids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Main axis direction and elongation of every blob, from its second moments."""
        n = centroids.shape[0]
        rows, cols = np.nonzero(labels)
        lab = labels[rows, cols]
        count = np.maximum(np.bincount(lab, minlength=n), 1)
        dx = cols - centroids[lab, 0]
        dy = rows - centroids[lab, 1]
        sxx = np.bincount(lab, dx * dx, n) / count
        syy = np.bincount(lab, dy * dy, n) / count
        sxy = np.bincount(lab, dx * dy, n) / count
        angle = 0.5 * np.arctan2(2 * sxy, sxx - syy)
        root = np.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)
        major = (sxx + syy) / 2 + root
        minor = np.maximum((sxx + syy) / 2 - root, 1e-3)
        axes = np.column_stack([np.cos(angle), np.sin(angle)])
        return axes, np.sqrt(np.maximum(major, 0.0) / minor)

    # ----------------------------------------------------------- scanlines
    def _scan(self, masks: _Masks, horizon_y: float,
              seed_x: Optional[float] = None) -> Tuple[List[_Point], int, set]:
        """Bottom-up scanline trace. Returns the centers, road rows seen, dash labels used.

        With ``seed_x`` (a dash chain's lowest dash) the trace starts there and ignores
        asphalt-only rows until it has reached the first dash.
        """
        cfg = self.config
        mask, y0 = masks.road, masks.roi_top
        rh, w = mask.shape
        rows = np.unique(np.linspace(rh - 1, 0, cfg.n_scanlines).astype(int))[::-1]  # bottom -> top
        if seed_x is not None:
            ref_x = seed_x
        else:
            ref_x = (self._last_bottom_x if self._last_bottom_x is not None else 0.5) * w
        centers: List[_Point] = []
        used_labels: set = set()
        road_rows = 0
        road_runs = self._runs_per_row(mask[rows])
        dash_runs = self._runs_per_row(masks.dash[rows])
        for r, runs, dashes in zip(rows, road_runs, dash_runs):
            depth = (y0 + r) - horizon_y
            found = self._center_on_row(mask[r], ref_x, depth, runs)
            if found is None:
                if road_rows:  # road ended (e.g. the mat border) -> stop climbing
                    break
                continue
            road_rows += 1
            ax, aweight = found
            margin = max(cfg.dash_min_margin_px,
                         cfg.dash_margin_fraction * self._width_slope * max(depth, 1.0))
            dash_x = None
            for pred in self._predict(centers, r, ref_x, ax if aweight == 1.0 else None,
                                      seeded=seed_x is not None):
                dash_x = self._dash_on_row(dashes, pred, margin)
                if dash_x is not None:
                    break
            if dash_x is not None:
                point = _Point(dash_x, float(r), cfg.dash_weight, True, ax if aweight > 0 else None)
            elif aweight > 0:
                point = _Point(ax, float(r), aweight, False, ax)
            else:  # road fills the whole row and no dash here: no lateral information
                continue
            if seed_x is not None and not point.is_dash and not any(c.is_dash for c in centers):
                continue  # seeded: wait for the seed dash before trusting asphalt rows
            if centers and abs(point.x - ref_x) > cfg.max_jump_fraction * w:
                if not point.is_dash and any(c.is_dash for c in centers):
                    continue  # the dashes lead the trace: ignore a stray asphalt estimate
                if len(centers) > 1:
                    break  # an established trace jumped: keep what we have
                centers = []  # a single near row disagreed: it was the wrong run, start over
                used_labels = set()
            if point.is_dash:
                label = int(masks.labels[r, min(max(int(round(point.x)), 0), w - 1)])
                if label:
                    used_labels.add(label)
            centers.append(point)
            ref_x = point.x
        centers = self._consistent_with_dashes(self._align_gaps(centers), y0, horizon_y)
        return centers, road_rows, used_labels

    def _predict(self, centers: List[_Point], row: float, ref_x: float,
                 asphalt_x: Optional[float], seeded: bool = False) -> List[float]:
        """Where the center should be on ``row``, best guess first.

        Once dashes lead the trace: extrapolate the last few points. Before that: where
        last frame's line crossed this row (tracking), then the asphalt middle / trace.
        """
        if any(c.is_dash for c in centers):
            tail = centers[-6:]
            line = _fit_line([c.row for c in tail], [c.x for c in tail], [c.weight for c in tail])
            return [line[0] * row + line[1]] if line is not None else [ref_x]
        if seeded:
            return [ref_x]
        guesses = []
        if self._draw_state is not None:
            rows = self._draw_state[:, 1]
            k = int(np.argmin(np.abs(rows - row)))
            if abs(rows[k] - row) <= 3.0:
                guesses.append(float(self._draw_state[k, 0]))
        guesses.append(asphalt_x if asphalt_x is not None else ref_x)
        return guesses

    @staticmethod
    def _dash_on_row(dash_runs: List[Tuple[int, int]], pred: float, margin: float) -> Optional[float]:
        """Centroid of the dash pixels on a scanline nearest to ``pred`` (within ``margin``)."""
        lo, hi = pred - margin, pred + margin
        best = None
        for start, end in dash_runs:
            a, b = max(start, lo), min(end - 1, hi)  # the part of the dash inside the window
            if a > b:
                continue
            cx = (start + end - 1) / 2.0
            if best is None or abs(cx - pred) < abs(best - pred):
                best = cx
        return best

    @staticmethod
    def _align_gaps(centers: List[_Point]) -> List[_Point]:
        """Shift gap rows (asphalt middles) by the dash-vs-asphalt offset of nearby dash rows."""
        pairs = [(c.row, c.x - c.asphalt_x) for c in centers if c.is_dash and c.asphalt_x is not None]
        if not pairs:
            return centers
        pairs.sort()
        rows, bias = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        return [c if c.is_dash else c._replace(x=c.x + float(np.interp(c.row, rows, bias)))
                for c in centers]

    def _consistent_with_dashes(self, centers: List[_Point], y0: int,
                                horizon_y: float) -> List[_Point]:
        """Drop asphalt-middle points that disagree with the line through the dash points.

        Where no row saw both a dash and a clean asphalt middle, the gap rows cannot be
        aligned, and a one-edge asphalt estimate can sit well off the center line.
        """
        cfg = self.config
        dashes = [c for c in centers if c.is_dash]
        if len(dashes) < 2 or max(c.row for c in dashes) - min(c.row for c in dashes) < 3:
            return centers
        slope, intercept = _fit_line([c.row for c in dashes], [c.x for c in dashes],
                                     [1.0] * len(dashes))
        kept = []
        for c in centers:
            depth = max((y0 + c.row) - horizon_y, 1.0)
            margin = max(cfg.dash_min_margin_px, cfg.gap_tolerance_fraction * self._width_slope * depth)
            if c.is_dash or abs(c.x - (slope * c.row + intercept)) <= margin:
                kept.append(c)
        return kept

    # ----------------------------------------------------------- dash chain
    def _dash_seed(self, masks: _Masks, horizon_y: float, max_seeds: int = 8) -> Optional[float]:
        """x of the lowest dash of the longest dash chain starting in the lower ROI, if any.

        Chains of at least 3 dashes count; on a tie the one nearest the image center wins.
        """
        cfg = self.config
        rh, w = masks.road.shape
        ids = np.flatnonzero(masks.accepted)
        if len(ids) < 3:
            return None
        cands = masks.centroids[ids].astype(float)
        axes, elongated = masks.axes[ids], masks.elongation[ids] >= cfg.chain_axis_min_elongation
        order = [k for k in np.argsort(-cands[:, 1]) if cands[k, 1] >= 0.4 * rh][:max_seeds]
        best, best_key = None, None
        for k in order:
            direction = np.array([0.0, -1.0])
            if elongated[k]:  # along the dash, pointing away from the car
                direction = axes[k] if axes[k][1] <= 0 else -axes[k]
            free = cands[:, 1] < cands[k, 1] + 4.0
            free[k] = False
            chain = self._hop(cands, axes, elongated, free, cands[k], direction, masks.roi_top, horizon_y)
            key = (len(chain), -abs(cands[k, 0] - w / 2.0))
            if len(chain) >= 2 and (best_key is None or key > best_key):
                best, best_key = float(cands[k, 0]), key
        return best

    def _follow_dashes(self, masks: _Masks, centers: List[_Point], used: set,
                       horizon_y: float) -> List[Tuple[float, float]]:
        """Continue the trace past the last scanline point by hopping from dash to dash.

        The first hop may go along the trace, or along the last dash's own axis (both
        ways): where the road turns to run sideways, the last dash already lies sideways
        while the trace below it still points up. The longest chain wins.
        """
        cfg = self.config
        ids = [i for i in np.flatnonzero(masks.accepted) if int(i) not in used]
        if not ids or not centers:
            return []
        cands = masks.centroids[ids].astype(float)
        axes, elongated = masks.axes[ids], masks.elongation[ids] >= cfg.chain_axis_min_elongation
        tail = centers[-min(len(centers), 5):]
        pos = np.array([tail[-1].x, tail[-1].row])
        trace = pos - np.array([tail[0].x, tail[0].row])
        norm = np.linalg.norm(trace)
        starts = [trace / norm if norm > 1e-6 else np.array([0.0, -1.0])]
        rh, w = masks.labels.shape
        last = int(masks.labels[min(max(int(round(pos[1])), 0), rh - 1),
                                min(max(int(round(pos[0])), 0), w - 1)])
        if last and masks.elongation[last] >= cfg.chain_axis_min_elongation:
            axis = masks.axes[last] if masks.axes[last] @ starts[0] >= 0 else -masks.axes[last]
            starts.append(axis)
            if axis @ starts[0] < 0.25:  # dash across the trace: the road may turn either way
                starts.append(-axis)
        # Skip dashes the scanlines already passed (below the start point). Dashes on about
        # the same row stay: those are the next dashes of a road running sideways.
        free = cands[:, 1] < pos[1] + 4.0
        chains = [[] if d[1] > 0.5 else  # pointing back toward the car
                  self._hop(cands, axes, elongated, free.copy(), pos, d, masks.roi_top, horizon_y)
                  for d in starts]
        if len(chains) == 3 and len(chains[1]) >= 2 and len(chains[2]) >= 2:
            chains = chains[:1]  # dashes both ways across the trace: a junction, don't turn
        return max(chains, key=self._chain_score)

    def _chain_score(self, chain: List[Tuple[float, float]]) -> float:
        """Longer chains win; with a line from last frame, one that stays near it wins.

        Keeps the far end from flipping between two equally plausible continuations.
        """
        if not chain:
            return 0.0
        score = float(len(chain))
        if self._draw_state is not None:
            pts = np.asarray(chain)
            d = np.hypot(pts[:, None, 0] - self._draw_state[None, :, 0],
                         pts[:, None, 1] - self._draw_state[None, :, 1]).min(axis=1)
            score -= float(np.mean(d)) / (0.05 * self.config.process_width)  # 1 dash per 5 % width
        return score

    def _hop(self, cands: np.ndarray, axes: np.ndarray, elongated: np.ndarray, free: np.ndarray,
             pos: np.ndarray, direction: np.ndarray, roi_top: int,
             horizon_y: float) -> List[Tuple[float, float]]:
        """Greedy dash-to-dash walk from ``pos`` heading roughly along ``direction``."""
        cfg = self.config
        cos_axis = np.cos(np.radians(cfg.chain_axis_tolerance_deg))
        cos_total = np.cos(np.radians(cfg.chain_max_total_turn_deg))
        initial = direction
        chain: List[Tuple[float, float]] = []
        while len(chain) < cfg.chain_max_dashes and free.any():
            depth = max((roi_top + pos[1]) - horizon_y, 1.0)
            max_gap = max(cfg.chain_min_gap_px, cfg.chain_gap_factor * self._width_slope * depth)
            vec = cands - pos
            dist = np.hypot(vec[:, 0], vec[:, 1])
            with np.errstate(invalid="ignore", divide="ignore"):
                cos = (vec @ direction) / dist
                along = np.abs(np.einsum("ij,ij->i", vec, axes)) / dist  # step vs. dash axis
                total = (vec @ initial) / dist
            ok = (free & (dist >= 1.0) & (dist <= max_gap) & (cos >= self._cos_max_turn)
                  & (total >= cos_total)
                  & (vec[:, 1] <= 0.25 * dist)  # never head back toward the car
                  & (~elongated | (along >= cos_axis)))
            if not ok.any():
                break
            score = np.where(ok, dist / max_gap + 2.0 * (1.0 - cos), np.inf)
            k = int(np.argmin(score))
            step = vec[k] / dist[k]
            if elongated[k]:  # the dash itself shows the road direction: lean on it
                axis = axes[k] if axes[k] @ step >= 0 else -axes[k]
                step = 0.5 * step + 0.5 * axis
            direction = 0.4 * direction + 0.6 * step
            direction /= np.linalg.norm(direction)
            pos = cands[k]
            free[k] = False
            chain.append((float(pos[0]), float(pos[1])))
        return chain

    # ----------------------------------------------------------- drawing
    def _fit_path(self, path: np.ndarray, weights: np.ndarray, bendy: bool) -> np.ndarray:
        """Smooth curve through ordered points (near -> far), resampled evenly along its length."""
        n_out = self.config.draw_n_points
        seg = np.hypot(*np.diff(path, axis=0).T)
        s = np.concatenate(([0.0], np.cumsum(seg)))
        if s[-1] < 1e-6:
            return np.repeat(path[:1], n_out, axis=0)
        deg = 3 if bendy and len(path) >= 6 else (2 if len(path) >= 4 else 1)
        px = np.polyfit(s, path[:, 0], deg, w=weights)
        py = np.polyfit(s, path[:, 1], deg, w=weights)
        t = np.linspace(0.0, s[-1], 4 * n_out)
        dense = np.column_stack([np.polyval(px, t), np.polyval(py, t)])
        # Resample evenly by the fitted curve's own length, so point k always means
        # "k/n of the way along the line" from frame to frame.
        ds = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(dense, axis=0).T))))
        target = np.linspace(0.0, ds[-1], n_out)
        return np.column_stack([np.interp(target, ds, dense[:, 0]), np.interp(target, ds, dense[:, 1])])

    def _extend_to_bottom(self, curve: np.ndarray, rh: int) -> np.ndarray:
        """Let the drawn line start at the bottom of the ROI (straight along its near end).

        Which scanline is the first one measured changes with the dash/gap pattern; a
        line that always starts on the same row does not hop at the car's end. Only short
        gaps are bridged (draw_extend_fraction of the ROI height). Display only.
        """
        gap = (rh - 1) - curve[0, 1]
        if gap <= 0.5 or gap > self.config.draw_extend_fraction * rh or len(curve) < 2:
            return curve
        tangent = curve[0] - curve[min(3, len(curve) - 1)]  # pointing toward the car
        if tangent[1] <= 1e-6:
            return curve
        bottom = curve[0] + tangent * (gap / tangent[1])
        start = np.vstack([bottom, curve])
        # Resample so the points stay evenly spaced along the (now longer) line.
        cum = self._length(start)
        s = np.linspace(0.0, cum[-1], len(curve))
        return np.column_stack([np.interp(s, cum, start[:, 0]), np.interp(s, cum, start[:, 1])])

    def _lost(self, roi_top_px: int) -> DetectionResult:
        self._lost_frames += 1
        if self._lost_frames > self.config.draw_reset_after_lost:
            self._draw_state = None  # the road may look completely different when it comes back
            self._drawn = ()
        held = self._drawn if self._lost_frames <= self.config.draw_hold_frames else ()
        # found=False and zero offsets as before: the held points are for drawing only.
        return DetectionResult(found=False, center_points=held, roi_top=roi_top_px)

    @staticmethod
    def _length(line: np.ndarray) -> np.ndarray:
        """Cumulative arc length along a polyline."""
        return np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))

    @classmethod
    def _at(cls, line: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Points at arc lengths ``s`` from the line's start; past its end, keep going straight."""
        cum = cls._length(line)
        pts = np.column_stack([np.interp(s, cum, line[:, 0]), np.interp(s, cum, line[:, 1])])
        beyond = s > cum[-1]
        if beyond.any() and len(line) >= 2:
            tangent = line[-1] - line[-2]
            norm = np.linalg.norm(tangent)
            if norm > 1e-9:
                pts[beyond] = line[-1] + np.outer(s[beyond] - cum[-1], tangent / norm)
        return pts

    def _smooth_drawn_line(self, curve: np.ndarray, width: int) -> np.ndarray:
        """EMA of the curve so the yellow line glides. Display only (steering is not smoothed).

        Old and new lines are compared at the same arc length from the car, and the length
        is smoothed on its own: when the far end grows or shrinks (one dash more or less),
        the rest of the line stays where it is instead of sliding along.
        """
        cfg = self.config
        self._lost_frames = 0
        if self._draw_state is None:
            self._draw_state = curve
            return self._draw_state
        old = self._draw_state
        len_new, len_old = self._length(curve)[-1], self._length(old)[-1]
        common = np.linspace(0.0, min(len_new, len_old), len(curve))
        shift = float(np.hypot(*(self._at(curve, common) - self._at(old, common)).T).mean())
        lo, hi = cfg.draw_fast_from_fraction * width, cfg.draw_fast_full_fraction * width
        speed = float(np.clip((shift - lo) / max(hi - lo, 1e-6), 0.0, 1.0))
        alpha = cfg.draw_smoothing_alpha + (cfg.draw_fast_alpha - cfg.draw_smoothing_alpha) * speed
        if shift > cfg.draw_outlier_fraction * width:
            self._jump_frames += 1
            if self._jump_frames == 1:  # a single-frame jump: barely move
                alpha = cfg.draw_smoothing_alpha * cfg.draw_outlier_damping
        else:
            self._jump_frames = 0
        length = alpha * len_new + (1 - alpha) * len_old
        s = np.linspace(0.0, length, cfg.draw_n_points)
        self._draw_state = alpha * self._at(curve, s) + (1 - alpha) * self._at(old, s)
        return self._draw_state

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _runs(row: np.ndarray) -> List[Tuple[int, int]]:
        """Return [start, end) index pairs of consecutive non-zero pixels."""
        on = (row > 0).astype(np.int8)
        edges = np.diff(np.concatenate(([0], on, [0])))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        return list(zip(starts.tolist(), ends.tolist()))

    @staticmethod
    def _runs_per_row(rows: np.ndarray) -> List[List[Tuple[int, int]]]:
        """``_runs`` of every row of a 2D array, in one vectorised pass."""
        on = (rows > 0).astype(np.int8)
        pad = np.zeros((on.shape[0], 1), np.int8)
        edges = np.diff(np.hstack([pad, on, pad]), axis=1)
        row_s, starts = np.nonzero(edges == 1)
        _, ends = np.nonzero(edges == -1)  # row-major order: starts and ends pair up
        out: List[List[Tuple[int, int]]] = [[] for _ in range(on.shape[0])]
        for r, a, b in zip(row_s.tolist(), starts.tolist(), ends.tolist()):
            out[r].append((a, b))
        return out

    def _center_on_row(self, row: np.ndarray, ref_x: float, depth: float,
                       runs: Optional[List[Tuple[int, int]]] = None) -> Optional[Tuple[float, float]]:
        """Asphalt-run middle on one scanline as ``(x, weight)``, or ``None`` if no road.

        Follows the road run closest to ``ref_x`` (the center found one row
        below), so side roads and other mat areas are ignored.
        weight 1.0 = both road edges seen, 0.4 = one edge seen (other edge
        estimated from perspective), 0.0 = road fills the whole row.
        """
        cfg = self.config
        w = row.shape[0]
        runs = [r for r in (self._runs(row) if runs is None else runs)
                if (r[1] - r[0]) >= cfg.min_run_fraction * w]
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
            if depth > 1 and cfg.learn_width:  # learn how wide the road looks at this depth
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
