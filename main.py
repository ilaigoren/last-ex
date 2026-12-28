"""Autonomous FPV RC car - command line entry point.

    python main.py video-overlay --input videos/2026110811243200.mp4
    python main.py video-overlay                        # no --input: a page with an "Upload video" button
    python main.py video-overlay --input outputs/live/original.mp4 --live-preset --track-theme light --out outputs/live_replay
    python main.py simulate --track oval --display
    python main.py simulate --track playmat --gui        # cockpit: AUTO / MANUAL / E-STOP, live throttle
    python main.py benchmark
    python main.py tune --trials 20
    python main.py live --track-theme light --gui       # the real car, from the cockpit window
    python main.py live --track-theme pink --gui        # ...on the pink sheet with white lines
    python main.py calibrate --input videos/2026110811243200.mp4   # race-day colour tuning
    python main.py dashboard --port 8000                # browse / compare archived live runs (outputs/runs)

Run ``python main.py <mode> --help`` for all options of a mode.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, fields, replace
from functools import partial
from pathlib import Path

from src.actuators.actuators import (DEFAULT_MAX_THROTTLE, DEFAULT_MIN_THROTTLE, ByteMappedSimActuator,
                                     MockActuator, RCActuator, RCConfig, SimActuator)
from src.actuators.hardware_test import run_hardware_test
from src.control.pid_controller import PIDConfig, PIDController, ThemePresetController, live_pid_config
from src.engine.autonomous_loop import AutonomousLoop, LoopStats
from src.engine.benchmark import (DEFAULT_SCENARIOS, TABLE_HEADER, Scenario, format_row,
                                  make_simulator, run_benchmark, tune)
from src.interfaces.controller import Controller
from src.io.data_logger import DataLogger
from src.io.overlay_renderer import OverlayRenderer
from src.io.video_sources import (DEFAULT_RTSP_URL, RTSP_BACKENDS, RTSP_TRANSPORTS, FileVideoSource,
                                  LiveStreamVideoSource, open_live_source,
                                  RealTimeVideoSource, SimVideoSource)
from src.runs.archive import LIVE_DIR, RUNS_DIR, LiveRunRecorder, make_run_id, now
from src.vision.calibrator import VisionCalibrator
from src.vision.cv_lane_detector import THEMES, CVLaneDetector, LaneDetectorConfig


def load_pid(path: str | None, base: PIDConfig | None = None) -> PIDConfig:
    """PID settings from a JSON file (e.g. the output of ``tune``), else ``base`` (defaults).

    Keys the file does not set keep their value from ``base``.
    """
    base = base or PIDConfig()
    if not path:
        return base
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f.name for f in fields(PIDConfig)}
    return replace(base, **{k: v for k, v in data.items() if k in known})


# The real car's camera geometry, measured on its live stream (outputs/live, 1280x720): the
# straight's edge lines meet at ~55.5 % of the height (the course videos: 48 %) and the far edge
# of the mat sits at ~60 %; a ROI from 55 % (the default) took in shoes, chair legs and the
# base of the wall, dark blobs on a light floor that the light theme can take for dashes.
# Used by ``live`` unless a --vision-config (from ``calibrate`` on the live stream) is given.
# The second run (90 s) lost the lane in curves for two reasons, both fixed here:
#  * the lane width was learned from the white run, which on a mat is the whole mat (+ a light
#    floor): 2.2 -> 5.6, so dashes, margins and chain hops were sized for a lane twice as wide.
#    The width is now fixed at what this camera shows (edge lines on a straight: 2.3-2.65 x the
#    depth below the horizon);
#  * the mat lies on a light grey floor that passes the absolute "white" range: road pixels must
#    also reach 75 % of the ROI's bright (mat) level, and a stretched dark blob only counts as a
#    dash with mat on both sides ACROSS it (the mat border has mat along it and floor beyond).
# Replay of that run: 56.9 % -> 66.0 % of frames found, the left hairpin 1 % -> 100 %, and the
# ceiling / mat-border frames the old settings took for a lane are rejected.
#
# Seventh run (Dec 2026, light track, two top-down phone clips): the car hugged the right border
# on the short straights before the corners and turned in at full lock 2-3 car lengths early,
# cutting across the inner border. The trace was right (yellow on the dashes, dashes vs solid
# borders told apart), but every corner set a turn signal >= 0.35 as soon as it was in view and
# committed full lock with its inner apex at depth ratio 0.27-0.36 (5-7 camera heights, 1.6-2
# lane widths ahead), while the inner border still ran on beside the car: the feed-forward pulled
# the car to the inside all along the straight, then the commit floor overrode the offset terms.
# Now a sweep is rated by the corner's inner apex, the ramp runs 0.4 -> 0.65, and while the inner
# border still runs on past depth ratio 0.6 the turn stays at 0.35: below the 0.4 commit, and
# live_pid_config gives no feed-forward below it (it only slows the car). Full lock now comes
# with the apex ~2.8 camera heights ahead.
#
# Ninth run (Dec 2026, top-down video_1): both 90-degree corners and the straights were clean, but
# the car made only the first half of the 180-degree right hairpin and drove on straight off the
# sheet. The inner-wall guard above held that turn at 0.35 on every frame (never a commit): the
# hairpin's island tip is rounded and lies past where the U-turn must start, so its apex stalled at
# depth ratio 0.47-0.58 instead of walking into the near zone as a 90-degree corner's does - while
# the outer border, running across the lane in front, already put the apex at 0.78-0.98. With the
# offset terms alone the wheel fell to 48-55 % half-way round. Now the guard lets go for a
# hairpin: the outer border places the apex at >= 0.7, the island's trace ends at depth ratio 0.5
# or nearer, and the lookahead already leans >= 0.3 into the turn (the dashes curve round the
# tip; before a 90-degree corner they still run straight). Such a committed turn is then held at
# its peak for up to 20 frames (~0.8 s) after the hairpin was last seen - unless the lane ahead
# swings back (lookahead 0.4 below its peak, or past straight), the car cuts inside, or the other
# way commits. On the replay of that run frames 0-623 (both 90-degree corners, all straights) are
# unchanged; the U-turn's signal is committed from frame 624 instead of capped at 0.35.
#
# White sheet in live (Dec 2026, videos/white_track.mp4 replayed under the real car's conditions:
# its 1280x720 stream, lower horizon, the current room's bluish grey floor, exposure, glare): the
# light theme found the lane on 4 % of the on-lane frames of the composite "live" replay (11 % at
# 38 % darker exposure: absolute V >= 110), and auto locked DARK from the floor or a dim sheet.
#  * the sheet is found by its own whiteness level in each frame, and only if it is the brightest
#    surface in view (light_adaptive_sheet, light_sheet_brightest);
#  * the on-the-sheet gate is 0.3 of the ROI instead of 0.45 (light_min_sheet_fraction): at the
#    sheet's edge and outer corners the lane was lost with its lines in plain view - and a fresh start
#    on one dash needs both borders (light_fresh_both_borders);
#  * auto votes only for a theme whose LANE it sees (auto_lane_vote) and stays lost until then.
# The light / auto controller gets the proven corner-lock family too (LIGHT_LIVE_PID below).
LIVE_CAMERA = {"horizon": 0.555, "roi_top": 0.60, "width_slope": 2.4, "learn_width": False,
               "light_relative_value": 0.75, "light_perpendicular_dash_test": True,
               "corridor_turn_apex": True, "corridor_turn_far": 0.4, "corridor_turn_near": 0.65,
               "corridor_turn_min": 0.2, "corridor_wall_q": 0.6, "corridor_wall_cap": 0.35,
               "corridor_wall_outer_q": 0.7, "corridor_wall_tip_q": 0.5, "corridor_wall_lead": 0.3,
               "corridor_uturn_frames": 20, "corridor_uturn_settle": 0.4,
               "light_adaptive_sheet": True, "light_min_sheet_fraction": 0.3,
               "light_fresh_both_borders": True, "auto_lane_vote": True}


# Tenth run (Dec 2026, pink track, outputs/live + top-down video_1 at --max-throttle 0x97 and video_2
# slower): the car left the track at a 180-degree hairpin on every lap (and the slow run in a
# 90-degree left). Every corner of this sheet is tighter than the car's tightest turn (full lock:
# ~92 px radius right, ~115 px left in the top-down view; the hairpins' centre line ~67 px), so any
# partial lock runs wide - yet the turn signal reached the commit on 0-9 frames per corner and the
# wheel sat at full lock on only ~51 % of corner frames: the D term (offset jumps, up to +-237 %)
# and the near offset pulled it back mid-corner. Slowing down does not shrink a turning circle
# that is set by the steering stops (the slower run ran just as wide and stalled to a crawl at full
# lock). The pink controller therefore
#  * holds FULL lock once the lane ahead leans >= 0.45 into a turn on 2 frames in a row and the
#    detector has seen that corner (turn signal >= 0.15 that way within 0.6 s), until the lane
#    ahead is back within 0.4 of straight (``corner_lock_*``);
#  * integrates only near the line (|error| <= 0.25, else the integral bleeds off in ~0.5 s):
#    every corner had wound it to its +-14.5 % limit, which then steered the next straight (the
#    side-to-side drift) and fought the next, opposite corner;
#  * caps the D term at +-30 % so a one-frame offset jump cannot throw the wheel across.
#
# Eleventh run (Dec 2026, pink, video_1 clockwise + video_2 counter-clockwise top-down clips): the
# lock never armed in the final 180-degree right hairpin, nor in the 90-degree left where video_2 ran
# wide. In both the lane ahead leaned far enough (lookahead +0.73..+0.97 for 12 frames; -0.52..-0.94),
# but the detector's turn signal - its cue - stayed at 0 or the wrong sign: a hairpin's outer border
# runs ACROSS the whole view, which the sweep test rightly refuses as a corner direction. The wheel
# sat at 54-84 % and the car drove off the sheet. Now a lane BENT that way (lookahead >= 0.3 beyond
# the near offset) is a cue too: a car merely yawed on a straight shifts both points alike. On the
# live detections of that run this arms the lock at the hairpin (0 -> 13 full-lock frames of 22) and
# 5 frames earlier in the left 90, with no lock on any straight (none had a bend >= 0.2 at a lead
# >= 0.45).
#
# Twelfth run (Dec 2026, pink, --max-throttle 0x95, 3 laps, top-down video_1 tracked in sheet
# coordinates): lap 1 clean, laps 2 and 3 off the sheet at the exit of the bottom-left 180-degree right
# hairpin. Same car in all three (full-lock radius 85-104 px, 180-190 px/s); the difference was the
# second 90-degree left just before it. In laps 2 and 3 the car had cut to the INSIDE of that left
# (near offset +0.29 / +0.45), which shifts the far point away from the turn too, so the lock's
# "lane ahead within 0.4 of straight" test let go with the turn unfinished: physical heading 34-35
# degrees short of the leg (lap 1: 7). The car then crossed the leg diagonally (25-40 degrees off all
# the way) onto the inside of the hairpin, where the lead (lookahead >= 0.45) came 0.34-0.40 s later
# than lap 1's at the same point, at the bottom of the U - and the full-lock arc ran over the left
# border. ``corner_lock_inside`` counts a third (the far/near depth ratio of LIVE_CAMERA: 22 / 68 rows
# below the horizon) of an inside offset as lane still to turn. On that run's detections the two lefts
# hold 6-7 frames longer (~26-31 degrees at the measured full-lock yaw rate); lap 1 changes only by 1-2
# frames at exits where the top-down showed the car short of the next leg, and no lock arms anywhere
# it did not before.
#
# Thirteenth run (Dec 2026, pink, two archived runs with --pid hold.json, top-down clips synced by
# hand): all four exits were at the two 180-degree RIGHT hairpins. The car's full-lock circle is wider
# than these hairpins, so the exit side is set by where it comes in: in run 2 the hairpins entered at
# near offset -0.09..+0.37 (toward the outside) were made, those at -0.18 / -0.24 (inside) ran over the
# outer border (into the empty bay by the sign, or off the sheet); run 1 came in at -0.35, and at +0.12
# still yawed from over-rotating out of the left corner before it. Two controller faults caused that:
#  * over-rotation after the corner before it: when the lock let go, the turn hold re-armed from the
#    detector's lingering signal (its hairpin hold kept it at 0.41 for 9 frames) and kept full lock
#    3 more frames, then the wheel unwound at 600 %/s - ~0.2 s of extra full lock, and the car ended on
#    the inner border of the next straight (offset -1.0). ``corner_lock_clean_exit`` ends the hold
#    with the lock and unwinds at the commit rate. Replayed on the two runs' live detections, frames at
#    >= 80 % lock after a release that ends the corner: 9 -> 0 and 11 -> 0 (a lock that lets go for a
#    frame mid-corner while the turn signal still commits is unchanged: 17 and 12 frames);
#  * a turn signal against the lane: a false hard LEFT (-0.66, lane ahead +0.43 to the right) committed
#    full left at the right hairpin's entry, and twice a left signal held the wheel at 3-18 % with the
#    lane 0.7-1.0 to the right. ``turn_veto_*`` drops such a signal (14 of 185 commit frames, none in a
#    corner the car was positioned for).
#
# Fourteenth run (Dec 2026, pink, two more archived runs with --pid hold.json, top-down clips): the
# corner exits are clean now; every exit was at a hairpin. At the finger hairpin (the 180-degree
# right after the two 90-degree rights) the lock let go 3-11 frames in on all three laps of the
# 3-lap run: the far point dips as the outer border runs across the view (lookahead 0.78 -> 0.35,
# 0.42 -> 0.10), and the wheel went back to 35-65 % until the lock re-armed 4-9 frames later - on
# lap 3 it never did (the trace then ran out at the sheet's edge, the wheel counter-steered to 9 %
# and the car left the sheet). In the top-down clips the full-lock turning radius did not change
# with speed (correlation -0.14 / +0.07 / -0.10 over three runs), so a corner at full lock takes
# about half a second whatever the speed. ``corner_lock_min_s`` keeps a fresh lock until the wheel
# has been at full lock that way for 0.48 s; on the four archived runs' live detections it bridges
# 10 such releases and lengthens one 90-degree exit by one frame.
# Slowing down before the hairpins was weighed and left out: entries made and missed came at the
# same throttle (0x95-0x96, then 0x98 at full lock) and phone-measured speed (finger: 178 / 188
# made, 196 missed; the lobe was made at 200 px/s); the radius is set by the steering stops, the
# lock arms 1-4 frames after the hairpin shows (too short for a car that needs ~0.4 s to change
# speed), and the only byte below cruise is 0x94 - a coast would land at the lock, where the
# tenth run stalled.
#
# Fifteenth run (Dec 2026, pink, outputs/runs/2026-12-23_18-38-27, --pid hold.json): the straights and
# 90-degree corners are clean; every miss is at a 180-degree RIGHT hairpin. Its full-lock circle is
# wider than the hairpin, so the car leaves it two turning radii from where it turned in, whatever the
# timing: the exit side is set by the entry side. The finger hairpin (after the two right 90s) was
# entered at the lane center (near offset -0.05..+0.04) on all four laps and ran over its outer border
# into the empty bay each time (the last lap did not recover). Over the 74 archived lobe passes (the
# right hairpin after the two lefts) entries inside (<= -0.25) failed 6 of 11 times, central ones 5 of
# 38, outside ones (> +0.15) 2 of 25. On the 76 archived finger approaches the straight before it
# lasts a median 1.13 s, but the hairpin shows (lookahead >= 0.15) only 0.20 s before the lock - about
# the command delay - so the setup cannot wait to see it. Instead: the car leaves a right 90 on its
# outside (+0.2..+0.8), and the offset terms then pulled it across the lane (to -0.1..-1.0) and back to
# the center before the finger. ``setup_*`` keeps it on the outside of right turns once a right lock lets
# go, until the next lock arms. A left lock ends it, so the legs into the second left and into the lobe
# are driven as before; only the short leg from the finger to the first left starts with it. It starts
# once the car is back in from the outside, and pauses while the car is more than twice the bias out,
# so a car that ran wide steers back in as before. On straights the car rides at near offset ~+0.22
# (0.44 half-lanes; the lobe was made from +0.3..+0.5). The lobe miss of this run is not helped by it:
# the second left let go after 2 frames (armed 0.40 s after the first left let go, so not "fresh" for
# the minimum lock) and the car left it on the lobe's inside - a one-off in the 74 lobe passes;
# loosening that guard would hold 38 false short locks of the archive. On the 17 archived runs' live
# detections (30825 frames) every lock arms and lets go on the same frame as before; the legs after a
# left lock change by <= 1 %; a right lock that lets go for a few frames mid-hairpin gets a median
# 1.3 % (at most 13 %, from the integral the straight before left) less right steering in the gap; with
# the car near the outer border (near offset > 0.4) it steers back in as before (median 0, the
# integral aside). In a straight-lane model with the command delay the finger entry moves out by
# +0.10 on average (up to +0.19; nothing with a 20 % steering deadband and the car already centred).
#
# Sixteenth run (Dec 2026, pink, seven archived runs 19-36-01..19-53-36 with the setup above, five of
# them at --max-throttle 0x94): turns slowed down by 20-25 % on request, straights unchanged. The corner
# speed can be measured in the onboard video: at full lock the turning radius is set by the steering
# stops, so the yaw rate (the room shifting sideways above the horizon) is proportional to the speed.
# In run 2026-12-15_21-35-14, whose throttle was lowered while driving, right turns at full-lock 0x94
# yawed 23 % slower than at 0x97 (median 411 vs 537 px/s), ~7-8 % a byte. ``turn_throttle_cut`` takes
# 3 of the 4 steering-boost bytes away while a corner lock is held (full lock 0x95 instead of 0x98 at
# --min-throttle 0x94) and gives them back on the frame the lock lets go. Too little throttle at full
# lock has stalled this car before: at full-lock 0x95 after 0x91-0x92 straights run
# 2026-12-15_21-40-37 stopped dead in two right turns (5.8 s, 8.7 s), and left turns at 0x94 after
# 0x90-0x91 straights crawled (median 85 px/s). So a turn never gets less than the straight's byte, and
# after 3 s at full lock the full boost is back (99 % of the archive's 448 corners at 0x98 took under
# 2.2 s, ~2.9 s 23 % slower). That slower turns alone decide the hairpins is not shown by the archive: the
# corner speed at 0x98 fell from 655 to 379 px/s over the evening's runs (battery), and the two
# slowest runs still lost the lane at a right turn.
#
# Seventeenth run (Dec 2026, pink, 2026-12-23_20-43-15 and 20-47-40 with the turn slow-down: much
# better, except the first hairpin): the finger. Slowed down, its lock let go ~0.55 s in on 5 of its 9
# passes (before: 14 of 64), 3 times for good (lane lost, stop; before: 2 of 64). The far point dips
# (lookahead -0.28..+0.23) with the car on the inside (near offset -0.33..-0.50) at about the same angle
# as before (~200 px of camera yaw), but later on the clock: after the 0.48 s minimum lock. In 9 of the
# 10 such releases of the slowed runs (near offset <= -0.3, under 0.6 s at full lock) the far point was
# back within 1-5 frames, by 0.70 s: frames in which the car was still turning (command delay ~0.2 s).
# ``corner_lock_hairpin_s`` holds a right lock with the car on its inside up to 0.7 s. Slowed down, the
# right 90s that the car left on their inside let go at 0.73 s or later; at full speed some did from
# ~0.6 s, so the hold needs the slow-down. On the five slowed runs' live detections it holds those 10
# locks and one more by a frame (on the right-only loop of 20-46-20), and changes no other lock.
#
# The proven sheet-track controller (tenth to fifteenth runs above, all committed and replayed on the
# archive's live detections): corner lock with its cue / bend arming, inside compensation, clean exit
# and minimum hold, the turn-signal veto, integral anti-windup and the D-term cap. None of it depends on
# where a track's corners are, only on corners that are tighter than the car's full-lock circle. (The
# stale lock is cleared on a lane-loss stop by the controller itself, and the full-lock throttle boost is
# --steer-throttle-boost: both for every theme.)
SHEET_LIVE_PID = {"corner_lock_on": 0.45, "corner_lock_off": 0.4, "corner_lock_frames": 2,
                  "corner_lock_cue": 0.15, "corner_lock_memory_s": 0.6, "corner_lock_bend": 0.3,
                  "corner_lock_inside": 0.33, "corner_lock_clean_exit": True, "corner_lock_min_s": 0.48,
                  "turn_veto_side": 0.35, "turn_veto_bend": 0.3,
                  "integral_zone": 0.25, "integral_bleed_s": 0.5, "derivative_limit": 30.0}
# Pink only, on top: the outside setup is tied to the pink sheet's layout (its 180-degree hairpins all
# turn right), and the turn slow-down with the hairpin hold that needs it is still being tried there.
PINK_LIVE_PID = {**SHEET_LIVE_PID,
                 "corner_lock_hairpin_s": 0.7, "corner_lock_hairpin_inside": 0.3,
                 # Dec 28: no outside setup - straights steer to the dashed center line. The bias
                 # (0.15, and 0.25 tried) held the car off-center (+0.17..+0.21 on straights) and its
                 # swing back put the lobe entry on the inside, the entries that fail most (6 of 11;
                 # center 5 of 38). setup_dir stays 1 only as the side of the hairpins (right turns), for
                 # the hairpin hold and the early release below.
                 "setup_dir": 1, "setup_bias": 0.0,
                 # Dec 28: a LEFT lock's 0.48 s minimum ends once the lane ahead points 0.10 to the right.
                 # In run 13-27-51 it held full left before the lobe until +0.28 and the car over-rotated;
                 # archived passes held past +0.10 made the lobe 1 time in 9 (others 63 of 106). Replayed on
                 # 50 archived runs it ends 21 of 358 left locks ~0.1 s earlier and no right lock.
                 "corner_lock_cross_release": 0.10,
                 # Dec 28, run 15-07-45 (synced top-down clip): the second left before the lobe let go after
                 # 0.50 s with the lane still left of the car (near -0.79, far -0.35), ~20 degrees short of the
                 # leg; the car drifted to the lobe's inside and left the sheet at its exit. Now a LEFT lock goes
                 # on, up to 0.75 s, while the near offset is >= 0.5 to the left (until the release above). Of
                 # 76 archived lobe passes 25 of the 35 let go at <= -0.4 failed (others 14 of 41). Replayed on 58
                 # runs it holds 17 left locks a median 3 frames longer and changes no right lock.
                 "corner_lock_outside_s": 0.75, "corner_lock_outside": 0.5,
                 # Dec 28, run 15-27-56 (synced top-down clip): with the hold above, all three tries still left
                 # the sheet at the lobe. The car came out of the first left near the left border, which shifts
                 # the far point right, so the second left locked late and ran wide to the lobe's inside. Of 83
                 # archived lobe passes 30 of the 54 with a late second left failed (others 9 of 29). The arming
                 # test of a left soon after a real left (up to 1.2 s) now counts the inside offset like the release does.
                 # Runs 15-43-16 / 15-44-14: such a lock let go after 0.07-0.13 s, as a lock within 0.5 s of the
                 # last one had no minimum; it is a new turn now (minimum lock and hold above apply).
                 # Dec 28, run 15-59-26 (synced top-down clip): 0 of 4 lobes with all of the above working. The
                 # second left still ended with the lane 0.47-0.68 left of the car, and from the lobe's inside
                 # the car's full-lock circle does not fit on the sheet. Of 95 archived lobe passes 13 of the 14
                 # let go at <= -0.6 failed (at >= -0.4: 12 of 51). So the second left now arms from 0.12 s after
                 # the first on a lean of 0.3, and holds up to 1.0 s until the near offset is back above -0.3,
                 # also past the release at +0.10 (which stays for every other left).
                 # Same run: in the finger (frame 659) and the lobe (822) a doubtful sighting (confidence 0.75)
                 # ended the right lock and the car went straight off. Below 0.8 a sighting no longer ends a
                 # right lock, up to 2 s at full lock; a lane not found still stops the car after 0.4 s.
                 # On a lap model calibrated on this run, failed lobes went from 64 of 79 to 43 of 93; not yet
                 # driven on the track.
                 "corner_lock_arm_inside": 0.33, "corner_lock_arm_from_s": 0.12, "corner_lock_arm_to_s": 1.2,
                 "corner_lock_arm_level": 0.3, "corner_lock_second_inside": 0.3, "corner_lock_second_s": 1.0,
                 "corner_lock_sure": 0.8,
                 "turn_throttle_cut": 3, "turn_throttle_cut_max_s": 3.0}
# White sheet, black lines (Dec 2026): its tape lines and corners are drawn like the pink sheet's (both
# tighter than the car's full-lock circle), so --track-theme light - and auto once it reads a white sheet,
# see live_controller - drives with the proven sheet controller; nothing pink-only.
LIGHT_LIVE_PID = dict(SHEET_LIVE_PID)
LIVE_PID_BY_THEME = {"pink": PINK_LIVE_PID, "light": LIGHT_LIVE_PID}
# Dark keeps live_pid_config() as it is (auto too, until it settles on light).


def live_pid_base(theme: str | None) -> PIDConfig:
    """The live controller for a detector theme: ``live_pid_config()``, plus the theme's preset
    (PINK_LIVE_PID on pink, LIGHT_LIVE_PID on light; dark and auto: none)."""
    base = live_pid_config()
    extra = LIVE_PID_BY_THEME.get(theme or "")
    return replace(base, **extra) if extra else base


def live_controller(detector: CVLaneDetector, pid_path: str | None) -> Controller:
    """The live controller for ``detector``'s theme (``--pid`` JSON on top). With ``auto`` it follows
    the theme the detector settles on: the light preset from the first frame it reads as a white
    sheet - the theme is only known once the camera sees the track, the controller preset was fixed
    at start-up before, so auto drove a white sheet without the corner lock."""
    theme = detector.config.track_theme
    if theme != "auto":
        return PIDController(load_pid(pid_path, live_pid_base(theme)))
    presets = {t: load_pid(pid_path, live_pid_base(t)) for t in ("dark", "light")}
    return ThemePresetController(lambda: detector.theme, presets, initial=detector.theme)


THEME_HELP = ("dark = navy road + white dashes, light = white sheet + thin black lines, pink = pink sheet + "
              "thin white (or black) lines, auto = dark or light, decided from the first second (default; a "
              "--vision-config keeps its own)")


def load_vision(args: argparse.Namespace, base: LaneDetectorConfig | None = None) -> LaneDetectorConfig:
    """Detector settings: ``--vision-config`` (if any, else ``base``), with ``--track-theme`` on top.

    Without either flag the theme is ``auto``; a calibrated JSON keeps its own theme.
    """
    cfg = LaneDetectorConfig.load(args.vision_config) if args.vision_config else (base or LaneDetectorConfig())
    return cfg.with_theme(args.track_theme or (None if args.vision_config else "auto"))


def print_summary(stats: LoopStats, out_dir: str | None, source_fps: float) -> None:
    print(f"frames processed : {stats.frames}  (lane lost in {stats.lost_frames})")
    print(f"latency          : mean {stats.mean_latency_ms:.1f} ms, p95 {stats.p95_latency_ms:.1f} ms "
          f"(frame budget at {source_fps:.0f} fps = {1000 / source_fps:.0f} ms)")
    print(f"processing speed : {stats.processing_fps:.1f} fps including video encoding")
    if out_dir:
        print(f"outputs          : {out_dir}/original.mp4, overlay.mp4, log.csv")


class ReplayDiagnostics:
    """``diagnostics.csv`` for ``video-overlay --live-preset``: what the detector reported and the
    controller commanded per frame (a recorded live run replayed offline, no car involved)."""

    COLUMNS = ("time", "frame", "found", "confidence", "offset", "lookahead", "curvature", "wheel", "speed",
               "vision_ms", "control_ms")

    def __init__(self, path: Path, timing=dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", encoding="utf-8", newline="")
        self._file.write(",".join(self.COLUMNS) + "\n")
        self.timing = timing

    def __call__(self, packet, detection, command) -> None:
        t = self.timing()
        self._file.write(f"{packet.timestamp:.3f},{packet.index},{int(detection.found)},{detection.confidence:.2f},"
                         f"{detection.offset:.3f},{detection.lookahead_offset:.3f},{detection.curvature:.3f},"
                         f"{command.wheel_percent:.1f},{command.speed:.1f},{t.get('vision_ms', 0.0):.2f},"
                         f"{t.get('control_ms', 0.0):.2f}\n")

    def close(self) -> None:
        self._file.close()


def cmd_video_overlay(args: argparse.Namespace) -> None:
    if not args.input:  # nothing to replay yet: the page where the user picks a video of their own
        from src.dashboard.server import serve
        print("no --input: opening the upload page - pick any FPV video there (offline, no car involved)")
        serve(port=0, open_browser=True, page="#replay")
        return
    # Load the configs first: a typo in --vision-config / --pid must not truncate an existing log.csv.
    live = getattr(args, "live_preset", False)
    detector = CVLaneDetector(load_vision(args, LaneDetectorConfig(**LIVE_CAMERA) if live else None))
    controller = live_controller(detector, args.pid) if live else PIDController(load_pid(args.pid))
    source = FileVideoSource(args.input, max_frames=args.max_frames)
    out_dir = args.out or str(Path("outputs") / Path(args.input).stem)
    if live and Path(out_dir).resolve() == Path(args.input).resolve().parent:
        raise SystemExit("error: --live-preset would overwrite the recorded run next to --input; pass --out")
    logger = DataLogger(out_dir, fps=source.get_fps(), video_scale=args.video_scale)
    diagnostics = ReplayDiagnostics(Path(out_dir) / "diagnostics.csv") if live or args.diagnostics else None
    loop = AutonomousLoop(source, detector, controller, MockActuator(),
                          OverlayRenderer(), logger, display=args.display, on_frame=diagnostics)
    if diagnostics is not None:
        diagnostics.timing = lambda: loop.timing
    print(f"processing {args.input} ({source.frame_count()} frames @ {source.get_fps():.2f} fps) ...")
    try:
        stats = loop.run()
    finally:
        if diagnostics is not None:
            diagnostics.close()
    print_summary(stats, out_dir, source.get_fps())
    print(f"track theme      : {detector.theme_summary()}")


def cmd_simulate(args: argparse.Namespace) -> None:
    duration = args.duration if args.duration is not None else (600.0 if args.gui else 60.0)
    scenario = Scenario(args.track, duration, noise=args.noise, seed=args.seed)
    sim = make_simulator(scenario)
    controller = PIDController(load_pid(args.pid))  # before the logger truncates an old log.csv
    name = Path(args.track).stem if args.track.endswith(".json") else args.track.replace(":", "_")
    out_dir = None if args.no_record else (args.out or str(Path("outputs") / f"sim_{name}"))
    if args.gui:
        from src.ui.cockpit import Cockpit
        from src.ui.cockpit_gui import run_cockpit  # tkinter only when asked for
        actuator = ByteMappedSimActuator(sim)  # the cockpit's throttle bytes drive the simulated car
        cockpit = Cockpit(actuator)            # starts in MANUAL, stopped
        logger = DataLogger(out_dir, fps=sim.camera.fps) if out_dir else None
        loop = AutonomousLoop(RealTimeVideoSource(SimVideoSource(sim, duration)), CVLaneDetector(), controller,
                              actuator, OverlayRenderer(), logger, hud=lambda: [f"Mode {cockpit.badge}"])
        print("Cockpit: MANUAL, car stopped. AUTO (or M) = lane following, W/A/D = drive by hand, Space = E-STOP.")
        stats = run_cockpit(loop, cockpit, title=f"Cockpit - simulator ({args.track})")
    else:
        logger = DataLogger(out_dir, fps=sim.camera.fps) if out_dir else None
        loop = AutonomousLoop(SimVideoSource(sim, duration), CVLaneDetector(), controller, SimActuator(sim),
                              OverlayRenderer(), logger, display=args.display,
                              realtime=not args.fast)  # pacing only applies with --display
        stats = loop.run()
    st = sim.stats
    print_summary(stats, out_dir, sim.camera.fps)
    print(f"race             : {st.laps} laps ({st.clean_laps} clean) in {st.time_s:.1f} s, "
          f"lap times {[round(t, 1) for t in st.lap_times_s]}, off-track events {st.off_track_events}")


def throttle_byte(text: str) -> int:
    """``--min/--max-throttle``: a byte from 0x80 (stop) to 0xFF. Anything lower would mean REVERSE."""
    try:
        value = int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number; write the byte in hex, e.g. 0x90")
    if not 0x80 <= value <= 0xFF:
        raise argparse.ArgumentTypeError(
            f"{text} = {value:#x} is outside 0x80 (stop) .. 0xFF; bytes below 0x80 drive in reverse. "
            "Write it in hex, e.g. 0x90 (a plain 90 is decimal = 0x5a)")
    return value


class LiveDiagnostics:
    """``diagnostics.csv`` next to log.csv in live mode: what the car saw and was sent, per frame.

    log.csv keeps the assignment's 4 columns; this file adds what a real-car debrief needs:
    was the lane found, the offsets, the turn signal (``curvature``, as in the replay's file), the exact bytes, how fresh the video frame was and where
    the PC spent its time (ms): ``frame_age_ms`` = frame waited for the loop, ``vision_ms``,
    ``control_ms``, ``send_ms`` (UDP), ``pc_latency_ms`` = frame arrived -> packet sent (all of
    the PC's share of the delay), ``post_ms`` = render + record + GUI in the background thread
    (not on the control path) and ``post_backlog`` = frames waiting for it.
    """

    COLUMNS = ("time", "frame", "found", "confidence", "offset", "lookahead", "curvature", "wheel", "speed",
               "steering_byte", "throttle_byte", "stream_fps", "frame_age_ms", "buffer_lag_ms", "skipped",
               "vision_ms", "control_ms", "send_ms", "pc_latency_ms", "post_ms", "post_backlog", "mode")
    TIMINGS = ("vision_ms", "control_ms", "send_ms", "pc_latency_ms", "post_ms", "post_backlog")

    def __init__(self, path: Path, source: LiveStreamVideoSource, actuator: RCActuator,
                 mode=lambda: "AUTO", timing=dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", encoding="utf-8", newline="")
        self._file.write(",".join(self.COLUMNS) + "\n")
        self.source, self.actuator, self.mode = source, actuator, mode  # mode: who drove (cockpit)
        self.timing = timing  # -> the loop's latest stage times (AutonomousLoop.timing)

    def __call__(self, packet, detection, command) -> None:
        steering, throttle = self.actuator.last_bytes  # the command was just sent: its real bytes
        st = self.source.stats()
        timing = self.timing()
        fmt = lambda v, d=1: "" if v is None else f"{v:.{d}f}"  # noqa: E731
        stages = ",".join(fmt(timing.get(k), 2) for k in self.TIMINGS)
        self._file.write(f"{packet.timestamp:.3f},{packet.index},{int(detection.found)},{detection.confidence:.2f},"
                         f"{detection.offset:.3f},{detection.lookahead_offset:.3f},{detection.curvature:.3f},"
                         f"{command.wheel_percent:.1f},{command.speed:.1f},{steering:#04x},{throttle:#04x},{fmt(st['stream_fps'])},"
                         f"{fmt(st['frame_age_ms'])},{fmt(st['buffer_lag_ms'])},{int(st['skipped'] or 0)},"
                         f"{stages},{self.mode()}\n")

    def close(self) -> None:
        self._file.close()


def live_rc_config(args: argparse.Namespace) -> RCConfig:
    # RCConfig refuses bad bytes (reverse throttle, min > max, center outside left..right):
    # ValueError -> "error: ..." exit 1, before anything talks to the car.
    return RCConfig(car_ip=args.ip, control_port=args.port, min_throttle=args.min_throttle,
                    max_throttle=args.max_throttle, steer_left=args.steer_left_byte,
                    steer_center=args.steer_center_byte, steer_right=args.steer_right_byte,
                    steer_throttle_boost=args.steer_throttle_boost, steer_deadzone=args.steer_deadzone,
                    invert_steering=args.invert_steering, dry_run=args.dry_run)


def steering_balance_note(rc: RCConfig, tolerance: float = 0.15) -> str | None:
    """A warning when full left and full right lie unequally far from the trimmed center, else None.

    Eleventh run (pink, --steer-center-byte 0x75, top-down clips tracked in sheet coordinates): full
    left (0x40) was 53 bytes from straight, full right (0xC0) 75, and the car's full-lock turning
    radius was 136-170 (left) vs 99-131 (right) in the same units - every left turn ran ~30-40 %
    wider, too wide for the sheet's 180-degree left hairpin. A trim moves straight ahead, not the
    servo's travel, so the lock bytes must move with it."""
    left, right = rc.steer_center - rc.steer_left, rc.steer_right - rc.steer_center
    if min(left, right) <= 0 or abs(left - right) <= tolerance * max(left, right):
        return None
    weak, fix = (("left", f"--steer-left-byte {max(rc.steer_center - right, 0):#04x}") if left < right
                 else ("right", f"--steer-right-byte {min(rc.steer_center + left, 0xFF):#04x}"))
    return (f"note             : full {weak} lock is {min(left, right)} bytes from center {rc.steer_center:#04x}, the other "
            f"side {max(left, right)}: {weak} turns will be wider. For equal locks add {fix} (check with --test-hardware)")


def any_byte(text: str) -> int:
    """``--steer-*-byte``: any byte 0x00..0xFF, written in hex (e.g. 0x40)."""
    try:
        value = int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number; write the byte in hex, e.g. 0x40")
    if not 0 <= value <= 0xFF:
        raise argparse.ArgumentTypeError(f"{text} is outside 0x00 .. 0xFF")
    return value


def cmd_live(args: argparse.Namespace) -> None:
    # Everything that can fail on bad arguments happens before anything talks to the car.
    rc = live_rc_config(args)
    print(f"steering bytes   : left {rc.steer_left:#04x}, center {rc.steer_center:#04x}, right {rc.steer_right:#04x}"
          f"{' (inverted)' if rc.invert_steering else ''}")
    note = steering_balance_note(rc)
    if note:
        print(note)
    print(f"throttle bytes   : stop {0x80:#x}, Speed > 0 % -> {rc.min_throttle:#x} .. {rc.max_throttle:#x}"
          f" (+{rc.steer_throttle_boost} at full steering lock)")
    if args.test_hardware:
        run_hardware_test(RCActuator(rc))  # no video needed; always ends with stop + center
        return
    detector = CVLaneDetector(load_vision(args, base=LaneDetectorConfig(**LIVE_CAMERA)))
    controller = live_controller(detector, args.pid)
    pid_config = controller.config
    url = args.url or f"rtsp://{args.ip}/live/ch00_1"
    source = open_live_source(url, transport=args.rtsp_transport, backend=args.rtsp_backend)
    # Without --out every recorded run gets its own folder under --runs-dir (copied to outputs/live
    # when it ends); with --out (or --no-archive: outputs/live) it records there as before.
    archive = not (args.out or args.no_record or args.no_archive)
    started = now()
    if archive:
        run_id = make_run_id(started, detector.config.track_theme, rc.max_throttle, Path(args.runs_dir))
        out_dir = str(Path(args.runs_dir) / run_id)
    else:
        out_dir = args.out or str(LIVE_DIR)
        run_id = Path(out_dir).name
    actuator = logger = diagnostics = cockpit = recorder = None
    outcome = "error"
    try:
        actuator = RCActuator(rc)  # starts the heartbeat (stop + center until the first command)
        if args.gui:
            from src.ui.cockpit import Cockpit
            cockpit = Cockpit(actuator)  # starts in MANUAL: the car stays at 0x80 until AUTO or a drive key
        if not args.no_record:
            logger = DataLogger(out_dir, fps=source.get_fps(), video_scale=args.video_scale)
            diagnostics = LiveDiagnostics(Path(out_dir) / "diagnostics.csv", source, actuator,
                                          mode=(lambda: cockpit.badge) if cockpit else (lambda: "AUTO"))
            # run_meta.json: written now (status "running") and completed after the car stopped.
            recorder = LiveRunRecorder(Path(out_dir), run_id, args, argv=getattr(args, "argv", None),
                                       mirror_to=LIVE_DIR if archive else None, started=started)
            recorder.start(theme=detector.config.track_theme, pid_config=pid_config, video_fps=logger.fps,
                           vision_config=detector.config)

        def hud() -> list[str]:
            steering, throttle = actuator.last_bytes
            t = loop.timing
            lines = source.hud_lines() + [f"Bytes S {steering:#04x} T {throttle:#04x}",
                                          f"PC {t.get('pc_latency_ms', 0):.0f} ms (vision {t.get('vision_ms', 0):.0f})"]
            return lines + ([f"Mode {cockpit.badge}"] if cockpit else [])

        # async_post: rendering, recording and the GUI run in a background thread, so the control
        # thread only does newest frame -> detect -> control -> UDP.
        loop = AutonomousLoop(source, detector, controller, actuator, OverlayRenderer(), logger,
                              display=not args.headless and cockpit is None, on_frame=diagnostics, hud=hud,
                              async_post=True)
        if diagnostics is not None:
            diagnostics.timing = lambda: loop.timing
        print(f"video stream     : {url} ({source.get_fps():.1f} fps measured, decoder {getattr(source, 'backend', '?')}, "
              f"transport {args.rtsp_transport})")
        try:
            if cockpit is not None:
                from src.ui.cockpit_gui import run_cockpit
                print("Cockpit: MANUAL, car stopped (0x80). AUTO (or M) = lane following, W/A/D = drive by hand, "
                      "Space = E-STOP, Q / Esc / closing the window / Ctrl+C = stop and quit.")
                stats = run_cockpit(loop, cockpit, title=f"Cockpit - live car {args.ip}", max_frames=args.max_frames,
                                    stream_stats=source.stats, release_source=source.release)
            else:
                print("Driving autonomously. Press Q in the video window (or Ctrl+C) to STOP the car.")
                stats = loop.run(max_frames=args.max_frames)
            outcome = "finished"
        except KeyboardInterrupt:
            stats = loop.stats  # loop.run() already stopped the car in its finally-block
            outcome = "interrupted"
    finally:
        # Normally loop.run() did both already (both are safe to repeat); this covers a
        # failure or Ctrl+C before the loop started.
        try:
            if actuator is not None:
                actuator.stop()
            source.release()
        finally:
            try:
                if diagnostics is not None:
                    diagnostics.close()
            finally:
                if recorder is not None:  # never raises; the car is already stopped
                    # auto: the preset the controller drove with once the theme was known
                    recorder.finish(outcome, theme_summary=detector.theme_summary(),
                                    pid_config=controller.config if controller.config is not pid_config else None)
    print_summary(stats, out_dir if logger else None, source.get_fps())
    if recorder is not None and archive:
        print(f"run archive      : {out_dir} (copied to {LIVE_DIR}; browse with: python main.py dashboard)")
    st = source.stats()
    print(f"video freshness  : stream {st['stream_fps'] or 0:.1f} fps, {int(st['skipped'] or 0)} frames skipped "
          "(the loop was busy), extra buffer delay "
          + ("n/a" if st["buffer_lag_ms"] is None else f"{st['buffer_lag_ms']:.0f} ms at the end"))
    print(f"track theme      : {detector.theme_summary()}")


def cmd_dashboard(args: argparse.Namespace) -> None:
    from src.dashboard.server import serve  # http.server only when asked for
    try:
        serve(host="0.0.0.0" if args.phone else args.host, port=args.port,
              runs_dir=Path(args.runs_dir), live_dir=Path(args.live_dir), open_browser=args.open, verbose=args.verbose)
    except OSError as exc:  # e.g. the port is taken
        raise ConnectionError(f"cannot listen on {args.host}:{args.port} ({exc}); try another --port") from exc


def cmd_calibrate(args: argparse.Namespace) -> None:
    # A factory, not a source: a video file is reopened each time it ends, so it loops.
    if args.input:
        open_source = partial(FileVideoSource, args.input)
    else:
        open_source = partial(LiveStreamVideoSource, args.url or DEFAULT_RTSP_URL)
    start = load_vision(args)
    print("Move the sliders until only the road is white in the mask. S = save, SPACE = pause, Q = quit.")
    VisionCalibrator(open_source, args.save, start).run()


def cmd_benchmark(args: argparse.Namespace) -> None:
    if args.tracks:
        scenarios = [Scenario(t, args.duration, noise=args.noise) for t in args.tracks.split(",")]
    else:
        scenarios = [Scenario(s.track, args.duration, s.noise, s.seed) for s in DEFAULT_SCENARIOS]
    print(TABLE_HEADER)
    results = run_benchmark(scenarios, load_pid(args.pid), output_dir=args.out)
    passed = sum(m.passed for m in results)
    print(f"\n{passed}/{len(results)} scenarios pass the bar (>=1 lap < 60 s, never off-track). "
          f"Saved to {args.out}/benchmark.json and .csv")


def cmd_tune(args: argparse.Namespace) -> None:
    train = [Scenario(t, args.duration) for t in args.train.split(",")]
    validate = [Scenario(t, args.duration) for t in args.validate.split(",")]
    best = tune(train, validate, trials=args.trials, seed=args.seed, base=load_pid(args.pid))
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save).write_text(json.dumps(asdict(best), indent=2), encoding="utf-8")
    print(f"saved to {args.save}  (use it with: --pid {args.save})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Autonomous FPV RC car framework (Ex4 - The Amazing Race)")
    sub = p.add_subparsers(dest="mode", required=True)

    v = sub.add_parser("video-overlay", help="run the pipeline on a recorded FPV video")
    v.add_argument("--input", help="path to a video file; without it a local page opens with an 'Upload video' button")
    v.add_argument("--out", help="output folder (default outputs/<video name>)")
    v.add_argument("--max-frames", type=int)
    v.add_argument("--video-scale", type=float, default=1.0, help="scale saved videos, e.g. 0.5")
    v.add_argument("--display", action="store_true", help="show the overlay while processing")
    v.add_argument("--pid", help="JSON file with PID settings (from 'tune')")
    v.add_argument("--vision-config", help="JSON file with detector settings (from 'calibrate')")
    v.add_argument("--track-theme", choices=THEMES,
                   help=THEME_HELP)
    v.add_argument("--live-preset", action="store_true",
                   help="replay a recorded live run (e.g. outputs/live/original.mp4) with the real car's camera "
                        "and controller settings ('live' mode) and also write diagnostics.csv; needs --out "
                        "when the default folder would be the run's own")
    v.add_argument("--diagnostics", action="store_true",
                   help="also write diagnostics.csv (lane found, offsets, timings per frame) without --live-preset")
    v.set_defaults(func=cmd_video_overlay)

    s = sub.add_parser("simulate", help="drive the simulated car")
    s.add_argument("--track", default="oval", help="board (our own track) | oval | stadium | bean | playmat | random:<seed> | file.json")
    s.add_argument("--duration", type=float, help="race length in seconds (default 60; 600 with --gui)")
    s.add_argument("--noise", type=float, default=0.0, help="0 = clean camera, 1 = noise + glare")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", help="output folder (default outputs/sim_<track>)")
    s.add_argument("--no-record", action="store_true")
    view = s.add_mutually_exclusive_group()
    view.add_argument("--display", action="store_true",
                      help="watch the race in real time (1x, 25 fps); Q or ESC quits")
    view.add_argument("--gui", action="store_true",
                      help="cockpit window: AUTO / MANUAL (W/A/D) / E-STOP, steering wheel, live throttle "
                           "range; starts in MANUAL, stopped")
    s.add_argument("--fast", action="store_true", help="with --display: play as fast as the CPU allows")
    s.add_argument("--pid")
    s.set_defaults(func=cmd_simulate)

    lv = sub.add_parser("live", help="drive the REAL car over WiFi")
    lv.add_argument("--ip", default="172.16.11.1")
    lv.add_argument("--port", type=int, default=23458)
    lv.add_argument("--url", help=f"video URL (default {DEFAULT_RTSP_URL})")
    lv.add_argument("--min-throttle", default=DEFAULT_MIN_THROTTLE, type=throttle_byte,
                    help="throttle byte for the slightest Speed > 0%%, in hex: just enough to overcome the "
                         f"motor's stiction; sharp curves (default {DEFAULT_MIN_THROTTLE:#x}; <= --max-throttle)")
    lv.add_argument("--max-throttle", default=DEFAULT_MAX_THROTTLE, type=throttle_byte,
                    help="throttle byte at Speed 100%%, in hex (0x80 = stop .. 0xFF): the straight-line speed "
                         f"(default {DEFAULT_MAX_THROTTLE:#x})")
    lv.add_argument("--steer-left-byte", default=0x40, type=any_byte,
                    help="steering byte for full lock LEFT (default 0x40, as in the starter code)")
    lv.add_argument("--steer-right-byte", default=0xC0, type=any_byte,
                    help="steering byte for full lock RIGHT (default 0xC0)")
    lv.add_argument("--steer-center-byte", default=0x80, type=any_byte,
                    help="steering trim: the byte that drives straight (default 0x80)")
    lv.add_argument("--steer-throttle-boost", default=4, type=int, choices=range(0, 33), metavar="0..32",
                    help="extra throttle bytes at full steering lock (scaled by the steering), so the car "
                         "keeps rolling through curves against the steering friction (default 4)")
    lv.add_argument("--steer-deadzone", default=0, type=any_byte,
                    help="steering deadzone compensation in bytes: any steering starts this far from the "
                         "center (use if 'half left' in --test-hardware barely turns the wheels; default 0)")
    lv.add_argument("--invert-steering", action="store_true", help="use if the car steers the wrong way")
    lv.add_argument("--test-hardware", action="store_true",
                    help="5 s self-test, wheels off the ground: left, center, right, half left/right, "
                         "gentle forward, stop. No video needed")
    lv.add_argument("--rtsp-backend", choices=RTSP_BACKENDS, default="auto",
                    help="video decoder: ffmpeg = bundled ffmpeg piping raw frames, every buffer off (lowest "
                         "latency); opencv = OpenCV capture (1 decoder thread); auto = ffmpeg, falling back "
                         "to OpenCV if it fails (default)")
    lv.add_argument("--rtsp-transport", choices=RTSP_TRANSPORTS, default="auto",
                    help="auto = FFmpeg tries UDP (lowest latency) then TCP; force one if needed")
    lv.add_argument("--dry-run", action="store_true", help="do not send UDP packets")
    view = lv.add_mutually_exclusive_group()
    view.add_argument("--headless", action="store_true", help="no video window")
    view.add_argument("--gui", action="store_true",
                      help="cockpit window: starts in MANUAL with the car stopped; AUTO / MANUAL (W/A/D) / "
                           "E-STOP, steering wheel, live throttle range (+/-)")
    lv.add_argument("--max-frames", type=int)
    lv.add_argument("--out", help="record into this folder (no archive folder; default: a new folder under "
                                  "--runs-dir, copied to outputs/live when the run ends)")
    lv.add_argument("--no-record", action="store_true")
    lv.add_argument("--runs-dir", default=str(RUNS_DIR),
                    help="run archive: each recorded run gets <runs-dir>/<date>_<time>_<theme>_<max-throttle>/ "
                         f"with run_meta.json (default {RUNS_DIR})")
    lv.add_argument("--no-archive", action="store_true",
                    help=f"record straight into {LIVE_DIR} as before, without an archive folder")
    lv.add_argument("--video-scale", type=float, default=0.5,
                    help="scale of recorded videos (smaller = less CPU while driving)")
    lv.add_argument("--pid", help="JSON with PID settings; keys it lacks keep the live defaults "
                                  "(slow, continuous throttle, progressive steering - see live_pid_config)")
    lv.add_argument("--vision-config", help="JSON file with detector settings (from 'calibrate')")
    lv.add_argument("--track-theme", choices=THEMES,
                   help=THEME_HELP)
    lv.set_defaults(func=cmd_live)

    c = sub.add_parser("calibrate", help="tune the road colours / ROI with sliders (race day)")
    c.add_argument("--input", help="video file to calibrate on (looped)")
    c.add_argument("--url", help=f"live stream to calibrate on (default {DEFAULT_RTSP_URL})")
    c.add_argument("--vision-config", help="start from this JSON instead of the defaults")
    c.add_argument("--track-theme", choices=THEMES,
                   help=THEME_HELP)
    c.add_argument("--save", default="outputs/calibrated_vision.json")
    c.set_defaults(func=cmd_calibrate)

    b = sub.add_parser("benchmark", help="race the simulator on several tracks and report metrics")
    b.add_argument("--tracks", help="comma separated, e.g. oval,bean,random:7 (default: standard set)")
    b.add_argument("--duration", type=float, default=60.0)
    b.add_argument("--noise", type=float, default=0.0)
    b.add_argument("--out", default="outputs/benchmark")
    b.add_argument("--pid")
    b.set_defaults(func=cmd_benchmark)

    d = sub.add_parser("dashboard", help="local web dashboard: archived live runs, synced videos and telemetry")
    d.add_argument("--port", type=int, default=8000)
    d.add_argument("--phone", action="store_true",
                   help="also let phones on the same Wi-Fi in, with a QR code or a six-digit code")
    d.add_argument("--host", default="127.0.0.1",
                   help="listen on this address only (default 127.0.0.1 = this computer; --phone = every network)")
    d.add_argument("--runs-dir", default=str(RUNS_DIR))
    d.add_argument("--live-dir", default=str(LIVE_DIR),
                   help="a session here that is not in the archive is shown and can be imported")
    d.add_argument("--open", action="store_true", help="open the dashboard in the default browser")
    d.add_argument("--verbose", action="store_true", help="log every HTTP request")
    d.set_defaults(func=cmd_dashboard)

    t = sub.add_parser("tune", help="random-search the controller gains in the simulator")
    t.add_argument("--train", default="oval,bean,random:1")
    t.add_argument("--validate", default="stadium,random:2,random:3")
    t.add_argument("--trials", type=int, default=15)
    t.add_argument("--duration", type=float, default=30.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--save", default="outputs/tuned_pid.json")
    t.add_argument("--pid", help="starting point")
    t.set_defaults(func=cmd_tune)
    return p


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may not be able to print non-English folder names: never crash on that.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)  # run_meta.json keeps the exact command
    try:
        args.func(args)
    except (ConnectionError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # the loop's finally-block already stopped the car and closed the files
        print("interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
