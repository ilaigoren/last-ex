"""PID steering + adaptive speed controller.

Steering
    error = near_weight * offset + far_weight * lookahead_offset   (both in [-1, 1])
    wheel = kp * error + ki * integral(error) + kd * d(error)/dt   (in Wheel %)
The far point lets the car start turning *before* the curve, the near point
keeps it centered. The wheel is then limited to +-100 % and to a maximum
change per second (smooth steering, kinder to the servo).

Speed
    Fast on straights, slower when steering hard, crawl when the lane is
    lost, and stop if it stays lost. Speed is never negative: no reverse.

Real-car extras (all OFF by default, so the simulator / benchmark behave exactly as
before; ``live_pid_config()`` below turns them on for the real car):
    glitch_filter         median of the last 3 errors: a one-frame detection glitch can
                          not kick the steering (costs one frame of lag).
    derivative_alpha      low-pass on the D term (1 = off).
    slow_error            also slow down by |error| (error at which min_speed is reached),
                          so the car brakes as soon as it drifts, not only once it steers.
    start_confirm_frames  after a stop (lane lost too long, or at start-up) the lane must be
                          seen this many frames in a row before the car drives again.
    progressive_gain      steering grows faster than linearly with the error:
                          kp * e * (1 + progressive_gain * |e|). Small errors on a straight
                          stay calm; a real bend gets full-lock authority before the car is
                          already off the lane (the real steering barely reacts to small bytes).
    curve_slow_from/full  slow down for the curve AHEAD: curve = max(|lookahead|, |lookahead - offset|)
                          (median of 3 with the glitch filter); from curve_slow_from up to
                          curve_slow_full the speed falls to min_speed, before the car steers.
    entry_coast_s         on entering a sharp curve from a fast straight (output speed >= coast_from_speed
    coast_from_speed      for coast_after_fast_s, then the slow-down ratio reaches coast_at_slow):
    coast_after_fast_s    coast (Speed 0 %) for entry_coast_s, once, to shed momentum, then drive on
    coast_at_slow         at curve speed. It re-arms only after another fast stretch: never pulses.
    speed_rise_per_s      the speed may rise at most this much per second (falls at once): the car
                          stays slow through the bend instead of speeding up at the apex.
    pulse_on_s/off_s      pulse throttle (an optional fallback; off by default AND in the live
                          preset: on the real car it let the car stall under steering load).
                          Once the slow-down ratio (steering or |error|)
    pulse_from_slow       reaches pulse_from_slow, drive pulse_on_s then coast pulse_off_s.
                          A real motor has a minimum speed (stiction), so this is the only
                          way to go slower on average - and while it coasts, the delayed
                          video catches up with where the car really is.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional

from src.interfaces.controller import Controller
from src.models.data_models import WHEEL_LIMIT, ControlCommand, DetectionResult, clamp


@dataclass
class PIDConfig:
    # Defaults found by `python main.py tune` (random search, validated on held-out tracks).
    kp: float = 135.0
    ki: float = 0.0
    kd: float = 14.0
    near_weight: float = 0.55
    far_weight: float = 0.45
    integral_limit: float = 0.5       # anti wind-up, in error*seconds
    max_wheel_rate: float = 600.0     # Wheel % per second
    max_speed: float = 85.0           # Speed % on a straight
    min_speed: float = 37.0           # Speed % at full steering lock
    lost_speed: float = 15.0          # Speed % while the lane is briefly lost
    lost_timeout_s: float = 0.6       # stop after the lane is lost for this long
    min_confidence: float = 0.25      # detections below this count as "lost"
    # Real-car extras (see the module docstring). The defaults keep them off.
    glitch_filter: bool = False
    derivative_alpha: float = 1.0
    slow_error: float = 0.0
    start_confirm_frames: int = 0
    progressive_gain: float = 0.0
    curve_slow_from: float = 0.0
    curve_slow_full: float = 0.0      # 0 = no curve-ahead slow-down
    entry_coast_s: float = 0.0        # 0 = no entry coast
    coast_from_speed: float = 75.0
    coast_after_fast_s: float = 0.3
    coast_at_slow: float = 0.6
    speed_rise_per_s: float = 0.0     # 0 = no limit
    pulse_on_s: float = 0.0
    pulse_off_s: float = 0.0          # 0 = no pulsing
    pulse_from_slow: float = 0.5
    curve_gain: float = 0.0           # Wheel % per unit of detection.curvature (0 = off)
    # Turn commit (with curve_gain): once |curvature| >= turn_commit the wheel turns at least
    # turn_commit_gain * curve_gain * curvature toward the turn (the lane-offset terms may add to
    # that but never steer against it), moving at turn_commit_rate (Wheel % per second) instead of
    # max_wheel_rate. turn_commit 0 = off.
    turn_commit: float = 0.0
    turn_commit_gain: float = 1.0
    turn_commit_rate: float = 0.0
    # |curvature| below this adds no feed-forward steering (it still slows the car): a corner
    # seen far ahead must not pull the car toward its inner border. 0 = feed-forward from 0.
    curve_feed_from: float = 0.0
    # Turn hold (with turn_commit): a committed turn stays committed for up to turn_hold_s after
    # the turn signal last reached turn_commit (the corner's sweeping border is seen only on some
    # frames of the real stream), at the strongest signal of that commit. It ends early once the
    # lane ahead no longer lies toward the turn (lookahead * direction < turn_hold_exit) or the
    # signal turns the other way (|curvature| >= curve_feed_from). 0 = off.
    turn_hold_s: float = 0.0
    turn_hold_exit: float = 0.0
    # Corner lock (0 = off): once the lane ahead leans into a turn by >= corner_lock_on (lookahead *
    # direction) on corner_lock_frames frames in a row, the wheel goes to FULL lock that way and stays
    # there until the lane ahead has come back to within corner_lock_off of straight ahead (or leans the other way by corner_lock_on: an S-bend).
    # For a track whose corners are all tighter than the car's smallest turning circle, where any
    # partial lock in a corner runs wide.
    # The lock arms only once the detector has also seen the corner: a turn signal (curvature) of at
    # least corner_lock_cue that way within the last corner_lock_memory_s (0 = no cue needed). A car
    # recovering at an angle on a straight leans the lookahead just as far, but shows no corner.
    corner_lock_on: float = 0.0
    corner_lock_off: float = 0.0
    corner_lock_frames: int = 2
    corner_lock_cue: float = 0.0
    corner_lock_memory_s: float = 0.6
    # ... or a BENT lane ahead counts as that cue too (0 = off): the lookahead leans that way by at
    # least corner_lock_bend MORE than the near offset ((lookahead - offset) * direction). A car yawed
    # on a straight shifts both points alike (bend ~0); in a corner the far point swings out alone.
    # For a hairpin whose outer border runs ACROSS the view the detector reports no turn signal.
    corner_lock_bend: float = 0.0
    # The lock's release test ("the lane ahead is back within corner_lock_off of straight") also counts
    # this share of a near offset that lies on the INSIDE of the turn (offset * direction < 0) as lane
    # still to turn (0 = off). A car that has cut to the inside sees the whole lane shifted away from
    # the turn - near point by its displacement, far point by about (far / near depth below the
    # horizon) of it - which hides the heading it still has to make. Only the inside counts: the lock
    # is never released sooner than without it, and arming is unchanged.
    corner_lock_inside: float = 0.0
    # Clean lock exit (False = off): when the corner lock lets go, the turn it held is over. The turn
    # hold ends with it and cannot re-arm for that turn until its signal has fallen below turn_commit
    # (it often lingers a few frames: the detector's own hairpin hold) - a signal still >= turn_commit
    # commits on its own frame only - and the wheel unwinds from lock at turn_commit_rate (as fast as
    # it went in) instead of max_wheel_rate. A lock that lets go for a frame mid-corner and re-arms
    # is not affected beyond that: raw commits keep acting.
    # Without it a released lock kept ~0.2 s of full lock (turn hold + 600 %/s unwind): the car
    # over-rotated out of 90-degree corners onto the inner border of the next straight.
    corner_lock_clean_exit: bool = False
    # Minimum lock (0 = off): a fresh, confirmed lock is not released as "straight again" before the
    # wheel has been at full lock that way for corner_lock_min_s (a commit before the lock counts). At full lock the car yaws ~2 rad/s at any speed (its turning
    # radius did not change with speed), so no corner is through in about half a second; an earlier
    # release is the far point dipping for a few frames mid-hairpin (the outer border runs across the
    # view), and the wheel went back to center until the lock re-armed 4-9 frames later - or never.
    # Fresh: no lock that way let go within the last 0.5 s (a re-arm at a corner's end is not
    # held); confirmed: it has held for corner_lock_frames + 1 frames (a lock that drops after a frame
    # or two was a false one, e.g. armed by a one-frame jump of the trace). An S-bend (the lane ahead
    # leaning the other way, armed) still releases at once.
    corner_lock_min_s: float = 0.0
    # Early release (0 = off; needs setup_dir): the minimum lock of a turn AWAY from setup_dir (pink: a
    # left) ends at once when the lane ahead points this far to the other side (lookahead * direction <=
    # -corner_lock_cross_release): the turn is done, holding on only over-rotates the car. Not toward
    # setup_dir: in those hairpins the far point swings across for a few frames and comes back.
    corner_lock_cross_release: float = 0.0
    # Hairpin hold (0 = off; needs setup_dir and the turn slow-down): the minimum lock goes on up to
    # corner_lock_hairpin_s for a lock toward setup_dir while the car is on its inside (near offset *
    # direction <= -corner_lock_hairpin_inside). Part-way round a hairpin the far point dips for a few
    # frames (lines run across the view); turning slower (turn_throttle_cut) the car gets there after
    # corner_lock_min_s, and the lock let go there. A 90-degree corner the car leaves on its inside ends
    # later than corner_lock_hairpin_s when slowed down, but not always at full speed: off without the cut.
    corner_lock_hairpin_s: float = 0.0
    corner_lock_hairpin_inside: float = 0.3
    # Outside hold (0 = off; needs setup_dir): the minimum lock of a turn AWAY from setup_dir (pink: a left)
    # goes on up to corner_lock_outside_s at full lock while the lane is still far to that side (near
    # offset * direction >= corner_lock_outside): the car ran wide and the turn is not finished, although
    # the far point is already within corner_lock_off. corner_lock_cross_release still ends it at once.
    corner_lock_outside_s: float = 0.0
    corner_lock_outside: float = 0.5
    # Second-turn arming (0 = off; needs setup_dir): for a turn AWAY from setup_dir (pink: a left) that follows
    # another one, the arming test counts this share of an inside near offset as lean, like
    # corner_lock_inside does for the release: a car that left the first turn on the inside of the second
    # sees the far point shifted away from it, and the lock came late. Only from corner_lock_arm_from_s
    # after any lock that way let go, until corner_lock_arm_to_s after one that was a real turn (held
    # >= corner_lock_min_s), and only while the far point itself leans that way (>= corner_lock_cue).
    # A lock that starts there with the car on the inside is a new turn (fresh) even within 0.5 s of the last
    # release, so the minimum lock and the outside hold apply to it.
    corner_lock_arm_inside: float = 0.0
    corner_lock_arm_from_s: float = 0.3
    corner_lock_arm_to_s: float = 1.2
    # ... and in that window the lean (inside offset counted) needs to reach only this level (0 = off:
    # corner_lock_on), so the second turn starts before the first has carried the car past its line.
    corner_lock_arm_level: float = 0.0
    # Such a second turn is held until the car is back near the line: while the near offset is >= this far
    # to the side it turns to, up to corner_lock_second_s at full lock, also past corner_lock_cross_release
    # (0 = off: corner_lock_outside and the crossing decide, as for any other turn).
    corner_lock_second_inside: float = 0.0
    corner_lock_second_s: float = 1.0
    # A lock toward setup_dir does not end on a sighting less sure than this (detection confidence, 0 = off),
    # for up to corner_lock_sure_s at full lock: half-way round a hairpin the lane's lines are out of view and
    # what is "found" may be a mark beside the lane. A lane that is not found at all still stops the car.
    corner_lock_sure: float = 0.0
    corner_lock_sure_s: float = 2.0
    # Turn-signal plausibility (0 = off): no feed-forward, commit or hold toward a turn while the lane
    # itself lies the OTHER way - its near or far point at least turn_veto_side off-center on the other
    # side, or the lane ahead bending the other way ((lookahead - offset) * dir <= -turn_veto_bend) with
    # its far point on that side (by at least a third of turn_veto_bend). A false corner then cannot
    # override the offset terms at full lock; the corner lock (armed by the lane itself) is unaffected.
    # The slow-down still sees the signal.
    turn_veto_side: float = 0.0
    turn_veto_bend: float = 0.0
    # Outside setup (setup_dir 0 = off): for a track whose hairpins all turn one way (setup_dir +1 right,
    # -1 left). Once a corner lock that way has let go, the car keeps to the OUTSIDE of such turns on the
    # straight after it instead of re-centering: the lane-following error is offset by setup_bias. The
    # offset starts once the car is no farther out than that, pauses while it is more than twice that
    # far out (a car that ran wide steers back in as before) and ramps in over setup_ramp_s each time it
    # starts (a lock that lets go for a few frames mid-corner barely feels it). On a straight the car
    # settles about 1.5 x setup_bias off-center (near offset: with the live camera the far point moves a
    # third as much as the near one). It ends when the next lock arms, either way, and on a lane-loss
    # stop. A car whose full-lock circle is wider than a 180-degree hairpin leaves it two turning radii
    # from where it turned in, so lane width taken on the outside before the turn is room at the exit.
    # The D term ignores the offset (no kick when it starts).
    setup_dir: int = 0
    setup_bias: float = 0.0
    setup_ramp_s: float = 0.5
    # Turn slow-down (0 = off): while a corner lock is held, take this many bytes off the real car's
    # steering throttle boost (RCConfig.steer_throttle_boost, scaled by |wheel|: +4 at full lock by
    # default), so the car turns slower than with the full boost; the full mapping is back on the frame
    # the lock lets go (the straight). Only boost bytes are taken: a turn never gets less throttle than
    # a straight at the same Speed %. A car that crawls or stops at the lower byte gets the full boost
    # back once a corner has been locked for turn_throttle_cut_max_s (0 = no limit); a re-arm within
    # 0.5 s of a release (a dip mid-corner) goes on with that corner's clock.
    turn_throttle_cut: int = 0
    turn_throttle_cut_max_s: float = 3.0
    # Integral anti-windup (0 = off): integrate only while |error| <= integral_zone (a straight, the
    # car near the line) and not in a corner lock; outside it the integral decays toward zero with the
    # time constant integral_bleed_s (0 = it is just held).
    integral_zone: float = 0.0
    integral_bleed_s: float = 0.0
    # Largest D-term contribution in Wheel % (0 = no limit): an offset that jumps (the trace moved to
    # another line for a frame) must not kick the wheel across its range in one frame.
    derivative_limit: float = 0.0


class PIDController(Controller):
    """Classic PID on the lane-center error with a speed schedule."""

    def __init__(self, config: Optional[PIDConfig] = None) -> None:
        self.config = config or PIDConfig()
        self.reset()

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error: Optional[float] = None
        self._wheel = 0.0
        self._lost_time = 0.0
        self._errors: Deque[float] = deque(maxlen=3)
        self._derivative = 0.0
        self._found_streak = 0
        self._pulse_time = 0.0
        self._parked = self.config.start_confirm_frames > 0  # wait for a steady lane first
        self._curves: Deque[float] = deque(maxlen=3)
        self._speed = 0.0       # last speed sent (rise limit, entry coast)
        self._fast_time = 0.0   # how long the car has been driving at >= coast_from_speed
        self._coast_left = 0.0  # seconds of entry coast still to go
        self._hold_left = 0.0   # turn hold: seconds left, direction (+1 right), held signal
        self._hold_dir = 0
        self._hold_level = 0.0
        self._lock_dir = 0      # corner lock: direction held (+1 right), frames the lead has lasted
        self._lead_dir = 0
        self._lead_frames = 0
        self._cue_age = {1: float("inf"), -1: float("inf")}  # seconds since a corner was seen each way
        self._spent_dir = 0     # clean lock exit: the turn just released (+1 right), until its signal falls
        self._unwind_dir = 0    # ... and the side the wheel is unwinding from
        self._lock_fresh = False  # minimum lock: a fresh lock, frames it has lasted, and how long
        self._lock_frames = 0     # the wheel has been at full lock that way (commit included)
        self._full_dir = 0
        self._full_time = 0.0
        self._release_age = {1: float("inf"), -1: float("inf")}  # seconds since a lock that way let go
        self._turn_age = {1: float("inf"), -1: float("inf")}  # ... since one that was a real turn did
        self._lock_time = 0.0  # seconds the current corner lock has been held
        self._lock_second = False  # it is the second of two turns away from setup_dir (_second_turn)
        self._sure = True      # this frame's detection is sure enough to end a lock (corner_lock_sure)
        self._setup_armed = False  # outside setup: waiting for the car to be back in from the outside,
        self._setup_age: Optional[float] = None  # then seconds since it started (None = not started)
        self._turn_time = 0.0  # turn slow-down: seconds the current corner has been locked

    def compute_controls(self, detection: DetectionResult, dt: float) -> ControlCommand:
        cfg = self.config
        dt = max(float(dt), 1e-3)

        if not detection.found or detection.confidence < cfg.min_confidence:
            # Keep the last steering (the lane probably went out of view on the
            # side we were already turning to) and slow down; stop if it lasts.
            self._lost_time += dt
            # Forget the old error: when the lane comes back the D term must not
            # compare it with a stale value (that would kick the steering).
            self._prev_error = None
            self._integral *= 0.9
            self._errors.clear()
            self._derivative = 0.0
            self._found_streak = 0
            self._curves.clear()
            self._coast_left = 0.0  # the bridging crawl is slow already
            self._hold_left = max(0.0, self._hold_left - dt)  # the held wheel is kept below anyway
            self._lead_dir = self._lead_frames = 0  # a corner lock stays (the wheel is kept anyway)
            for d in self._cue_age:
                self._cue_age[d] += dt
            speed = cfg.lost_speed if self._lost_time < cfg.lost_timeout_s else 0.0
            if speed <= 0.0:
                # Lost long enough to stop: the corner it was in is over (off the sheet, or picked up
                # and put back). A lock kept to here held full lock on the straight it restarted on.
                self._lock_dir = 0
                self._setup_armed, self._setup_age = False, None  # ... and it may be put back anywhere
                self._turn_age = {1: float("inf"), -1: float("inf")}
            if cfg.start_confirm_frames > 0 and (speed <= 0.0 or self._parked):
                self._parked = True
                speed = 0.0  # a parked car does not creep off on a lane it saw for one frame
            return ControlCommand(wheel=self._wheel, speed=self._track_speed(speed, dt),
                                  throttle_cut=self._throttle_cut(dt))
        self._lost_time = 0.0
        self._found_streak += 1

        self._sure = detection.confidence >= cfg.corner_lock_sure
        lock = self._corner_lock(detection.lookahead_offset, detection.curvature, dt, detection.offset)
        lane_error = cfg.near_weight * detection.offset + cfg.far_weight * detection.lookahead_offset
        if cfg.glitch_filter:
            self._errors.append(lane_error)
            if len(self._errors) == 3:
                lane_error = sorted(self._errors)[1]
        error = lane_error - self._setup_offset(lane_error, dt)  # 0 unless the outside setup is on
        if cfg.integral_zone > 0.0 and (abs(error) > cfg.integral_zone or lock):
            # A corner (or the car far off the line): the integral is for a steady pull on a
            # straight, and winding it up here would steer the next straight - and the next corner,
            # often the other way - toward the inside of this one.
            if cfg.integral_bleed_s > 0.0:
                self._integral *= max(0.0, 1.0 - dt / cfg.integral_bleed_s)
        else:
            self._integral = clamp(self._integral + error * dt, -cfg.integral_limit, cfg.integral_limit)
        derivative = 0.0 if self._prev_error is None else (lane_error - self._prev_error) / dt
        self._prev_error = lane_error
        if cfg.derivative_alpha < 1.0:
            derivative = self._derivative = (cfg.derivative_alpha * derivative
                                             + (1.0 - cfg.derivative_alpha) * self._derivative)
        d_term = cfg.kd * derivative
        if cfg.derivative_limit > 0.0:
            d_term = clamp(d_term, -cfg.derivative_limit, cfg.derivative_limit)

        p_term = cfg.kp * error
        if cfg.progressive_gain > 0.0:
            p_term *= 1.0 + cfg.progressive_gain * abs(error)
        target = p_term + cfg.ki * self._integral + d_term
        if self._spent_dir and detection.curvature * self._spent_dir < cfg.turn_commit:
            self._spent_dir = 0  # the released turn's signal has fallen: the next corner may commit
        curvature = self._steer_curvature(self._held_curvature(detection, dt), detection)
        committed = (cfg.curve_gain > 0.0 and cfg.turn_commit > 0.0
                     and abs(curvature) >= cfg.turn_commit)
        if cfg.curve_gain > 0.0 and abs(curvature) >= cfg.curve_feed_from:
            # Feed-forward for a sharp turn the detector sees coming (a border running sideways):
            # the offsets alone say "stay on the line" until the car is already in the corner.
            feed = cfg.curve_gain * curvature
            target += feed
            if committed:
                # A confirmed corner: steer into it decisively. Turning in early puts the car on the
                # inside of the straight for a moment, and the offset terms would steer back out.
                floor = cfg.turn_commit_gain * feed
                target = max(target, floor) if feed > 0.0 else min(target, floor)
        if lock:
            target = lock * WHEEL_LIMIT  # in a corner: full lock, no partial-lock arc that runs wide
        target = clamp(target, -WHEEL_LIMIT, WHEEL_LIMIT)
        if self._unwind_dir and (lock or self._wheel * self._unwind_dir <= target * self._unwind_dir):
            self._unwind_dir = 0  # back at the target (or locked again): normal rate
        fast = (committed or lock or self._unwind_dir) and cfg.turn_commit_rate > 0.0
        rate = cfg.turn_commit_rate if fast else cfg.max_wheel_rate
        max_step = rate * dt
        self._wheel = clamp(target, self._wheel - max_step, self._wheel + max_step)

        slow = abs(self._wheel) / WHEEL_LIMIT
        if cfg.slow_error > 0.0:
            slow = max(slow, min(1.0, abs(error) / cfg.slow_error))
        if cfg.curve_slow_full > cfg.curve_slow_from:
            # The lane ahead bends (far point off-center, or pointing away from the near one):
            # slow down now, not once the car already steers hard.
            curve = max(abs(detection.lookahead_offset), abs(detection.lookahead_offset - detection.offset),
                        abs(curvature), abs(detection.curvature))
            if cfg.glitch_filter:
                self._curves.append(curve)
                if len(self._curves) == 3:
                    curve = sorted(self._curves)[1]
            slow = max(slow, clamp((curve - cfg.curve_slow_from) / (cfg.curve_slow_full - cfg.curve_slow_from),
                                   0.0, 1.0))
        speed = cfg.max_speed - (cfg.max_speed - cfg.min_speed) * slow
        if cfg.entry_coast_s > 0.0:
            if self._coast_left > 1e-6:
                self._coast_left -= dt
                speed = 0.0
            elif self._fast_time >= cfg.coast_after_fast_s and slow >= cfg.coast_at_slow:
                self._coast_left = cfg.entry_coast_s - dt  # this frame is the first of the coast
                speed = 0.0
        if cfg.pulse_off_s > 0.0 and slow >= cfg.pulse_from_slow:
            # Start each pulse train with the "on" phase, then alternate on / off.
            phase = self._pulse_time % (cfg.pulse_on_s + cfg.pulse_off_s)
            self._pulse_time += dt
            if phase >= cfg.pulse_on_s:
                speed = 0.0
        else:
            self._pulse_time = 0.0
        if cfg.speed_rise_per_s > 0.0 and speed > self._speed:
            speed = min(speed, max(self._speed, cfg.min_speed) + cfg.speed_rise_per_s * dt)
        if self._parked:
            if self._found_streak < cfg.start_confirm_frames:
                speed = 0.0  # steer already, but only drive once the lane is steady
            else:
                self._parked = False
        return ControlCommand(wheel=self._wheel, speed=self._track_speed(speed, dt),
                              throttle_cut=self._throttle_cut(dt))

    def _throttle_cut(self, dt: float) -> int:
        """Bytes off the steering throttle boost for the turn slow-down (``turn_throttle_cut``):
        while a corner lock is held, until that corner has been locked turn_throttle_cut_max_s."""
        cfg = self.config
        if cfg.turn_throttle_cut <= 0 or not self._lock_dir:
            return 0
        self._turn_time += dt
        if 0.0 < cfg.turn_throttle_cut_max_s < self._turn_time:
            return 0  # crawling or stopped at the lower byte: the full boost again
        return cfg.turn_throttle_cut

    def _setup_offset(self, lane_error: float, dt: float) -> float:
        """The error offset of the outside setup (``setup_dir``): 0 while it is off, else ramping up
        to setup_dir * setup_bias, so the car aims for the outside of the next setup_dir turn."""
        cfg = self.config
        out = lane_error * cfg.setup_dir  # how far out the car is (error toward the setup_dir side)
        if self._setup_age is not None and out > 2.0 * cfg.setup_bias:
            self._setup_armed, self._setup_age = True, None  # it ran wide again: steer back in as before
        elif self._setup_armed and out <= cfg.setup_bias:
            self._setup_armed, self._setup_age = False, 0.0  # back in from the outside: start
        if self._setup_age is None:
            return 0.0
        self._setup_age += dt
        ramp = 1.0 if cfg.setup_ramp_s <= 0.0 else min(1.0, self._setup_age / cfg.setup_ramp_s)
        return cfg.setup_dir * cfg.setup_bias * ramp

    def _held_curvature(self, detection: DetectionResult, dt: float) -> float:
        """The turn signal to steer by: the detector's, or a committed turn held through the
        frames on which the corner's border is not seen (``turn_hold_s``)."""
        cfg = self.config
        curvature = detection.curvature
        if cfg.turn_hold_s <= 0.0 or cfg.turn_commit <= 0.0:
            return curvature
        direction = 1 if curvature > 0.0 else -1
        if abs(curvature) >= cfg.turn_commit:
            if cfg.corner_lock_clean_exit and direction == self._spent_dir:
                return curvature  # the lock just finished this turn: commit this frame, hold no longer
            if direction != self._hold_dir or self._hold_left <= 0.0:
                self._hold_level = 0.0
            self._hold_dir = direction
            self._hold_level = max(self._hold_level, abs(curvature))
            self._hold_left = cfg.turn_hold_s
            return curvature
        if self._hold_left <= 0.0:
            return curvature
        self._hold_left -= dt
        opposite = curvature * self._hold_dir < 0.0 and abs(curvature) >= cfg.curve_feed_from
        if opposite or detection.lookahead_offset * self._hold_dir < cfg.turn_hold_exit:
            self._hold_left = 0.0  # the lane ahead is straight again (or turns the other way)
            return curvature
        return self._hold_dir * self._hold_level

    def _steer_curvature(self, curvature: float, detection: DetectionResult) -> float:
        """The turn signal the feed-forward / commit may act on: 0 for a turn that the lane itself
        contradicts (``turn_veto_side`` / ``turn_veto_bend``). A vetoed turn's hold ends too, so it
        cannot come back from the hold on the next frame."""
        cfg = self.config
        if curvature == 0.0:
            return curvature
        d = 1 if curvature > 0.0 else -1
        off, ahead = detection.offset * d, detection.lookahead_offset * d
        vetoed = ((cfg.turn_veto_side > 0.0 and min(off, ahead) <= -cfg.turn_veto_side)
                  or (cfg.turn_veto_bend > 0.0 and ahead <= -cfg.turn_veto_bend / 3.0
                      and ahead - off <= -cfg.turn_veto_bend))
        if not vetoed:
            return curvature
        if self._hold_dir == d:
            self._hold_left = 0.0
        return 0.0

    def _corner_lock(self, lookahead: float, curvature: float, dt: float, offset: float = 0.0) -> int:
        """Direction of the corner lock (+1 right, -1 left, 0 none) - see ``corner_lock_on``."""
        cfg = self.config
        if cfg.corner_lock_on <= 0.0:
            return 0
        for d in (1, -1):
            seen = cfg.corner_lock_cue <= 0.0 or curvature * d >= cfg.corner_lock_cue
            if cfg.corner_lock_bend > 0.0 and (lookahead - offset) * d >= cfg.corner_lock_bend:
                seen = True
            self._cue_age[d] = 0.0 if seen else self._cue_age[d] + dt
        for k in self._release_age:
            self._release_age[k] += dt
            self._turn_age[k] += dt
        lean = self._arming_lean(lookahead, offset)
        lead = (1 if lean > 0.0 else -1) if abs(lean) >= cfg.corner_lock_on else 0
        self._lead_frames = self._lead_frames + 1 if lead and lead == self._lead_dir else int(lead != 0)
        self._lead_dir = lead
        armed = (self._lead_frames >= max(1, cfg.corner_lock_frames)
                 and self._cue_age[lead] <= cfg.corner_lock_memory_s)
        d = self._lock_dir
        ahead = lookahead * d + cfg.corner_lock_inside * max(0.0, -offset * d)  # lane still to turn
        self._lock_time += dt
        full = (1 if self._wheel > 0.0 else -1) if abs(self._wheel) >= 0.98 * WHEEL_LIMIT else 0
        self._full_time = self._full_time + dt if full and full == self._full_dir else 0.0
        self._full_dir = full
        self._lock_frames += 1
        # a lock's first frames may still be a false corner: not guarded, unless it armed on the lower
        # corner_lock_arm_level, below corner_lock_off, where it would let go again at once
        settled = (self._lock_frames > max(1, cfg.corner_lock_frames)
                   or (self._lock_second and cfg.corner_lock_arm_level > 0.0))
        guarded = (d and self._lock_fresh and settled
                   and (self._full_time < cfg.corner_lock_min_s or self._hairpin_hold(d, offset)
                        or self._outside_hold(d, offset))
                   and not self._crossed(d, lookahead, offset))
        if d and d == cfg.setup_dir and not self._sure and self._full_time < cfg.corner_lock_sure_s:
            guarded, armed = True, False  # a doubtful sighting neither ends the corner nor starts another
        if d and ((ahead < cfg.corner_lock_off and not guarded) or (armed and lead == -d)):
            self._release_age[d] = 0.0
            if self._lock_time >= cfg.corner_lock_min_s:
                self._turn_age[d] = 0.0
            self._lock_dir = 0  # the lane ahead is straight again (or bends the other way)
            if cfg.setup_dir and d == cfg.setup_dir:
                self._setup_armed = True  # a setup_dir turn is done: keep to its outside for the next one
            if cfg.corner_lock_clean_exit:
                self._spent_dir = self._unwind_dir = d
                if self._hold_dir == d:
                    self._hold_left = 0.0
        if not self._lock_dir and armed:
            self._lock_dir = lead
            self._setup_armed, self._setup_age = False, None  # the next corner: the lock steers now
            # a re-arm at a corner's end is not fresh, the second of two turns is
            self._lock_second = self._second_turn(lead, offset)
            self._lock_fresh = self._release_age[lead] >= 0.5 or self._lock_second
            if self._lock_fresh:
                self._turn_time = 0.0  # a new corner: the turn slow-down's clock starts again
            self._lock_frames = 0
            self._lock_time = 0.0
            if lead == self._spent_dir:
                self._spent_dir = 0  # the lane leans in again: a new lock, so a new commit may follow
        return self._lock_dir

    def _arming_lean(self, lookahead: float, offset: float) -> float:
        """The far point as the arming test sees it: the lookahead, plus the share of an inside near
        offset in the second of two turns away from setup_dir (``corner_lock_arm_inside``)."""
        cfg = self.config
        d = -cfg.setup_dir
        if self._lock_dir or lookahead * d < cfg.corner_lock_cue or not self._second_turn(d, offset):
            return lookahead
        lean = lookahead - cfg.corner_lock_arm_inside * offset
        if 0.0 < cfg.corner_lock_arm_level <= lean * d:
            return d * max(lean * d, cfg.corner_lock_on)
        return lean

    def _second_turn(self, d: int, offset: float) -> bool:
        """Whether a turn ``d`` starting now is the second of two away from setup_dir: in the window after a
        real one (``corner_lock_arm_*``), the car on its inside."""
        cfg = self.config
        return (cfg.corner_lock_arm_inside > 0.0 and cfg.setup_dir != 0 and d == -cfg.setup_dir
                and self._release_age[d] >= cfg.corner_lock_arm_from_s
                and self._turn_age[d] <= cfg.corner_lock_arm_to_s and offset * d < 0.0)

    def _crossed(self, d: int, lookahead: float, offset: float) -> bool:
        """The minimum lock's early end (``corner_lock_cross_release``): in a turn away from setup_dir
        the lane ahead already points to the other side."""
        cfg = self.config
        if self._lock_second and 0.0 < cfg.corner_lock_second_inside <= offset * d:
            return False  # the car itself is still inside the next corner
        return (cfg.corner_lock_cross_release > 0.0 and cfg.setup_dir != 0 and d == -cfg.setup_dir
                and lookahead * d <= -cfg.corner_lock_cross_release)

    def _hairpin_hold(self, d: int, offset: float) -> bool:
        """The minimum lock's extension (``corner_lock_hairpin_s``): a lock toward setup_dir, not yet
        corner_lock_hairpin_s at full lock, the car on its inside, the turn slow-down on."""
        cfg = self.config
        return (cfg.corner_lock_hairpin_s > 0.0 and cfg.turn_throttle_cut > 0 and d == cfg.setup_dir
                and self._full_time < cfg.corner_lock_hairpin_s
                and offset * d <= -cfg.corner_lock_hairpin_inside)

    def _outside_hold(self, d: int, offset: float) -> bool:
        """The minimum lock's extension (``corner_lock_outside_s``): a lock away from setup_dir, not yet
        corner_lock_outside_s at full lock, the lane still far to the side the car turns to."""
        cfg = self.config
        if self._lock_second and cfg.corner_lock_second_inside > 0.0:
            return self._full_time < cfg.corner_lock_second_s and offset * d >= cfg.corner_lock_second_inside
        return (cfg.corner_lock_outside_s > 0.0 and cfg.setup_dir != 0 and d == -cfg.setup_dir
                and self._full_time < cfg.corner_lock_outside_s
                and offset * d >= cfg.corner_lock_outside)

    def _track_speed(self, speed: float, dt: float) -> float:
        """Remember the speed sent (rise limit) and how long the car has been fast (entry coast)."""
        self._speed = speed
        self._fast_time = self._fast_time + dt if speed >= self.config.coast_from_speed else 0.0
        return speed


class ThemePresetController(Controller):
    """A PIDController whose settings follow a track theme that is only known while driving: the
    detector's ``auto`` theme, which settles on dark or light from what the camera sees. Each frame
    it uses ``presets[theme_of()]`` (a theme without a preset keeps the current settings), so with
    auto the car drives a white sheet exactly like ``--track-theme light`` once the detector reads
    it as one. The state (integral, wheel, corner lock) carries over a switch: auto switches while it
    votes, and until a theme finds a lane the car is parked (start confirm) anyway."""

    def __init__(self, theme_of: Callable[[], str], presets: Dict[str, PIDConfig],
                 initial: Optional[str] = None) -> None:
        if not presets:
            raise ValueError("ThemePresetController needs at least one preset")
        self.theme_of = theme_of
        self.presets = dict(presets)
        self.theme = initial if initial in self.presets else next(iter(self.presets))
        self.pid = PIDController(self.presets[self.theme])

    @property
    def config(self) -> PIDConfig:
        return self.pid.config

    def compute_controls(self, detection: DetectionResult, dt: float) -> ControlCommand:
        theme = self.theme_of()
        if theme != self.theme and theme in self.presets:
            self.theme = theme
            self.pid.config = self.presets[theme]
        return self.pid.compute_controls(detection, dt)

    def reset(self) -> None:
        self.pid.reset()


def live_pid_config() -> PIDConfig:
    """Controller settings for the REAL car (``live`` mode); the simulator keeps ``PIDConfig()``.

    Why they differ (measured on the real runs, outputs/live, Dec 2026): the car reacts to a
    steering command later than the simulator (stream + WiFi + car dynamics), the motor has a
    minimum speed (stiction), the steering barely bites until near full lock, and the car pulls
    to one side at "straight". The simulator defaults (kp 135, kd 14, 85 % speed, tuned with zero
    delay) then oscillate and leave the track.

    Speed spans the throttle range: 100 % on a straight = ``--max-throttle``; a sharp curve drops
    to a quarter of the range above ``--min-throttle`` (0x95 by default) and the steering boost then
    adds +4 bytes at full lock (0x99, as on the third run). It slows for the curve ahead (far
    point off-center or bending away from the near one) on the first frame the curve is seen and
    speeds back up over ~0.7 s.

    Fourth run (round-4 preset, outputs/live): cornering got WORSE than the third run. The car
    steered by the far point (0.63), so when it ran wide (offset -0.69, far point +0.20) the error
    shrank to -0.1 and the wheel went back toward center; the 0x80 entry coast and the +2 boost gave
    0x94-0x96 at full lock, where the steering load nearly stalls the motor (third run: even 0x99
    at full lock moved the car ~3x slower than 0x98 on a straight). The fix keeps the third run's
    steering strength (kp 58, near and far weighted equally), drops the coast, floors curve
    throttle at 0x95 and restores the third run's +4 boost, so full lock gets 0x99 again (+6 went
    off the track more often in the checker whenever the real steering load is lower than modelled).

    Fifth run (low-latency pipeline, light track, outputs/live): straights improved but the car
    never turned into the 90-degree corners: the far point was a straight line fit through the
    dashes, so a corner only showed once the car was in it, and the car (riding right of the
    dashes) kept steering left at 80-90 % speed. The light-track corridor tracker now reports a
    turn signal (``curvature``, a lane border running sideways ahead, stronger the nearer it is);
    ``curve_gain`` 100 turns that into feed-forward steering (full lock at curvature >= ~0.9) on
    top of the TRUE offset / lookahead error, and it also triggers the curve slow-down. Replayed
    on that run's video the commanded wheel now reaches 90-100 % right in three of the four
    corners (79 % in the one the car entered 0.9 lane-widths wide) within 1-5 frames of the bend
    first being seen, instead of steering left; on the straights between them the turn signal
    stays at zero, so they are unchanged. Off by default (``PIDConfig``): the simulator and the
    dark track never report a curvature.

    Sixth run (light track, outputs/live + a top-down video, Dec 2026): mid-straight the car dived
    LEFT off the sheet, and on the next attempt it drifted toward the outer border and then ran wide
    out of the 90-degree right corner. Both came from a false "turn left" signal (the detector took
    the paper's own edge for a corner, now fixed in corridor_tracker.py) that this feed-forward
    obeyed at full strength. The real corner's turn signal now rises ~0.3 s earlier (its outer
    border bending across the lane); but the video froze for 0.38 s just before it, and in the
    burst of frames that followed (10 ms apart) the wheel could move only ~6 % a frame at 600 %/s.
    Now a turn signal >= ``turn_commit`` (0.4: confirmed over two frames - a single stray frame
    stays <= 0.16 after the detector's filter) commits the turn: the wheel turns at least 1.6 x the
    feed-forward (full lock from a signal of 0.63; the signal grows as the corner nears), the
    lane-offset terms cannot steer against it, and the wheel may move at 2000 %/s (full lock in
    ~0.05 s). Throttle is unchanged (0x98 on the straight, 0x99 at full lock): a 0x80 entry coast
    would shed speed before the arc, but the fourth run stalled with one; on this small sheet try
    a lower --max-throttle (0x97) first.

    Seventh run (light track, --max-throttle 0x97, two top-down clips, Dec 2026): the first 90-degree
    corner worked, but the car rode toward the inner border on the short straights before the next
    corners and turned in at full lock 2-3 car lengths early, across that border. A corner set a
    turn signal >= 0.35 as soon as it came into view - its feed-forward (35+ % of lock) pulled the
    car to the inside all along the straight - and committed full lock with its inner apex 1.6-2
    lane widths ahead while the inner border still ran on beside the car; the commit floor then
    overrode the offset terms. The detector's live preset (main.LIVE_CAMERA) now holds such a turn
    at 0.35 until the apex is near (about 2.8 camera heights ahead), and ``curve_feed_from`` = the
    commit threshold keeps a signal below it from steering at all: it only slows the car, and the
    offset terms keep the car in its lane until the corner commits. The offset gain is unchanged:
    a stronger near term (x1.3-1.8) centered better at 160 ms of delay but left the track 45-66
    times at 240 ms in the real-car check.

    Eighth run (outputs/live, top-down video_1): the first clean 90-degree corner, but the two
    hairpins and the other right 90 ran wide. In those corners the turn signal reached the commit on
    1-3 frames only (the corner's sweeping border shows on about one frame in three of the stream),
    so full lock lasted ~0.1 s, shorter than the delay, and between sightings the offset terms
    steered straight or even left (the car rode on the inner side of the lane: at "straight" it
    pulls right, and left commands up to ~16 bytes did not move it); in the corner it made, the
    signal held for 9 frames in a row. ``turn_hold_s`` keeps such a commit through the gaps; it is
    OFF here: in a closed-loop model of this track (scratch tooling) a longer commit cut the inner
    corner more often, so it is left for an A/B on the car (``--pid`` JSON, e.g.
    {"turn_hold_s": 0.2, "turn_hold_exit": 0.15}) with diagnostics.csv now logging the signal.

    Tenth run (pink track): ``main.PINK_LIVE_PID`` adds the corner lock, integral anti-windup and
    D-term cap on top of this preset for ``--track-theme pink`` (see the comment there). The proven,
    layout-independent part of it (``main.SHEET_LIVE_PID``) is also the white-sheet preset
    (``main.LIGHT_LIVE_PID``: ``--track-theme light``, and ``auto`` once it reads a white sheet).

    Second run: the pulse throttle of the first preset made the car crawl and stall under steering
    load, so the car drives continuously in curves, steers progressively harder in bends, and rides
    out dropouts of up to 0.4 s at a crawl.

    Gains from a random search in the simulator wrapped with 0.2-0.36 s of command delay, a
    +-10 % steering pull, a 20 % steering deadband and the real throttle bytes
    (``src/engine/real_car_check.py``, with ``steering_load=9`` since the fourth run) on oval,
    playmat, bean and stadium at 0.16-0.36 s of delay.
    """
    return PIDConfig(
        kp=58.0, ki=29.0, kd=25.0,        # third run's P (progressive below), I cancels the pull, damped D
        near_weight=0.5, far_weight=0.5,  # far point = earlier turn-in, near point = still corrects when wide
        curve_gain=100.0,                 # turn feed-forward from the light-track corridor (fifth run)
        turn_commit=0.4, turn_commit_gain=1.6,     # confirmed corner: >= 1.6 x feed-forward (lock from 0.63),
        turn_commit_rate=2000.0,                   # no offset fight, wheel to lock in ~0.05 s (sixth run)
        curve_feed_from=0.4,              # a corner still far ahead only slows the car (seventh run)
        max_wheel_rate=600.0,
        progressive_gain=0.7,             # small errors calm, a real bend reaches full lock sooner
        max_speed=100.0, min_speed=25.0,  # 100 % -> --max-throttle, sharp curve -> 1/4 above --min-throttle
        slow_error=1.2,                   # brake only when the car is well off the center line
        curve_slow_from=0.25, curve_slow_full=0.6,  # slow for the curve ahead (straights stay < 0.25)
        entry_coast_s=0.0,                # no 0x80 coast: it cost the momentum the car needs at full lock
        speed_rise_per_s=150.0,           # back to full speed over ~0.7 s after a curve
        glitch_filter=True, derivative_alpha=0.7,
        lost_speed=1.0, lost_timeout_s=0.4,  # lane lost: hold the steering at a crawl, stop at 0.4 s
        start_confirm_frames=3,           # after a stop: drive only once 3 frames in a row see the lane
    )
