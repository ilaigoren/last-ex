"""Cockpit state for the ``--gui`` window: driving mode, manual driving, live throttle range.

No tkinter here. The window (``cockpit_gui.py``) only forwards key / mouse events and draws
``snapshot()``; everything that decides what the car does lives in this class, so all of it
is tested headless.

Modes
    MANUAL  the keyboard or the on-screen buttons drive. Hold W / Up to drive (Speed 100 %, i.e.
            ``--max-throttle``), S / Down to REVERSE (the forward range mirrored below 0x80,
            0x68 with the defaults, never below 0x60), A / Left or D / Right for full lock;
            release = stop (0x80) and straight. W and S together = stop. Nothing held = the car
            stands still.
    AUTO    the lane-following controller drives (it restarts from a standstill each time).
    E-STOP  shown when MANUAL was entered by the emergency stop: everything released, car
            stopped. Any drive key, AUTO or MANUAL leaves it.
``live --gui`` and ``simulate --gui`` start in MANUAL, stopped.

Reverse is MANUAL-only: it is the only place that builds a ``ControlCommand.reverse`` and passes
``allow_reverse=True`` to the actuator. AUTO sends the controller's command as before (never
below 0x80). Entering AUTO, E-STOP or losing the window focus while reversing sends stop at once.

Every command goes through ``drive()`` (the driving loop, once per frame) or is sent at once
by a key / button event, always under one lock: once ``emergency_stop()`` returns, no older
drive command can still be sent after it. A drive key that is still held when the mode changes
(E-STOP, AUTO, MANUAL) is ignored until it is released: only a fresh press drives again.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Set, Tuple

from src.interfaces.car_actuator import CarActuator
from src.models.data_models import ControlCommand, DetectionResult

AUTO, MANUAL, ESTOP = "AUTO", "MANUAL", "E-STOP"
BYTE_MIN, BYTE_MAX = 0x80, 0xFF   # throttle bytes: 0x80 = stop; anything lower would mean reverse
NUDGE_BYTES = 2                    # one press of + / - moves --max-throttle by this much

# Tk key names (keysym, lower case) -> what they do.
DRIVE_KEYS = {"w": "forward", "up": "forward", "s": "reverse", "down": "reverse",
              "a": "left", "left": "left", "d": "right", "right": "right"}
MAX_UP_KEYS = {"plus", "equal", "kp_add", "bracketright"}
MAX_DOWN_KEYS = {"minus", "underscore", "kp_subtract", "bracketleft"}
QUIT_KEYS = {"q", "escape"}
DRIVE_ACTIONS = ("forward", "reverse", "left", "right")


def clamp_byte(value: int) -> int:
    return int(min(BYTE_MAX, max(BYTE_MIN, int(value))))


@dataclass(frozen=True)
class CockpitSnapshot:
    """What the window shows, taken under the lock so it is consistent."""

    mode: str                      # AUTO or MANUAL
    badge: str                     # AUTO, MANUAL or E-STOP
    wheel_percent: float           # last command sent: 0 = full left, 50 = straight, 100 = full right
    speed: float                   # last command sent, Speed %
    lane_found: bool
    steering_byte: Optional[int]   # real bytes, if the actuator has them
    throttle_byte: Optional[int]
    min_throttle: Optional[int]    # throttle range, if the actuator can change it
    max_throttle: Optional[int]
    held: Tuple[str, ...]          # manual actions held: forward / reverse / left / right
    estops: int
    quit_requested: bool
    reversing: bool = False        # the last command sent was a MANUAL reverse (shown as REV)


class Cockpit:
    """Mode + manual driving + throttle range for one actuator (thread-safe).

    ``release_delay_s``: a key release only counts after this long without a new press of the
    same key. X11 turns a held key into release+press pairs (auto-repeat); 0 elsewhere, where a
    held key only repeats the press (ignored: the key is already down).
    """

    def __init__(self, actuator: CarActuator, start_mode: str = MANUAL, release_delay_s: float = 0.0,
                 manual_speed: float = 100.0, clock: Callable[[], float] = time.monotonic,
                 reverse_speed: float = 100.0) -> None:
        if start_mode not in (AUTO, MANUAL):
            raise ValueError(f"start_mode must be {AUTO} or {MANUAL}, got {start_mode!r}")
        self.actuator = actuator
        self.release_delay_s = release_delay_s
        self.manual_speed = manual_speed
        self.reverse_speed = reverse_speed  # |Speed %| of the MANUAL reverse (mirrored below 0x80)
        self.clock = clock
        self._lock = threading.RLock()
        self._mode = start_mode
        self._estopped = False
        self._keys: Set[str] = set()            # keyboard keys held
        self._suppressed: Set[str] = set()      # held drive keys that must be pressed again to drive
        self._pending: Dict[str, float] = {}    # key -> when its release becomes final
        self._buttons: Set[str] = set()         # on-screen hold buttons held (actions)
        self._last = ControlCommand.stop()
        self._lane_found = False
        self._auto_starts = 0                   # times AUTO was entered ...
        self._auto_seen = 0                     # ... and how many the driving loop has seen
        self._estops = 0
        self._quit = False
        self.quit_reason = ""

    # ------------------------------------------------------------------ modes
    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def badge(self) -> str:
        with self._lock:
            return ESTOP if self._estopped else self._mode

    def set_auto(self) -> None:
        """Let the controller drive. It restarts from a standstill (see ``take_auto_start``)."""
        with self._lock:
            if self._mode != AUTO or self._estopped:
                self._auto_starts += 1
            self._mode, self._estopped = AUTO, False
            self._suppress_held()
            if self._last.speed < 0.0:  # was reversing: stop now, not at the next frame
                self._send(ControlCommand(self._last.wheel, 0.0))

    def set_manual(self) -> None:
        """Drive by hand; with nothing held the car stops at once."""
        with self._lock:
            self._mode, self._estopped = MANUAL, False
            self._suppress_held()
            self._send(self._manual_command())

    def toggle_mode(self) -> None:
        with self._lock:
            if self._mode == AUTO:
                self.set_manual()
            else:
                self.set_auto()

    def emergency_stop(self) -> None:
        """MANUAL, everything released, Speed 0 % + straight sent NOW (not at the next frame)."""
        with self._lock:
            self._mode, self._estopped = MANUAL, True
            self._suppress_held()
            self._estops += 1
            self._send(ControlCommand.stop())

    def request_quit(self, reason: str = "") -> None:
        """Stop the car at once and flag the run to end (window closed, Q / Esc, Ctrl+C)."""
        with self._lock:
            if not self._quit:
                self._quit = True
                self.quit_reason = reason
            self.emergency_stop()

    @property
    def quit_requested(self) -> bool:
        with self._lock:
            return self._quit

    def take_auto_start(self) -> bool:
        """True once per entry into AUTO: the driving loop then resets the controller, so the
        car starts from a standstill instead of with the integral of the manual drive."""
        with self._lock:
            if self._auto_seen != self._auto_starts:
                self._auto_seen = self._auto_starts
                return True
            return False

    # ------------------------------------------------------------------ keyboard
    def key_press(self, keysym: str) -> None:
        key = keysym.lower()
        with self._lock:
            self._finalize(self.clock())
            if key in self._pending:   # X11 auto-repeat: release + press of a key still held
                del self._pending[key]
                return
            if key in self._keys:      # Windows / macOS auto-repeat: another press while held
                return
            self._keys.add(key)
            if key in DRIVE_KEYS:
                self._take_over()
                self._send(self._manual_command())
            elif key == "space":
                self.emergency_stop()
            elif key == "m":
                self.toggle_mode()
            elif key in MAX_UP_KEYS:
                self.nudge_max(+NUDGE_BYTES)
            elif key in MAX_DOWN_KEYS:
                self.nudge_max(-NUDGE_BYTES)
            elif key in QUIT_KEYS:
                self.request_quit(f"{keysym} pressed")

    def key_release(self, keysym: str) -> None:
        key = keysym.lower()
        with self._lock:
            if key not in self._keys:
                return
            if self.release_delay_s > 0.0:
                self._pending[key] = self.clock() + self.release_delay_s
            else:
                self._release_key(key)

    def release_all(self) -> None:
        """The window lost the keyboard focus: no key release will come, so stop driving."""
        with self._lock:
            self._keys.clear()
            self._suppressed.clear()
            self._pending.clear()
            self._buttons.clear()
            if self._mode == MANUAL:
                self._send(self._manual_command())

    def tick(self) -> None:
        """Make releases final whose auto-repeat window has passed (call often)."""
        with self._lock:
            self._finalize(self.clock())

    # ------------------------------------------------------------------ on-screen hold buttons
    def button_press(self, action: str) -> None:
        if action not in DRIVE_ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        with self._lock:
            self._buttons.add(action)
            self._take_over()
            self._send(self._manual_command())

    def button_release(self, action: str) -> None:
        with self._lock:
            self._buttons.discard(action)
            if self._mode == MANUAL and not self._estopped:
                self._send(self._manual_command())

    # ------------------------------------------------------------------ throttle range
    @property
    def throttle_adjustable(self) -> bool:
        return hasattr(self.actuator, "set_throttle_range") and hasattr(self.actuator, "throttle_range")

    def throttle_range(self) -> Optional[Tuple[int, int]]:
        return tuple(self.actuator.throttle_range) if self.throttle_adjustable else None

    def set_throttle(self, min_throttle: Optional[int] = None,
                     max_throttle: Optional[int] = None) -> Optional[Tuple[int, int]]:
        """Clamp to 0x80..0xFF and keep min <= max by moving the other end if needed; applies
        at once (the actuator re-maps the command it is sending). None if not adjustable."""
        with self._lock:
            current = self.throttle_range()
            if current is None:
                return None
            low, high = current
            if max_throttle is not None:
                high = clamp_byte(max_throttle)
                low = min(low, high)
            if min_throttle is not None:
                low = clamp_byte(min_throttle)
                high = max(high, low)
            if (low, high) == tuple(current):
                return current
            return tuple(self.actuator.set_throttle_range(low, high))

    def nudge_max(self, delta: int) -> Optional[Tuple[int, int]]:
        with self._lock:
            current = self.throttle_range()
            return None if current is None else self.set_throttle(max_throttle=current[1] + delta)

    def nudge_min(self, delta: int) -> Optional[Tuple[int, int]]:
        with self._lock:
            current = self.throttle_range()
            return None if current is None else self.set_throttle(min_throttle=current[0] + delta)

    # ------------------------------------------------------------------ the driving loop
    def drive(self, auto_command: ControlCommand, detection: Optional[DetectionResult] = None) -> ControlCommand:
        """Pick the command for this frame (E-STOP / MANUAL / AUTO), send it, return it."""
        with self._lock:
            self._finalize(self.clock())
            if detection is not None:
                self._lane_found = bool(detection.found)
            if self._estopped:
                command = ControlCommand.stop()
            elif self._mode == AUTO:
                command = auto_command  # sent without allow_reverse: never below 0x80
            else:
                command = self._manual_command()
            self._send(command)
            return command

    def snapshot(self) -> CockpitSnapshot:
        with self._lock:
            last_bytes = getattr(self.actuator, "last_bytes", None)
            steering, throttle = last_bytes if last_bytes is not None else (None, None)
            rng = self.throttle_range()
            return CockpitSnapshot(
                mode=self._mode, badge=ESTOP if self._estopped else self._mode,
                wheel_percent=self._last.wheel_percent, speed=self._last.speed, lane_found=self._lane_found,
                steering_byte=steering, throttle_byte=throttle,
                min_throttle=None if rng is None else rng[0], max_throttle=None if rng is None else rng[1],
                held=tuple(a for a in DRIVE_ACTIONS if a in self._held_actions()),
                estops=self._estops, quit_requested=self._quit, reversing=self._last.speed < 0.0)

    # ------------------------------------------------------------------ internals (lock held)
    def _held_actions(self) -> Set[str]:
        return {DRIVE_KEYS[k] for k in self._keys if k in DRIVE_KEYS and k not in self._suppressed} | self._buttons

    def _manual_command(self) -> ControlCommand:
        held = self._held_actions()
        wheel = (100.0 if "right" in held else 0.0) - (100.0 if "left" in held else 0.0)
        forward, reverse = "forward" in held, "reverse" in held
        if reverse and not forward:
            return ControlCommand.reverse(wheel, self.reverse_speed)
        return ControlCommand(wheel=wheel, speed=self.manual_speed if forward and not reverse else 0.0)

    def _take_over(self) -> None:
        """A drive key / button in AUTO or E-STOP: the driver takes over (MANUAL)."""
        self._mode, self._estopped = MANUAL, False

    def _release_key(self, key: str) -> None:
        self._keys.discard(key)
        self._suppressed.discard(key)
        if key in DRIVE_KEYS and self._mode == MANUAL and not self._estopped:
            self._send(self._manual_command())  # release = stop / straight at once

    def _finalize(self, now: float) -> None:
        for key, deadline in list(self._pending.items()):
            if now >= deadline:
                del self._pending[key]
                self._release_key(key)

    def _suppress_held(self) -> None:
        """Held drive keys stop counting until released (no driving on with a key held through
        a mode change); mouse buttons send no repeats, so they are simply let go."""
        self._suppressed |= {k for k in self._keys if k in DRIVE_KEYS}
        self._buttons.clear()

    def _send(self, command: ControlCommand) -> None:
        if command.speed < 0.0:
            if command.reversing and self._mode == MANUAL and not self._estopped:
                self.actuator.send_command(command, allow_reverse=True)  # the only reverse path
                self._last = command
                return
            command = ControlCommand(command.wheel, 0.0)  # anywhere else: stop, never reverse
        self.actuator.send_command(command)
        self._last = command
