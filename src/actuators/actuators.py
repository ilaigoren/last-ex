"""Actuators: where ControlCommands go.

* MockActuator - remembers commands (video-overlay mode, tests).
* SimActuator  - drives the simulated car.
* ByteMappedSimActuator - drives the simulated car through the real car's byte mapping
                 (``simulate --gui``: the cockpit's throttle controls work in the simulator).
* RCActuator   - drives the real WiFi FPV car over UDP, using the exact
                 protocol from the course starter code (beginner_car_control.py).
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

from src.interfaces.car_actuator import CarActuator
from src.models.data_models import ControlCommand, clamp
from src.simulation.fpv_simulator import FPVSimulator


class MockActuator(CarActuator):
    """Does nothing but record commands - handy for offline videos and tests."""

    def __init__(self) -> None:
        self.history: List[ControlCommand] = []
        self.stopped = False

    def send_command(self, command: ControlCommand, allow_reverse: bool = False) -> None:
        if command.speed < 0.0 and not (allow_reverse and command.reversing):
            command = ControlCommand(command.wheel, 0.0)  # like the real car: no opt-in, no reverse
        self.history.append(command)

    def stop(self) -> None:
        self.stopped = True
        self.history.append(ControlCommand.stop())

    @property
    def last(self) -> Optional[ControlCommand]:
        return self.history[-1] if self.history else None


class SimActuator(CarActuator):
    """Hands commands to the simulator (applied on its next physics step)."""

    def __init__(self, simulator: FPVSimulator) -> None:
        self.sim = simulator

    def send_command(self, command: ControlCommand, allow_reverse: bool = False) -> None:
        if command.speed < 0.0 and not (allow_reverse and command.reversing):
            command = ControlCommand(command.wheel, 0.0)  # reverse not allowed here: stop
        self.sim.apply_command(command)

    def stop(self) -> None:
        self.sim.apply_command(ControlCommand.stop())


# ----------------------------------------------------------------------------
# Real car protocol (reverse-engineered, from the starter code)
# ----------------------------------------------------------------------------
# 16-byte UDP packet. Byte 9 = steering, byte 10 = throttle (0x80 = center /
# stopped), byte 14 = XOR checksum of bytes 9, 10 and 11.
BASE_PACKET = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_BYTE_OFFSET = 9
THROTTLE_BYTE_OFFSET = 10
CHECKSUM_BYTE_OFFSET = 14
CHECKSUM_INPUT_OFFSETS = (9, 10, 11)
CENTER = 0x80
THROTTLE_STOP = 0x80
THROTTLE_FULL = 0xFF
# MANUAL reverse only (cockpit S / Down): the forward range mirrored below 0x80, never past this
# floor (0x80 - 0x20). The starter code's "gentle backward" is 0x76 (its gentle forward: 0x8A);
# on this car forward needs 0x94 to move, so the default range 0x94..0x98 mirrors to 0x6C..0x68.
REVERSE_FLOOR = 0x60
# Real-track defaults from the real runs (outputs/live, Dec 2026). Every Speed > 0 % is mapped
# into [DEFAULT_MIN_THROTTLE, DEFAULT_MAX_THROTTLE] (deadzone compensation). The second run
# crawled at 0x94 (its --min-throttle) and stalled under full steering load, hence the steering
# boost; the third run tracked the mat with 0x98 on the straights. The live controller uses the
# whole range: a straight = max, a sharp curve = min (+ boost). Both can be changed while driving.
DEFAULT_MIN_THROTTLE = 0x94           # byte at the slightest Speed > 0 %: overcomes stiction
DEFAULT_MAX_THROTTLE = 0x98           # byte at Speed 100 % (a straight in live mode)


def _check_throttle_range(min_throttle: int, max_throttle: int) -> None:
    """Both bytes in 0x80 (stop) .. 0xFF and min <= max; bytes below 0x80 mean REVERSE."""
    for name, value in (("min_throttle", min_throttle), ("max_throttle", max_throttle)):
        # e.g. "--max-throttle 90" is decimal 90 = 0x5A, which would drive backwards.
        if not isinstance(value, int) or not THROTTLE_STOP <= value <= THROTTLE_FULL:
            shown = f"{value:#x} ({value})" if isinstance(value, int) else repr(value)
            raise ValueError(f"{name} must be between 0x80 (stop) and 0xFF, got {shown}; "
                             "write it in hex, e.g. 0x90")
    if min_throttle > max_throttle:
        raise ValueError(f"min_throttle {min_throttle:#x} is above max_throttle {max_throttle:#x}; "
                         "lower --min-throttle or raise --max-throttle")


@dataclass
class RCConfig:
    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    # Steering bytes (starter code: 0x40 = full lock LEFT, 0x80 = straight, 0xC0 = full lock
    # RIGHT; confirmed on the real car: a command below 0x80 makes the camera view swing right,
    # i.e. the car turns left). steer_center is the trim: the byte that really drives straight.
    steer_left: int = 0x40
    steer_center: int = CENTER
    steer_right: int = 0xC0
    min_throttle: int = DEFAULT_MIN_THROTTLE  # byte for the slightest Speed > 0 % (motor deadzone)
    max_throttle: int = DEFAULT_MAX_THROTTLE  # byte sent at Speed 100 %
    invert_steering: bool = False     # flip if "Wheel +" turns the car left
    # Steering adds friction on a 1:64 car: extra throttle bytes at full lock (scaled by
    # |wheel|, only while driving), so it keeps rolling through curves instead of stalling.
    steer_throttle_boost: int = 0
    # Steering deadzone compensation: any |wheel| >= 1 % starts this many bytes away from the
    # center (then linear up to full lock), for servos that ignore small commands. 0 = off.
    steer_deadzone: int = 0
    heartbeat_hz: float = 20.0        # the car stops by itself if packets stop arriving
    dry_run: bool = False             # build packets but do not send them
    # Dead-man switch: if no new command arrives for this long (video stream frozen, loop
    # stuck), the heartbeat sends stop + center instead of repeating the last command.
    command_timeout_s: float = 0.5

    def __post_init__(self) -> None:
        _check_throttle_range(self.min_throttle, self.max_throttle)
        for name in ("steer_left", "steer_center", "steer_right"):
            value = getattr(self, name)
            if not isinstance(value, int) or not 0 <= value <= 0xFF:
                raise ValueError(f"{name} must be a byte 0x00..0xFF, got {value!r}")
        if not isinstance(self.steer_throttle_boost, int) or not 0 <= self.steer_throttle_boost <= 0x20:
            raise ValueError(f"steer_throttle_boost must be 0..0x20 bytes, got {self.steer_throttle_boost!r}")
        low, high = sorted((self.steer_left, self.steer_right))
        if not isinstance(self.steer_deadzone, int) or not 0 <= self.steer_deadzone < min(
                self.steer_center - low, high - self.steer_center):
            raise ValueError(f"steer_deadzone must be 0 or more bytes and smaller than the distance from "
                             f"steer_center to full lock, got {self.steer_deadzone!r}")
        if not low < self.steer_center < high:
            raise ValueError(f"steer_center {self.steer_center:#x} must lie strictly between steer_left "
                             f"{self.steer_left:#x} and steer_right {self.steer_right:#x}")
        if self.heartbeat_hz <= 0 or self.command_timeout_s <= 0:
            raise ValueError("heartbeat_hz and command_timeout_s must be positive")


def build_packet(steering: int, throttle: int) -> bytes:
    """Stamp steering/throttle (0-255) and a fresh XOR checksum into the base packet."""
    packet = bytearray(BASE_PACKET)
    packet[STEERING_BYTE_OFFSET] = int(clamp(steering, 0, 255))
    packet[THROTTLE_BYTE_OFFSET] = int(clamp(throttle, 0, 255))
    checksum = 0
    for offset in CHECKSUM_INPUT_OFFSETS:
        checksum ^= packet[offset]
    packet[CHECKSUM_BYTE_OFFSET] = checksum
    return bytes(packet)


def command_to_bytes(command: ControlCommand, config: RCConfig, allow_reverse: bool = False) -> tuple:
    """Map a command onto the car's steering and throttle bytes.

    Wheel 50 % (straight) -> steer_center (0x80), 0 % (full left) -> steer_left (0x40),
    100 % (full right) -> steer_right (0xC0); linear on each side of the center.
    Speed <= 0 -> 0x80 (stop); Speed in (0, 100] -> linearly into [min_throttle, max_throttle],
    so a slowed-down curve still gets enough throttle to overcome the motor's stiction.

    Reverse is MANUAL-only and needs both opt-ins: a ``ControlCommand.reverse`` command
    (``manual_reverse``) AND ``allow_reverse=True`` from the caller. Then Speed -1..-100 % mirrors
    the forward range below 0x80 (``0x80 - (byte - 0x80)``, steering boost included), never below
    ``REVERSE_FLOOR`` (0x60). Without both, the result is the same as before: >= 0x80.
    """
    wheel = -command.wheel if config.invert_steering else command.wheel
    full = config.steer_right if wheel >= 0 else config.steer_left
    span = full - config.steer_center
    dz = getattr(config, "steer_deadzone", 0)
    if dz and abs(wheel) >= 1.0:
        direction = 1 if span > 0 else -1
        steering = config.steer_center + direction * (dz + abs(wheel) / 100.0 * (abs(span) - dz))
    else:
        steering = config.steer_center + abs(wheel) / 100.0 * span
    low, high = sorted((config.steer_left, config.steer_right))
    steering = clamp(round(steering), max(low, 0), min(high, 0xFF))
    if command.speed < 0 and allow_reverse and getattr(command, "reversing", False):
        mirrored = _forward_throttle(abs(command.speed), command.wheel, config)
        return int(steering), int(max(REVERSE_FLOOR, THROTTLE_STOP - (mirrored - THROTTLE_STOP)))
    if command.speed <= 0:
        return int(steering), THROTTLE_STOP
    return int(steering), _forward_throttle(command.speed, command.wheel, config,
                                            getattr(command, "throttle_cut", 0))


def _forward_throttle(speed: float, wheel: float, config: RCConfig, cut: int = 0) -> int:
    """Throttle byte for Speed ``speed`` > 0 %: always 0x80 < byte <= 0xFF. ``cut`` takes up to that
    many bytes off the steering boost (never more than the boost: not below the straight's byte)."""
    # RCConfig validates the range, but clamp again so even a config edited after creation can
    # never produce a byte below STOP (reverse) or above 0xFF, and min never exceeds max.
    high = int(clamp(config.max_throttle, THROTTLE_STOP, THROTTLE_FULL))
    low = int(clamp(config.min_throttle, THROTTLE_STOP, high))
    throttle = low + min(speed, 100.0) / 100.0 * (high - low)
    throttle = clamp(round(throttle), low, high)
    boost = int(clamp(getattr(config, "steer_throttle_boost", 0), 0, 0x20))
    if boost:  # on top of the range (steering friction), never above 0xFF
        extra = int(round(boost * min(abs(wheel), 100.0) / 100.0))
        throttle = min(THROTTLE_FULL, throttle + max(0, extra - max(0, int(cut))))
    return int(throttle)


class ByteMappedSimActuator(CarActuator):
    """The simulated car, driven through the real car's throttle bytes.

    The throttle byte is computed exactly as for the real car (``command_to_bytes``, so the
    min/max range, the steering boost and 0x80 = stop all apply) and the simulator then drives
    at ``(byte - 0x80) / 0x7F`` of its top speed: with the default range 0x80..0xFF a command
    drives as it would without this wrapper. ``set_throttle_range`` works as on ``RCActuator``.
    """

    def __init__(self, simulator: FPVSimulator, config: Optional[RCConfig] = None) -> None:
        self.sim = simulator
        self.config = config or RCConfig(min_throttle=THROTTLE_STOP, max_throttle=THROTTLE_FULL, dry_run=True)
        self._lock = threading.Lock()
        self._bytes = (self.config.steer_center, THROTTLE_STOP)
        self._command: Optional[ControlCommand] = None
        self._allow_reverse = False

    def _apply(self, command: ControlCommand) -> None:
        self._bytes = command_to_bytes(command, self.config, self._allow_reverse)
        speed = (self._bytes[1] - THROTTLE_STOP) * 100.0 / (THROTTLE_FULL - THROTTLE_STOP)
        # a byte below 0x80 only comes from an allowed MANUAL reverse: drive backward
        self.sim.apply_command(ControlCommand(command.wheel, speed, manual_reverse=speed < 0.0))

    def send_command(self, command: ControlCommand, allow_reverse: bool = False) -> None:
        with self._lock:
            self._command, self._allow_reverse = command, allow_reverse
            self._apply(command)

    def stop(self) -> None:
        with self._lock:
            self._command, self._allow_reverse = None, False
            self._bytes = (self.config.steer_center, THROTTLE_STOP)
            self.sim.apply_command(ControlCommand.stop())

    @property
    def last_bytes(self) -> Tuple[int, int]:
        with self._lock:
            return self._bytes

    @property
    def throttle_range(self) -> Tuple[int, int]:
        with self._lock:
            return self.config.min_throttle, self.config.max_throttle

    def set_throttle_range(self, min_throttle: Optional[int] = None,
                           max_throttle: Optional[int] = None) -> Tuple[int, int]:
        with self._lock:
            self.config = replace(self.config,
                                  min_throttle=self.config.min_throttle if min_throttle is None else min_throttle,
                                  max_throttle=self.config.max_throttle if max_throttle is None else max_throttle)
            if self._command is not None:
                self._apply(self._command)
            return self.config.min_throttle, self.config.max_throttle


class RCActuator(CarActuator):
    """Drives the real car.

    A NEW packet (different bytes) is sent at once from ``send_command``, so a steering change
    reaches the car ~0 ms after the controller decides it. An unchanged command is not re-sent
    per frame: the heartbeat thread repeats the current packet whenever nothing was sent for one
    heartbeat period (20 Hz keep-alive), so the car sees one packet per 50 ms at most when
    nothing changes, instead of every frame plus every heartbeat (~45 packets/s before).

    The heartbeat is also a dead-man switch: when no new command came for
    ``command_timeout_s`` (frozen video stream, stuck loop), it sends stop + center.
    Packets are sent under one lock, so they leave in the order they were decided.
    """

    STOP_PACKET = build_packet(CENTER, THROTTLE_STOP)  # per instance: uses the config's steer_center

    def __init__(self, config: Optional[RCConfig] = None) -> None:
        self.config = config or RCConfig()
        # Stop + (trimmed) center: what the dead-man switch and stop() send.
        self.STOP_PACKET = build_packet(self.config.steer_center, THROTTLE_STOP)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()
        self._packet = self.STOP_PACKET
        self._command: Optional[ControlCommand] = None  # last command, re-mapped on a range change
        self._allow_reverse = False                     # ... and whether it was a MANUAL reverse
        self._bytes = (self.config.steer_center, THROTTLE_STOP)  # (steering, throttle) of _packet
        self._last_command = time.monotonic()
        self._sent_packet: Optional[bytes] = None  # the last packet that went out
        self._sent_at = 0.0                        # ... and when (monotonic)
        self.packets_sent = 0
        self.immediate_sends = 0  # packets sent by send_command because the bytes changed
        self.watchdog_stops = 0  # heartbeats that sent stop because commands went stale
        self._running = True
        self._closed = False
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()

    def _send(self, packet: bytes) -> None:
        if not self.config.dry_run:
            self._sock.sendto(packet, (self.config.car_ip, self.config.control_port))
        self.packets_sent += 1

    def _transmit(self, packet: bytes, now: float) -> None:
        """Send one packet; call with ``self._lock`` held (keeps packets in decision order)."""
        self._sent_packet, self._sent_at = packet, now
        try:
            self._send(packet)
        except OSError:
            pass  # WiFi hiccup: the next heartbeat will try again

    def _heartbeat(self) -> None:
        period = 1.0 / self.config.heartbeat_hz
        while self._running:
            with self._lock:
                now = time.monotonic()
                packet = self._packet
                if now - self._last_command > self.config.command_timeout_s and packet != self.STOP_PACKET:
                    packet = self.STOP_PACKET  # dead-man switch: commands went stale
                    self.watchdog_stops += 1
                if packet != self._sent_packet or now - self._sent_at >= period * 0.999:
                    self._transmit(packet, now)
                wait = self._sent_at + period - time.monotonic()
            time.sleep(min(period, max(0.001, wait)))  # wake when the keep-alive is next due

    def send_command(self, command: ControlCommand, allow_reverse: bool = False) -> None:
        """Send ``command`` (see the class docstring). ``allow_reverse``: MANUAL reverse only (the
        cockpit); the driving loop never passes it, so the autopilot can only send >= 0x80."""
        if self._closed:
            return
        with self._lock:  # same lock as set_throttle_range: the mapping and packet stay consistent
            self._bytes = command_to_bytes(command, self.config, allow_reverse)
            packet = build_packet(*self._bytes)
            self._packet = packet
            self._command, self._allow_reverse = command, allow_reverse
            self._last_command = time.monotonic()
            if packet != self._sent_packet:  # new bytes (or after a watchdog stop): send now
                self._transmit(packet, self._last_command)
                self.immediate_sends += 1

    @property
    def last_bytes(self) -> Tuple[int, int]:
        """``(steering, throttle)`` bytes of the last command (what the heartbeat repeats)."""
        with self._lock:
            return self._bytes

    @property
    def throttle_range(self) -> Tuple[int, int]:
        """The current ``(min_throttle, max_throttle)`` bytes."""
        with self._lock:
            return self.config.min_throttle, self.config.max_throttle

    def set_throttle_range(self, min_throttle: Optional[int] = None,
                           max_throttle: Optional[int] = None) -> Tuple[int, int]:
        """Change the throttle bytes while driving (thread-safe, e.g. from GUI sliders).

        ``None`` keeps a value. The new pair is validated like ``RCConfig`` (0x80..0xFF,
        min <= max) and on a bad value raises ``ValueError`` and changes nothing. The last
        command is re-mapped at once, but this does NOT count as a new command, so the
        dead-man switch still stops the car when commands stop arriving.
        """
        with self._lock:
            new_min = self.config.min_throttle if min_throttle is None else min_throttle
            new_max = self.config.max_throttle if max_throttle is None else max_throttle
            self.config = replace(self.config, min_throttle=new_min, max_throttle=new_max)  # validates
            if self._command is not None and not self._closed:
                self._bytes = command_to_bytes(self._command, self.config, self._allow_reverse)
                self._packet = build_packet(*self._bytes)
            return self.config.min_throttle, self.config.max_throttle

    def stop(self) -> None:
        """Stop + center, sent 10x over 0.5 s because UDP packets can get lost.

        Safe to call more than once: later calls do nothing.
        """
        if self._closed:
            return
        self._closed = True
        stop_packet = self.STOP_PACKET
        with self._lock:
            self._packet = stop_packet
            self._command, self._allow_reverse = None, False
            self._bytes = (self.config.steer_center, THROTTLE_STOP)
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        for _ in range(10):
            try:
                self._send(stop_packet)
            except OSError:
                pass
            time.sleep(0.05)
        self._sock.close()
