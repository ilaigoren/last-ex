"""Actuators: where ControlCommands go.

* MockActuator - remembers commands (video-overlay mode, tests).
* SimActuator  - drives the simulated car.
* RCActuator   - drives the real WiFi FPV car over UDP, using the exact
                 protocol from the course starter code (beginner_car_control.py).
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

from src.interfaces.car_actuator import CarActuator
from src.models.data_models import ControlCommand, clamp
from src.simulation.fpv_simulator import FPVSimulator


class MockActuator(CarActuator):
    """Does nothing but record commands - handy for offline videos and tests."""

    def __init__(self) -> None:
        self.history: List[ControlCommand] = []
        self.stopped = False

    def send_command(self, command: ControlCommand) -> None:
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

    def send_command(self, command: ControlCommand) -> None:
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


@dataclass
class RCConfig:
    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    steering_min: int = 0x40          # full lock one way (starter code range)
    steering_max: int = 0xC0          # full lock the other way
    max_throttle: int = 0x96          # byte sent at Speed 100% (starter "gentle" = 0x8A)
    invert_steering: bool = False     # flip if "Wheel +" turns the car left
    heartbeat_hz: float = 20.0        # the car stops by itself if packets stop arriving
    dry_run: bool = False             # build packets but do not send them
    # Dead-man switch: if no new command arrives for this long (video stream frozen, loop
    # stuck), the heartbeat sends stop + center instead of repeating the last command.
    command_timeout_s: float = 0.5

    def __post_init__(self) -> None:
        # Bytes below 0x80 mean REVERSE: e.g. "--max-throttle 90" is decimal 90 = 0x5A.
        if not THROTTLE_STOP <= self.max_throttle <= 0xFF:
            raise ValueError(f"max_throttle must be between 0x80 (stop) and 0xFF, got {self.max_throttle:#x} "
                             f"({self.max_throttle}); write it in hex, e.g. 0x8C")
        if not 0 <= self.steering_min <= CENTER <= self.steering_max <= 0xFF:
            raise ValueError("steering bytes must satisfy 0 <= steering_min <= 0x80 <= steering_max <= 0xFF")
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


def command_to_bytes(command: ControlCommand, config: RCConfig) -> tuple:
    """Map a command onto the car's steering and throttle bytes.

    Wheel 50 % (straight) -> 0x80, 0 % (full left) -> 0x40, 100 % (full right) -> 0xC0.
    """
    wheel = -command.wheel if config.invert_steering else command.wheel
    if wheel >= 0:
        steering = CENTER + wheel / 100.0 * (config.steering_max - CENTER)
    else:
        steering = CENTER + wheel / 100.0 * (CENTER - config.steering_min)
    # Speed is >= 0 and max_throttle >= STOP (checked by RCConfig), and the clamp below holds
    # even for a config edited after creation: the throttle byte is never below STOP, no reverse.
    throttle = THROTTLE_STOP + command.speed / 100.0 * (config.max_throttle - THROTTLE_STOP)
    steering = clamp(round(steering), config.steering_min, config.steering_max)
    throttle = clamp(round(throttle), THROTTLE_STOP, max(THROTTLE_STOP, min(config.max_throttle, 0xFF)))
    return int(steering), int(throttle)


class RCActuator(CarActuator):
    """Drives the real car. A heartbeat thread re-sends the current command at 20 Hz.

    The heartbeat is also a dead-man switch: when no new command came for
    ``command_timeout_s`` (frozen video stream, stuck loop), it sends stop + center.
    """

    STOP_PACKET = build_packet(CENTER, THROTTLE_STOP)

    def __init__(self, config: Optional[RCConfig] = None) -> None:
        self.config = config or RCConfig()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()
        self._packet = self.STOP_PACKET
        self._last_command = time.monotonic()
        self.packets_sent = 0
        self.watchdog_stops = 0  # heartbeats that sent stop because commands went stale
        self._running = True
        self._closed = False
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()

    def _send(self, packet: bytes) -> None:
        if not self.config.dry_run:
            self._sock.sendto(packet, (self.config.car_ip, self.config.control_port))
        self.packets_sent += 1

    def _heartbeat(self) -> None:
        period = 1.0 / self.config.heartbeat_hz
        while self._running:
            with self._lock:
                packet = self._packet
                stale = time.monotonic() - self._last_command > self.config.command_timeout_s
            if stale and packet != self.STOP_PACKET:
                packet = self.STOP_PACKET
                self.watchdog_stops += 1
            try:
                self._send(packet)
            except OSError:
                pass  # WiFi hiccup: the next heartbeat will try again
            time.sleep(period)

    def send_command(self, command: ControlCommand) -> None:
        if self._closed:
            return
        packet = build_packet(*command_to_bytes(command, self.config))
        with self._lock:
            self._packet = packet
            self._last_command = time.monotonic()
        try:
            self._send(packet)  # send right away too, don't wait for the heartbeat
        except OSError:
            pass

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
