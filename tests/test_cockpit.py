"""Cockpit (``--gui``): modes, hold-to-drive keys, OS key auto-repeat, throttle nudges, E-STOP.

Everything that decides what the car does lives in ``src/ui/cockpit.py`` and is tested here
without a window. The window itself gets one short smoke test, skipped where Tk has no display.
"""

import threading
import time
from pathlib import Path

import numpy as np
import pytest

import main
from src.actuators.actuators import (CENTER, THROTTLE_STOP, ByteMappedSimActuator, MockActuator, RCActuator,
                                     RCConfig, build_packet)
from src.interfaces.car_actuator import CarActuator
from src.interfaces.video_source import VideoSource
from src.io.video_sources import RealTimeVideoSource
from src.models.data_models import ControlCommand, DetectionResult, FramePacket
from src.ui.cockpit import AUTO, ESTOP, MANUAL, NUDGE_BYTES, Cockpit

STOP_CMD = ControlCommand.stop()
WHITE_TRACK = Path(__file__).resolve().parents[1] / "videos" / "white_track.mp4"
STOP_PACKET = build_packet(CENTER, THROTTLE_STOP)


class _Car(CarActuator):
    """Records every command; has a changeable throttle range like the real car's actuator."""

    def __init__(self, low=0x94, high=0x98):
        self.sent, self.range, self.range_calls = [], (low, high), 0
        self.reverse_allowed = []  # allow_reverse of every send_command

    def send_command(self, command, allow_reverse=False):
        self.sent.append(command)
        self.reverse_allowed.append(allow_reverse)

    def stop(self):
        self.sent.append("stop()")

    @property
    def throttle_range(self):
        return self.range

    def set_throttle_range(self, min_throttle=None, max_throttle=None):
        self.range_calls += 1
        self.range = (self.range[0] if min_throttle is None else min_throttle,
                      self.range[1] if max_throttle is None else max_throttle)
        return self.range


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _lane(found=True):
    return DetectionResult(found=found, offset=0.0, lookahead_offset=0.0, confidence=1.0 if found else 0.0)


AUTO_CMD = ControlCommand(wheel=30.0, speed=80.0)  # what the lane controller would like to do


# ------------------------------------------------------------------ modes
def test_starts_in_manual_with_the_car_stopped():
    car = _Car()
    cockpit = Cockpit(car)
    assert (cockpit.mode, cockpit.badge) == (MANUAL, MANUAL)
    assert cockpit.drive(AUTO_CMD, _lane()) == STOP_CMD  # the controller is ignored ...
    assert car.sent == [STOP_CMD]                         # ... the car sits at 0x80, straight


def test_auto_passes_the_controller_through_and_manual_stops_at_once():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.set_auto()
    assert cockpit.badge == AUTO and cockpit.drive(AUTO_CMD, _lane()) == AUTO_CMD and car.sent[-1] == AUTO_CMD
    cockpit.set_manual()
    assert cockpit.badge == MANUAL and car.sent[-1] == STOP_CMD  # sent now, not at the next frame
    assert cockpit.drive(AUTO_CMD, _lane()) == STOP_CMD


def test_m_toggles_auto_and_manual_once_per_press():
    for release_delay in (0.0, 0.06):  # Windows / macOS repeat presses; X11 sends release+press pairs
        clock = _Clock()
        cockpit = Cockpit(_Car(), release_delay_s=release_delay, clock=clock)
        cockpit.key_press("m")
        assert cockpit.mode == AUTO
        for _ in range(10):  # M held: OS auto-repeat
            clock.now += 0.03
            if release_delay:
                cockpit.key_release("m")
            cockpit.key_press("M")
        assert cockpit.mode == AUTO
        cockpit.key_release("m")
        clock.now += 0.1
        cockpit.tick()
        cockpit.key_press("m")
        assert cockpit.mode == MANUAL


def test_take_auto_start_is_true_once_per_entry_into_auto():
    cockpit = Cockpit(_Car())
    assert not cockpit.take_auto_start()
    cockpit.set_auto()
    cockpit.set_auto()  # already AUTO: not a new start
    assert cockpit.take_auto_start() and not cockpit.take_auto_start()
    cockpit.emergency_stop()
    cockpit.set_auto()
    assert cockpit.take_auto_start()


def test_restart_on_auto_resets_the_controller_once_per_entry():
    from src.ui.cockpit_gui import _RestartOnAuto

    class Ctl:
        resets = 0

        def compute_controls(self, detection, dt):
            return AUTO_CMD

        def reset(self):
            Ctl.resets += 1

    cockpit = Cockpit(_Car())
    ctl = _RestartOnAuto(Ctl(), cockpit)
    ctl.compute_controls(_lane(), 0.04)
    cockpit.set_auto()
    for _ in range(5):
        ctl.compute_controls(_lane(), 0.04)
    assert Ctl.resets == 1


# ------------------------------------------------------------------ hold-to-drive
def test_drive_keys_hold_to_drive_and_release_stops_and_centers_at_once():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.key_press("w")
    assert car.sent[-1] == ControlCommand(0.0, 100.0)    # sent on the key press itself
    cockpit.key_press("Left")
    assert car.sent[-1] == ControlCommand(-100.0, 100.0)  # full left lock
    assert cockpit.snapshot().held == ("forward", "left")
    cockpit.key_release("Left")
    assert car.sent[-1] == ControlCommand(0.0, 100.0)     # release -> straight
    cockpit.key_release("w")
    assert car.sent[-1] == STOP_CMD                        # release -> stop (0x80)
    for key, wheel in (("a", -100.0), ("d", 100.0), ("right", 100.0)):
        cockpit.key_press(key)
        assert cockpit.drive(AUTO_CMD, _lane()) == ControlCommand(wheel, 0.0)  # steer without driving
        cockpit.key_release(key)
    cockpit.key_press("Up")
    assert cockpit.drive(AUTO_CMD, _lane()) == ControlCommand(0.0, 100.0)


def test_os_key_repeat_presses_are_ignored_and_one_release_stops():
    """Windows / macOS: a held key repeats KeyPress only."""
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.key_press("w")
    for _ in range(20):
        cockpit.key_press("w")
        cockpit.drive(AUTO_CMD, _lane())
    assert all(c == ControlCommand(0.0, 100.0) for c in car.sent)
    cockpit.key_release("w")
    assert car.sent[-1] == STOP_CMD and cockpit.drive(AUTO_CMD, _lane()) == STOP_CMD


def test_x11_auto_repeat_release_press_pairs_keep_driving_until_the_real_release():
    clock = _Clock()
    car = _Car()
    cockpit = Cockpit(car, release_delay_s=0.06, clock=clock)
    cockpit.key_press("w")
    for _ in range(20):  # X11: KeyRelease + KeyPress every ~30 ms while held
        clock.now += 0.015
        cockpit.key_release("w")
        clock.now += 0.015
        cockpit.drive(AUTO_CMD, _lane())
        cockpit.key_press("w")
    assert all(c.speed == 100.0 for c in car.sent)
    cockpit.key_release("w")  # the real release
    clock.now += 0.03
    assert cockpit.drive(AUTO_CMD, _lane()).speed == 100.0  # still inside the repeat window
    clock.now += 0.04
    cockpit.tick()
    assert car.sent[-1] == STOP_CMD                           # final after 0.06 s
    assert cockpit.drive(AUTO_CMD, _lane()) == STOP_CMD


def test_lost_focus_releases_every_key():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.key_press("w")
    cockpit.key_press("d")
    cockpit.release_all()  # the window lost the focus: no KeyRelease will come
    assert car.sent[-1] == STOP_CMD and cockpit.snapshot().held == ()


def test_on_screen_hold_buttons_drive_like_the_keys():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.button_press("forward")
    cockpit.button_press("right")
    assert car.sent[-1] == ControlCommand(100.0, 100.0)
    cockpit.button_release("right")
    cockpit.button_release("forward")
    assert car.sent[-1] == STOP_CMD
    with pytest.raises(ValueError):
        cockpit.button_press("backflip")


def test_a_drive_key_in_auto_takes_over():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.set_auto()
    cockpit.key_press("a")
    assert cockpit.mode == MANUAL and car.sent[-1] == ControlCommand(-100.0, 0.0)
    assert cockpit.drive(AUTO_CMD, _lane()) == ControlCommand(-100.0, 0.0)


# ------------------------------------------------------------------ E-STOP
def test_space_is_an_emergency_stop_sent_at_once():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.set_auto()
    cockpit.drive(AUTO_CMD, _lane())
    cockpit.key_press("space")
    assert cockpit.badge == ESTOP and cockpit.mode == MANUAL and car.sent[-1] == STOP_CMD
    snap = cockpit.snapshot()
    assert (snap.speed, snap.wheel_percent, snap.estops) == (0.0, 50.0, 1)
    assert cockpit.drive(AUTO_CMD, _lane()) == STOP_CMD
    cockpit.set_auto()
    assert cockpit.badge == AUTO


def test_a_drive_key_held_through_an_estop_does_not_drive_on():
    clock = _Clock()
    for release_delay in (0.0, 0.06):
        car = _Car()
        cockpit = Cockpit(car, release_delay_s=release_delay, clock=clock)
        cockpit.key_press("w")
        cockpit.emergency_stop()
        for _ in range(10):  # W still held: its auto-repeat must not restart the car
            clock.now += 0.03
            if release_delay:
                cockpit.key_release("w")
            cockpit.key_press("w")
            assert cockpit.drive(AUTO_CMD, _lane()) == STOP_CMD
        assert cockpit.badge == ESTOP
        cockpit.key_release("w")
        clock.now += 0.1
        cockpit.tick()
        cockpit.key_press("w")  # a fresh press drives again
        assert cockpit.badge == MANUAL and car.sent[-1] == ControlCommand(0.0, 100.0)


def test_estop_clears_the_on_screen_buttons():
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.button_press("forward")
    cockpit.emergency_stop()
    assert cockpit.drive(AUTO_CMD, _lane()) == STOP_CMD
    cockpit.set_manual()
    assert cockpit.drive(AUTO_CMD, _lane()) == STOP_CMD  # the button is not stuck down


def test_no_drive_command_is_sent_after_the_estop_returns():
    """The driving loop decides and sends under the same lock as the E-STOP."""
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.set_auto()
    done = threading.Event()

    def loop():
        while not done.is_set():
            cockpit.drive(AUTO_CMD, _lane())

    worker = threading.Thread(target=loop)
    worker.start()
    try:
        time.sleep(0.02)
        cockpit.emergency_stop()
        after = len(car.sent)
        time.sleep(0.02)
    finally:
        done.set()
        worker.join()
    assert car.sent[after - 1] == STOP_CMD and all(c == STOP_CMD for c in car.sent[after - 1:])


@pytest.mark.parametrize("key", ["q", "Escape"])
def test_q_and_escape_stop_the_car_and_ask_to_quit(key):
    car = _Car()
    cockpit = Cockpit(car)
    cockpit.key_press("w")
    cockpit.key_press(key)
    assert cockpit.quit_requested and key in cockpit.quit_reason and car.sent[-1] == STOP_CMD


# ------------------------------------------------------------------ throttle range
def test_plus_minus_keys_nudge_max_throttle_by_two_bytes():
    car = _Car(0x94, 0x98)
    cockpit = Cockpit(car)
    for key in ("plus", "equal", "bracketright", "KP_Add"):
        cockpit.key_press(key)
        cockpit.key_release(key)
    assert car.range == (0x94, 0x98 + 4 * NUDGE_BYTES)
    for key in ("minus", "bracketleft"):
        cockpit.key_press(key)
        cockpit.key_release(key)
    assert car.range == (0x94, 0x9C)
    snap = cockpit.snapshot()
    assert (snap.min_throttle, snap.max_throttle) == (0x94, 0x9C)


def test_a_held_plus_key_nudges_once():
    car = _Car(0x94, 0x98)
    cockpit = Cockpit(car)
    for _ in range(10):
        cockpit.key_press("plus")  # OS auto-repeat
    assert car.range == (0x94, 0x9A)


def test_max_below_min_pushes_min_down_and_the_range_stays_inside_stop_and_full():
    car = _Car(0x94, 0x96)
    cockpit = Cockpit(car)
    for _ in range(3):
        cockpit.nudge_max(-NUDGE_BYTES)
    assert car.range == (0x90, 0x90)                  # min moved down with max
    for _ in range(20):
        cockpit.nudge_max(-NUDGE_BYTES)
    assert car.range == (0x80, 0x80)                  # never below 0x80 (that would be reverse)
    assert cockpit.set_throttle(min_throttle=0xF0) == (0xF0, 0xF0)  # min above max pushes max up
    for _ in range(20):
        cockpit.nudge_max(+NUDGE_BYTES)
    assert car.range == (0xF0, 0xFF)                  # never above 0xFF
    assert cockpit.set_throttle(min_throttle=-5, max_throttle=0x1FF) == (0x80, 0xFF)


def test_setting_the_same_range_does_not_touch_the_actuator():
    car = _Car(0x94, 0x98)
    cockpit = Cockpit(car)
    cockpit.set_throttle(0x94, 0x98)
    cockpit.nudge_max(0)
    assert car.range_calls == 0


def test_an_actuator_without_a_throttle_range_is_simply_not_adjustable():
    cockpit = Cockpit(MockActuator())
    assert not cockpit.throttle_adjustable and cockpit.throttle_range() is None
    cockpit.key_press("plus")
    assert cockpit.nudge_max(2) is None and cockpit.snapshot().max_throttle is None


# ------------------------------------------------------------------ through the real car's actuator
def test_manual_driving_uses_the_real_bytes_trim_inversion_and_live_range():
    rc = RCActuator(RCConfig(dry_run=True, invert_steering=True, steer_center=0x7C, min_throttle=0x94,
                             max_throttle=0x98, steer_throttle_boost=2, command_timeout_s=5.0))
    try:
        cockpit = Cockpit(rc)
        cockpit.drive(AUTO_CMD, _lane())
        assert rc.last_bytes == (0x7C, 0x80)          # starts stopped, trimmed center
        cockpit.key_press("w")
        cockpit.key_press("a")
        assert rc.last_bytes == (0xC0, 0x98 + 2)      # left inverted, --max-throttle + steering boost
        cockpit.key_release("a")
        assert rc.last_bytes == (0x7C, 0x98)
        cockpit.key_press("plus")
        assert rc.last_bytes == (0x7C, 0x9A)          # the nudge applies to the command being sent
        cockpit.key_press("space")
        assert rc.last_bytes == (0x7C, 0x80)
        assert rc._packet == build_packet(0x7C, 0x80)
    finally:
        rc.stop()


def test_the_dead_man_switch_still_stops_a_manual_drive_when_frames_stop():
    """W held but the driving loop froze (no frames): the heartbeat stops the car."""
    rc = RCActuator(RCConfig(dry_run=True, heartbeat_hz=200.0, command_timeout_s=0.1))
    sent = []
    real_send = rc._send
    rc._send = lambda packet: (sent.append(packet), real_send(packet))
    try:
        cockpit = Cockpit(rc)
        cockpit.key_press("w")
        time.sleep(0.3)
        assert rc.watchdog_stops > 0 and sent[-1] == STOP_PACKET
    finally:
        rc.stop()


# ------------------------------------------------------------------ simulator actuator through bytes
class _Sim:
    def __init__(self):
        self.applied = []

    def apply_command(self, command):
        self.applied.append(command)


def test_byte_mapped_sim_actuator_drives_like_the_plain_simulator_by_default():
    sim = _Sim()
    act = ByteMappedSimActuator(sim)
    act.send_command(ControlCommand(-40.0, 100.0))
    assert act.last_bytes[1] == 0xFF and sim.applied[-1] == ControlCommand(-40.0, 100.0)
    act.send_command(ControlCommand(0.0, 50.0))
    assert sim.applied[-1].speed == pytest.approx(50.0, abs=0.5)
    act.send_command(ControlCommand(0.0, 0.0))
    assert act.last_bytes == (0x80, 0x80) and sim.applied[-1].speed == 0.0


def test_byte_mapped_sim_actuator_applies_a_new_range_at_once():
    sim = _Sim()
    act = ByteMappedSimActuator(sim)
    act.send_command(ControlCommand(0.0, 100.0))
    assert act.set_throttle_range(max_throttle=0xC0) == (0x80, 0xC0)
    assert act.last_bytes[1] == 0xC0 and sim.applied[-1].speed == pytest.approx(64 * 100 / 127)
    act.stop()
    assert act.last_bytes == (0x80, 0x80) and sim.applied[-1] == STOP_CMD
    with pytest.raises(ValueError):
        act.set_throttle_range(min_throttle=0x7F)


# ------------------------------------------------------------------ real-time pacing (simulate --gui)
class _Frames(VideoSource):
    def __init__(self):
        self.reads = 0

    def read_frame(self):
        self.reads += 1
        return FramePacket(index=self.reads, timestamp=0.0, image=np.zeros((2, 2, 3), np.uint8))

    def get_fps(self):
        return 25.0

    def is_active(self):
        return True

    def release(self):
        pass


def test_real_time_source_paces_frames_and_restarts_when_far_behind():
    clock = _Clock()
    slept = []

    def sleep(s):
        slept.append(round(s, 6))
        clock.now += s

    src = RealTimeVideoSource(_Frames(), clock=clock, sleep=sleep)
    for _ in range(4):
        src.read_frame()
    assert slept == [0.04, 0.04, 0.04]          # 25 fps, the first frame at once
    clock.now += 1.0                            # the reader stalled for a second ...
    src.read_frame()
    src.read_frame()
    assert slept[3:] == [0.04]                  # ... no burst of frames to catch up
    assert src.get_fps() == 25.0 and src.is_active()


# ------------------------------------------------------------------ CLI
def test_cli_gui_flag_on_simulate_and_live_keeps_the_other_flags():
    args = main.build_parser().parse_args(["simulate", "--gui", "--track", "playmat"])
    assert args.gui and args.track == "playmat" and args.duration is None
    args = main.build_parser().parse_args(["live", "--gui", "--min-throttle", "0x96", "--invert-steering"])
    assert args.gui and args.min_throttle == 0x96 and args.invert_steering
    assert not main.build_parser().parse_args(["live"]).gui


@pytest.mark.parametrize("argv", [["simulate", "--gui", "--display"], ["live", "--gui", "--headless"]])
def test_cli_gui_cannot_be_combined_with_another_display_mode(argv, capsys):
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(argv)
    assert "not allowed with argument" in capsys.readouterr().err


# ------------------------------------------------------------------ window helpers (no display)
def test_frames_become_ppm_for_tk_photo_image_without_pillow():
    from src.ui.cockpit_gui import to_ppm

    frame = np.zeros((360, 1280, 3), np.uint8)
    frame[:, :, 0] = 255  # pure blue in BGR
    ppm = to_ppm(frame)
    assert ppm.startswith(b"P6 640 180 255 ")
    pixels = np.frombuffer(ppm[len(b"P6 640 180 255 "):], np.uint8).reshape(180, 640, 3)
    assert tuple(pixels[90, 320]) == (0, 0, 255)  # RGB order


def test_drawn_wheel_turns_with_the_wheel_percent():
    from src.ui.cockpit_gui import wheel_angle_deg

    assert [wheel_angle_deg(p) for p in (0, 25, 50, 100, 150)] == [-120.0, -60.0, 0.0, 120.0, 120.0]


def test_frame_slot_hands_each_new_frame_out_once():
    from src.ui.cockpit_gui import FrameSlot

    slot = FrameSlot()
    assert slot.take(0) == (None, 0)
    slot.put(np.zeros((1, 1, 3), np.uint8))
    frame, seen = slot.take(0)
    assert frame is not None and seen == 1 and slot.take(seen) == (None, 1)


# ------------------------------------------------------------------ the window itself
def _tk_display_available():
    try:
        import tkinter as tk

        root = tk.Tk()
        root.destroy()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _tk_display_available(), reason="Tk has no display here")
def test_simulate_gui_opens_runs_and_closes_with_the_car_stopped(tmp_path):
    """The window opens, the 1 s run is recorded and the window closes by itself. Starts in
    MANUAL, so the car does not move (only the first frames are checked: the window has the
    keyboard focus while it is open, so keys typed meanwhile would drive)."""
    out = tmp_path / "sim"
    assert main.main(["simulate", "--gui", "--duration", "1", "--track", "oval", "--out", str(out)]) == 0
    rows = (out / "log.csv").read_text(encoding="utf-8").splitlines()[1:]
    assert len(rows) >= 10, rows
    assert all(float(r.split(",")[3]) == 0.0 for r in rows[:5]), rows[:5]


@pytest.mark.skipif(not _tk_display_available() or not WHITE_TRACK.exists(),
                    reason="Tk has no display here, or videos/white_track.mp4 is not present")
def test_live_gui_dry_run_starts_stopped_and_logs_who_drove(tmp_path):
    out = tmp_path / "live"
    assert main.main(["live", "--gui", "--url", str(WHITE_TRACK), "--dry-run", "--max-frames", "15",
                      "--track-theme", "light", "--out", str(out)]) == 0
    rows = (out / "diagnostics.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].endswith(",mode") and len(rows) >= 6, rows
    col = rows[0].split(",").index("throttle_byte")
    first = [r.split(",") for r in rows[1:6]]
    assert all(r[col] == "0x80" and r[-1] == "MANUAL" for r in first), first  # MANUAL, stopped
    assert (out / "log.csv").exists()
