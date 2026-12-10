"""The ``--gui`` cockpit window (``live`` and ``simulate``): tkinter only, no extra packages.

Left: the overlay video (yellow lane, green arrow, HUD). Right: an animated steering wheel,
the speed bar, the real bytes, mode / lane / stream status, the throttle range (sliders,
-/+ buttons, keys), AUTO / MANUAL / E-STOP and hold-to-drive buttons.

Threads: tkinter must own the main thread, so the driving loop (frame -> lane -> command ->
car -> log) runs in a worker thread and this window polls it every 30 ms. All decisions are
in ``Cockpit`` (headless, ``cockpit.py``); this file only draws and forwards events.

Quitting (window X, Q / Esc, Ctrl+C in the terminal, or the run ending) always does, in order:
stop + center sent at once, the loop stops, its finally-block sends stop + center 10x and
closes the recording (DataLogger / ffmpeg), then the window closes.
"""

from __future__ import annotations

import math
import signal
import threading
import time
import tkinter as tk
from typing import Callable, Dict, Optional

import cv2
import numpy as np

from src.engine.autonomous_loop import AutonomousLoop, LoopStats
from src.interfaces.controller import Controller
from src.models.data_models import ControlCommand, DetectionResult
from src.ui.cockpit import AUTO, BYTE_MAX, BYTE_MIN, ESTOP, MANUAL, NUDGE_BYTES, Cockpit

VIDEO_WIDTH = 640
POLL_MS = 30
WHEEL_MAX_DEG = 120.0       # how far the drawn wheel turns at full lock
BG, PANEL, FG, DIM = "#14161a", "#1e2127", "#e8e8e8", "#9aa0a6"
REVERSE_COLOR = "#d9822b"   # MANUAL reverse: the REV indicator and the speed bar
BADGE_COLORS = {AUTO: "#2e9d4f", MANUAL: "#2f6fbf", ESTOP: "#d0342c"}


def to_ppm(frame_bgr: np.ndarray, width: int = VIDEO_WIDTH) -> bytes:
    """A BGR frame as binary PPM (what ``tk.PhotoImage(data=...)`` reads without Pillow)."""
    h, w = frame_bgr.shape[:2]
    if w != width:
        frame_bgr = cv2.resize(frame_bgr, (width, max(1, int(round(h * width / w)))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return b"P6 %d %d 255 " % (rgb.shape[1], rgb.shape[0]) + rgb.tobytes()


def wheel_angle_deg(wheel_percent: float) -> float:
    """Drawn wheel angle: 0 % (full left) = -120 deg, 50 % = 0, 100 % (full right) = +120 deg."""
    return (min(100.0, max(0.0, wheel_percent)) - 50.0) / 50.0 * WHEEL_MAX_DEG


class FrameSlot:
    """The newest overlay frame, handed from the driving loop to the window."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self.count = 0
        self._times: list = []

    def put(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame
            self.count += 1
            self._times = (self._times + [time.monotonic()])[-25:]

    def take(self, seen: int):
        """``(frame, count)`` if a frame newer than ``seen`` arrived, else ``(None, seen)``."""
        with self._lock:
            return (self._frame, self.count) if self.count != seen else (None, seen)

    def fps(self) -> Optional[float]:
        with self._lock:
            t = self._times
            return (len(t) - 1) / (t[-1] - t[0]) if len(t) >= 3 and t[-1] > t[0] else None


class _RestartOnAuto(Controller):
    """Resets the controller each time AUTO is entered: it starts from a standstill (start
    confirm, gentle speed-up) instead of with the state of what happened while driving by hand."""

    def __init__(self, inner: Controller, cockpit: Cockpit) -> None:
        self.inner, self.cockpit = inner, cockpit

    def compute_controls(self, detection: DetectionResult, dt: float) -> ControlCommand:
        if self.cockpit.take_auto_start():
            self.inner.reset()
        return self.inner.compute_controls(detection, dt)

    def reset(self) -> None:
        self.inner.reset()


class CockpitWindow:
    """Draws the cockpit and turns key / mouse events into ``Cockpit`` calls."""

    def __init__(self, root: tk.Tk, cockpit: Cockpit, slot: FrameSlot,
                 stream_stats: Optional[Callable[[], Dict]] = None, on_quit: Callable[[str], None] = lambda r: None) -> None:
        self.root, self.cockpit, self.slot = root, cockpit, slot
        self.stream_stats = stream_stats
        self.on_quit = on_quit
        self._seen = 0
        self._photo: Optional[tk.PhotoImage] = None
        self._angle = 0.0                      # drawn wheel angle (eases towards the command)
        self._syncing = False
        root.configure(bg=BG)
        root.minsize(980, 560)

        # ---- left: video
        self.video = tk.Label(root, bg="black", width=VIDEO_WIDTH, height=360, text="waiting for video ...",
                              fg=DIM, font=("Segoe UI", 12), compound="center")
        self.video.grid(row=0, column=0, padx=8, pady=8, sticky="n")

        # ---- right: instruments and controls
        panel = tk.Frame(root, bg=PANEL, padx=10, pady=8)
        panel.grid(row=0, column=1, padx=(0, 8), pady=8, sticky="ns")
        top = tk.Frame(panel, bg=PANEL)
        top.pack(fill="x")
        self.badge = tk.Label(top, text=MANUAL, fg="white", bg=BADGE_COLORS[MANUAL], width=8,
                              font=("Segoe UI", 15, "bold"))
        self.badge.pack(side="left")
        self.rev = tk.Label(top, text="", fg="white", bg=PANEL, width=4, font=("Segoe UI", 13, "bold"))
        self.rev.pack(side="left", padx=(6, 0))  # "REV" while the MANUAL reverse drives
        self.lane = tk.Label(top, text="LANE LOST", fg="white", bg="#8a2b26", width=11, font=("Segoe UI", 11, "bold"))
        self.lane.pack(side="right")

        self.wheel = tk.Canvas(panel, width=210, height=190, bg=PANEL, highlightthickness=0)
        self.wheel.pack(pady=(6, 0))
        self._build_wheel()

        self.speed_bar = tk.Canvas(panel, width=280, height=20, bg="#2b2f36", highlightthickness=0)
        self.speed_bar.pack(pady=(2, 0))
        self._bar = self.speed_bar.create_rectangle(0, 0, 0, 20, fill="#3fb950", width=0)
        self._bar_text = self.speed_bar.create_text(140, 10, text="Speed 0 %", fill="white", font=("Segoe UI", 9, "bold"))
        self.bytes = tk.Label(panel, text="", fg=FG, bg=PANEL, font=("Consolas", 11))
        self.bytes.pack(pady=(4, 0))
        self.stream = tk.Label(panel, text="", fg=DIM, bg=PANEL, font=("Consolas", 9))
        self.stream.pack()

        # throttle range
        self.range = tk.Label(panel, text="", fg=FG, bg=PANEL, font=("Consolas", 14, "bold"))
        self.range.pack(pady=(8, 2))
        self.max_scale = self._throttle_row(panel, "Max", lambda d: cockpit.nudge_max(d), self._on_max_scale)
        self.min_scale = self._throttle_row(panel, "Min", lambda d: cockpit.nudge_min(d), self._on_min_scale)
        if not cockpit.throttle_adjustable:
            for scale in (self.max_scale, self.min_scale):
                scale.configure(state="disabled")

        # modes
        modes = tk.Frame(panel, bg=PANEL)
        modes.pack(fill="x", pady=(8, 2))
        self._button(modes, "AUTO", cockpit.set_auto, BADGE_COLORS[AUTO]).pack(side="left", expand=True, fill="x", padx=2)
        self._button(modes, "MANUAL", cockpit.set_manual, BADGE_COLORS[MANUAL]).pack(side="left", expand=True, fill="x", padx=2)
        self._button(panel, "E-STOP  (Space)", cockpit.emergency_stop, BADGE_COLORS[ESTOP],
                     font=("Segoe UI", 14, "bold")).pack(fill="x", padx=2, pady=(2, 6))

        # hold-to-drive pad
        pad = tk.Frame(panel, bg=PANEL)
        pad.pack()
        for text, action, row, col in (("▲", "forward", 0, 1), ("◄", "left", 1, 0), ("►", "right", 1, 2),
                                       ("▼", "reverse", 2, 1)):  # reverse: MANUAL only
            b = tk.Label(pad, text=text, width=4, bg="#3a3f47", fg="white", font=("Segoe UI", 14, "bold"),
                         relief="raised", bd=2)
            b.grid(row=row, column=col, padx=2, pady=2)
            b.bind("<ButtonPress-1>", lambda e, a=action, w=b: (w.configure(relief="sunken"), cockpit.button_press(a)))
            b.bind("<ButtonRelease-1>", lambda e, a=action, w=b: (w.configure(relief="raised"), cockpit.button_release(a)))

        tk.Label(panel, justify="left", fg=DIM, bg=PANEL, font=("Consolas", 8), text=(
            "W/↑ drive  S/↓ reverse  A/← D/→ steer\n"
            "(hold; reverse only in MANUAL)\n"
            "M  AUTO↔MANUAL    Space  E-STOP\n"
            "+/= or ]  max +2    - or [  max -2\n"
            "Q / Esc  quit (stops the car)")).pack(pady=(6, 0))

        # keys: everywhere in the window; widgets that could take the focus route them here too
        root.bind_all("<KeyPress>", self._key_press)
        root.bind_all("<KeyRelease>", self._key_release)
        root.bind("<FocusOut>", self._focus_out)
        root.after(100, root.focus_force)

    # ------------------------------------------------------------------ widgets
    def _button(self, parent, text, command, color, font=("Segoe UI", 12, "bold")) -> tk.Button:
        b = tk.Button(parent, text=text, command=command, bg=color, fg="white", activebackground=color,
                      activeforeground="white", font=font, relief="flat", takefocus=0, padx=6, pady=3)
        self._route_keys(b)
        return b

    def _throttle_row(self, parent, name, nudge, on_scale) -> tk.Scale:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x")
        tk.Label(row, text=name, width=4, fg=FG, bg=PANEL, font=("Segoe UI", 10)).pack(side="left")
        self._button(row, "−", lambda: nudge(-NUDGE_BYTES), "#3a3f47", ("Segoe UI", 11, "bold")).pack(side="left")
        scale = tk.Scale(row, from_=BYTE_MIN, to=BYTE_MAX, orient="horizontal", showvalue=False, length=170,
                         command=on_scale, bg=PANEL, fg=FG, troughcolor="#2b2f36", highlightthickness=0, takefocus=0)
        scale.pack(side="left", padx=4)
        self._route_keys(scale)
        self._button(row, "+", lambda: nudge(+NUDGE_BYTES), "#3a3f47", ("Segoe UI", 11, "bold")).pack(side="left")
        return scale

    def _route_keys(self, widget: tk.Widget) -> None:
        """A focused button / slider must not act on Space or the arrow keys itself: our keys
        run instead and the widget's own key handling is skipped."""
        widget.bind("<KeyPress>", lambda e: (self._key_press(e), "break")[1])
        widget.bind("<KeyRelease>", lambda e: (self._key_release(e), "break")[1])

    def _build_wheel(self) -> None:
        c, cx, cy, r = self.wheel, 105, 95, 78
        self._wc = (cx, cy, r)
        c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#5b6270", width=16)
        c.create_oval(cx - 20, cy - 20, cx + 20, cy + 20, fill="#5b6270", outline="")
        self._spokes = [c.create_line(0, 0, 0, 0, fill="#5b6270", width=10, capstyle="round") for _ in range(3)]
        self._marker = c.create_line(0, 0, 0, 0, fill="#f2b632", width=10)
        self._wheel_text = c.create_text(cx, cy, text="50", fill="white", font=("Segoe UI", 10, "bold"))
        self._draw_wheel(0.0)

    def _draw_wheel(self, angle_deg: float) -> None:
        cx, cy, r = self._wc

        def at(deg: float, radius: float):
            a = math.radians(deg)  # clockwise from 12 o'clock (canvas y points down)
            return cx + radius * math.sin(a), cy - radius * math.cos(a)

        for item, spoke in zip(self._spokes, (90.0, 180.0, 270.0)):  # 3, 6 and 9 o'clock
            self.wheel.coords(item, *at(angle_deg + spoke, 20), *at(angle_deg + spoke, r))
        self.wheel.coords(self._marker, *at(angle_deg, r - 9), *at(angle_deg, r + 9))  # top center marker

    # ------------------------------------------------------------------ events
    def _key_press(self, event) -> None:
        self.cockpit.key_press(event.keysym)
        if self.cockpit.quit_requested:
            self.on_quit(self.cockpit.quit_reason or "quit")

    def _key_release(self, event) -> None:
        self.cockpit.key_release(event.keysym)

    def _focus_out(self, _event) -> None:
        # Fires for moves between widgets too: only a window that really lost the keyboard
        # (no key releases will come any more) lets go of the keys.
        def check() -> None:
            try:
                focused = self.root.focus_get()
            except (KeyError, tk.TclError):
                focused = None
            if focused is None:
                self.cockpit.release_all()
        self.root.after(50, check)

    def _on_max_scale(self, value) -> None:
        if not self._syncing:
            self.cockpit.set_throttle(max_throttle=int(float(value)))

    def _on_min_scale(self, value) -> None:
        if not self._syncing:
            self.cockpit.set_throttle(min_throttle=int(float(value)))

    # ------------------------------------------------------------------ drawing
    def refresh(self) -> None:
        frame, self._seen = self.slot.take(self._seen)
        if frame is not None:
            self._photo = tk.PhotoImage(data=to_ppm(frame), format="PPM")
            self.video.configure(image=self._photo, text="", width=self._photo.width(), height=self._photo.height())
        snap = self.cockpit.snapshot()
        self.badge.configure(text=snap.badge, bg=BADGE_COLORS[snap.badge])
        self.lane.configure(text="LANE LOCKED" if snap.lane_found else "LANE LOST",
                            bg="#2e7d46" if snap.lane_found else "#8a2b26")
        target = wheel_angle_deg(snap.wheel_percent)
        self._angle += (target - self._angle) * 0.35  # glide, do not jump
        self._draw_wheel(self._angle)
        self.wheel.itemconfigure(self._wheel_text, text=f"{snap.wheel_percent:.0f}%")
        width = int(round(280 * min(100.0, abs(snap.speed)) / 100.0))
        self.speed_bar.coords(self._bar, 0, 0, width, 20)
        self.speed_bar.itemconfigure(self._bar, fill=REVERSE_COLOR if snap.reversing else "#3fb950")
        self.speed_bar.itemconfigure(self._bar_text, text=(f"REVERSE {abs(snap.speed):.0f} %" if snap.reversing
                                                           else f"Speed {snap.speed:.0f} %"))
        self.rev.configure(text="REV" if snap.reversing else "", bg=REVERSE_COLOR if snap.reversing else PANEL)
        if snap.throttle_byte is not None:
            self.bytes.configure(text=f"Steer 0x{snap.steering_byte:02X}   Throttle 0x{snap.throttle_byte:02X}"
                                      + ("  REV" if snap.reversing else ""))
        fps, lag = self.slot.fps(), None
        if self.stream_stats is not None:
            st = self.stream_stats()
            fps = st.get("stream_fps") or fps
            lag = st.get("buffer_lag_ms")
        self.stream.configure(text=f"Video {fps or 0:.1f} fps" + ("" if lag is None else f"   Buffer +{lag:.0f} ms"))
        if snap.min_throttle is not None:
            self.range.configure(text=f"Throttle 0x{snap.min_throttle:02X} – 0x{snap.max_throttle:02X}")
            self._syncing = True
            try:
                if int(self.max_scale.get()) != snap.max_throttle:
                    self.max_scale.set(snap.max_throttle)
                if int(self.min_scale.get()) != snap.min_throttle:
                    self.min_scale.set(snap.min_throttle)
            finally:
                self._syncing = False

    def show_stopping(self, reason: str) -> None:
        self.video.configure(text=f"{reason}: car stopped, saving the recording ...", image="", fg="white")
        self._photo = None


def run_cockpit(loop: AutonomousLoop, cockpit: Cockpit, title: str = "Cockpit",
                max_frames: Optional[int] = None, stream_stats: Optional[Callable[[], Dict]] = None,
                release_source: Optional[Callable[[], None]] = None) -> LoopStats:
    """Run ``loop`` in a worker thread with the cockpit window in this (the main) thread.

    Wires the loop to the cockpit: the cockpit sends every command (``pilot``), the controller
    restarts when AUTO is entered, and the overlay goes to the window. Returns the loop's stats
    when the window has closed and the car is stopped; re-raises an error of the loop.
    """
    slot = FrameSlot()
    stop_event = threading.Event()
    loop.pilot = cockpit.drive
    loop.on_overlay = slot.put
    loop.stop_event = stop_event
    loop.controller = _RestartOnAuto(loop.controller, cockpit)
    result: Dict[str, object] = {}

    def work() -> None:
        try:
            result["stats"] = loop.run(max_frames)
        except BaseException as exc:  # shown in the main thread after the window closed
            result["error"] = exc

    root = tk.Tk()
    root.title(title)
    if root.tk.call("tk", "windowingsystem") == "x11":
        cockpit.release_delay_s = 0.06  # X11 auto-repeat sends release+press pairs
    state = {"quitting": None, "since": 0.0, "released": False, "sigint": False}

    def begin_quit(reason: str) -> None:
        if state["quitting"] is not None:
            if reason in ("window closed", "Ctrl+C"):  # asked twice: close without waiting more
                root.destroy()
            return
        state["quitting"], state["since"] = reason, time.monotonic()
        cockpit.request_quit(reason)  # stop + center NOW
        stop_event.set()
        window.show_stopping(reason)

    window = CockpitWindow(root, cockpit, slot, stream_stats, on_quit=begin_quit)
    root.protocol("WM_DELETE_WINDOW", lambda: begin_quit("window closed"))

    def poll() -> None:
        try:
            if state["sigint"]:
                state["sigint"] = False
                begin_quit("Ctrl+C")
            if state["quitting"] is None and cockpit.quit_requested:  # Q / Esc, or any other caller
                begin_quit(cockpit.quit_reason or "quit")
            cockpit.tick()
            if state["quitting"] is None:
                window.refresh()
                if not worker.is_alive():
                    begin_quit("run ended")
            elif not worker.is_alive():
                root.destroy()
                return
            elif (release_source is not None and not state["released"]
                  and time.monotonic() - state["since"] > 0.5):
                state["released"] = True
                release_source()  # the loop may wait for a frame of a stalled stream
        except tk.TclError:
            return  # window already gone
        root.after(POLL_MS, poll)

    def on_sigint(_signum, _frame) -> None:
        state["sigint"] = True  # handled in poll(): never block in a signal handler

    previous = None
    try:
        previous = signal.signal(signal.SIGINT, on_sigint)
    except ValueError:
        pass  # not the main thread (tests): Ctrl+C is not ours to catch
    worker = threading.Thread(target=work, name="driving-loop", daemon=True)
    try:
        worker.start()
        root.after(POLL_MS, poll)
        root.mainloop()
    finally:
        cockpit.request_quit(cockpit.quit_reason or "window closed")
        stop_event.set()
        worker.join(timeout=15.0)
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
        try:
            root.destroy()
        except tk.TclError:
            pass
    if "error" in result:
        raise result["error"]  # type: ignore[misc]
    return result.get("stats", loop.stats)  # type: ignore[return-value]
