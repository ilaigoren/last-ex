"""The process that drives, one per session: ``python -m src.dashboard.worker`` (started by ``sessions.py``).

The website never runs a driving loop inside the web server: serving pages and videos must not cost
the car a millisecond. Each session (real car, simulator, video overlay) is this program in its own
process, connected to the server by a loopback socket.

**The real car** runs the ordinary command, ``python main.py live --gui ...``, unchanged: same
detector, controller, byte mapping, dead-man switch, recording and archive. ``main.cmd_live`` hands
the finished loop to ``cockpit_gui.run_cockpit``; here that one function is replaced by
``WebCockpit.run``, which does what the Tk window did (same ``Cockpit`` class, same order when
quitting) with a web page at the other end. A **video overlay** is likewise ``main.py video-overlay``
with its loop paced and watched. Only the **simulator** is put together here, to give it colours,
a map and a restart button.

Losing the page is treated like letting go of the controls (``WebCockpit.watch``):

* a held drive key without a sign of life from the page for 0.6 s: released (stop);
* AUTO without one for 2 s, or the page closed: E-STOP;
* nobody back within 30 s, or the web server gone: the run ends and the recording is saved.
"""

from __future__ import annotations

import _thread
import io
import json
import os
import queue
import signal
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional

import cv2
import numpy as np

from src.dashboard.link import FRAME, JSON, pack_message, read_message
from src.engine.autonomous_loop import AutonomousLoop, LoopStats
from src.interfaces.lane_detector import LaneDetector
from src.interfaces.video_source import VideoSource
from src.models.data_models import ControlCommand, DetectionResult, FramePacket
from src.ui.cockpit import AUTO, DRIVE_ACTIONS, DRIVE_KEYS, ESTOP, Cockpit

ENV = "EX4_SESSION"         # JSON: port, token, kind, and the kind's own settings
VIEW_WIDTH = 960            # the picture sent to the page
VIEW_FPS = 30.0
JPEG_QUALITY = 80
POLL_S = 0.03
HELD_TIMEOUT_S = 0.6
AUTO_TIMEOUT_S = 2.0
ABANDONED_S = 30.0
PACES = (0.25, 0.5, 1.0, 2.0, 0.0)  # x the video's own speed; 0 = as fast as the computer can


class Link:
    """Everything this process tells the server goes out from one background thread, so the driving
    loop never waits for a socket. Pictures and states are latest-only; log lines are all kept."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._cond = threading.Condition()
        self._events: Deque[dict] = deque()
        self._state: Optional[dict] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_due = 0.0
        self._closing = False
        self.lines: Deque[str] = deque(maxlen=200)
        self._thread = threading.Thread(target=self._sender, name="link", daemon=True)
        self._thread.start()

    def event(self, data: dict) -> None:
        with self._cond:
            self._events.append(data)
            self._cond.notify()

    def log(self, line: str) -> None:
        self.lines.append(line)
        self.event({"type": "log", "line": line})

    def state(self, data: dict) -> None:
        with self._cond:
            self._state = data
            self._cond.notify()

    def frame(self, image: np.ndarray) -> None:
        with self._cond:
            self._frame = image
            self._cond.notify()

    def _sender(self) -> None:
        while True:
            with self._cond:
                now = time.monotonic()
                frame_ready = self._frame is not None and now >= self._frame_due
                if not (self._events or self._state or frame_ready):
                    if self._closing:
                        return
                    self._cond.wait(None if self._frame is None else max(0.001, self._frame_due - now))
                    continue
                events, self._events = list(self._events), deque()
                state, self._state = self._state, None
                frame = None
                if frame_ready:
                    frame, self._frame = self._frame, None
                    self._frame_due = now + 1.0 / VIEW_FPS
            out = b"".join(pack_message(JSON, e) for e in events + ([state] if state else []))
            try:
                if out:
                    self._sock.sendall(out)
                if frame is not None:
                    self._sock.sendall(pack_message(FRAME, encode(frame)))
            except OSError:
                return  # the reader notices too and ends the run

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._frame_due = 0.0
            self._cond.notify()
        self._thread.join(timeout=3.0)


def encode(frame: np.ndarray) -> bytes:
    h, w = frame.shape[:2]
    if w > VIEW_WIDTH:
        frame = cv2.resize(frame, (VIEW_WIDTH, round(h * VIEW_WIDTH / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


class LogStream(io.TextIOBase):
    """``print`` -> the page's log."""

    def __init__(self, link: Link) -> None:
        self.link, self._part = link, ""

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        *lines, self._part = (self._part + text).split("\n")
        for line in lines:
            if line.strip():
                self.link.log(line.rstrip())
        return len(text)


class PacedSource(VideoSource):
    """Another source's frames at ``pace`` x its own frame rate, with pause. For recordings and the
    simulator only: the real car's camera sets its own pace."""

    def __init__(self, inner: VideoSource, pace: float = 1.0) -> None:
        self.inner = inner
        self.pace = pace
        self.paused: set = set()   # why: "page" (the button), "car" (the real car is driving)
        self.stopping = threading.Event()
        self._next = 0.0

    def read_frame(self) -> Optional[FramePacket]:
        while self.paused and not self.stopping.wait(0.02):
            self._next = 0.0
        if self.stopping.is_set():
            return None
        pace = self.pace
        if pace > 0:
            period = 1.0 / (max(self.inner.get_fps(), 1.0) * pace)
            now = time.monotonic()
            if now - self._next > 5 * period:
                self._next = now  # first frame, or far behind: restart the schedule
            elif self._next > now:
                time.sleep(min(self._next - now, 0.5))
            self._next += period
        return self.inner.read_frame()

    def get_fps(self) -> float:
        return self.inner.get_fps()

    def is_active(self) -> bool:
        return self.inner.is_active()

    def release(self) -> None:
        self.stopping.set()
        self.inner.release()


def lane_state(detection: Optional[DetectionResult], command: Optional[ControlCommand]) -> dict:
    if detection is None:
        return {"found": False, "offset": None, "ahead": None, "confidence": None, "turn": None,
                "wheel": 50.0, "speed": 0.0}
    return {"found": bool(detection.found), "offset": round(float(detection.offset), 3),
            "ahead": round(float(detection.lookahead_offset), 3), "confidence": round(float(detection.confidence), 2),
            "turn": round(float(detection.curvature), 3),
            "wheel": round(command.wheel_percent, 1), "speed": round(command.speed, 1)}


# ------------------------------------------------------------------ driving: the car and the simulator
class WebCockpit:
    """Stands in for the Tk window: same ``Cockpit``, driven by the page's messages."""

    def __init__(self, link: Link, extra: Callable[[], dict] = dict,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.link, self.extra, self.clock = link, extra, clock
        self.cockpit: Optional[Cockpit] = None
        self.quit_asked: Optional[str] = None
        self.handlers: Dict[str, Callable[[dict], None]] = {}  # the simulator's own messages
        self.note = ""                       # why the car was stopped for the driver
        self._latest = (None, None)
        self._alive = clock()

    # ------------------------------------------------------------------ from the page (link reader thread)
    def message(self, m: dict) -> None:
        kind, c = m.get("t"), self.cockpit
        if kind == "quit":
            self.quit(str(m.get("why") or "ended from the page"))
            return
        if kind == "estop":                  # from any page, also one that is only watching
            if c is not None:
                c.emergency_stop()
            return
        if kind == "gone":
            self._lost("the page was closed")
            return
        self._alive = self.clock()
        if c is None or kind == "hb":
            return
        if kind == "key" and m.get("k") in DRIVE_KEYS:
            (c.key_press if m.get("down") else c.key_release)(m["k"])
        elif kind == "button" and m.get("a") in DRIVE_ACTIONS:
            (c.button_press if m.get("down") else c.button_release)(m["a"])
        elif kind == "release":
            c.release_all()
        elif kind == "auto":
            c.set_auto()
        elif kind == "manual":
            c.set_manual()
        elif kind == "toggle":
            c.toggle_mode()
        elif kind == "throttle":
            limits = {k: v for k, v in (("min_throttle", m.get("min")), ("max_throttle", m.get("max")))
                      if isinstance(v, int) and not isinstance(v, bool)}
            if limits:
                c.set_throttle(**limits)
        elif kind == "nudge" and m.get("d") in (-2, -1, 1, 2):
            (c.nudge_min if m.get("which") == "min" else c.nudge_max)(m["d"])
        elif kind in self.handlers:
            self.handlers[kind](m)
            return
        else:
            return
        self.note = ""

    def quit(self, reason: str) -> None:
        if self.quit_asked is None:
            self.quit_asked = reason
        if self.cockpit is not None:
            self.cockpit.request_quit(reason)

    def _lost(self, reason: str) -> None:
        c = self.cockpit
        if c is not None and (c.mode == AUTO or c.snapshot().held):
            c.emergency_stop()
            self.note = f"E-STOP: {reason}"

    def watch(self) -> None:
        """Called every 30 ms: is the page still there?"""
        c, silent = self.cockpit, self.clock() - self._alive
        if silent > ABANDONED_S:
            self.quit("nobody at the controls")
        elif silent > AUTO_TIMEOUT_S:
            self._lost("the page stopped answering")
        elif silent > HELD_TIMEOUT_S and c.mode != AUTO and c.snapshot().held:
            c.release_all()

    # ------------------------------------------------------------------ instead of cockpit_gui.run_cockpit
    def run(self, loop: AutonomousLoop, cockpit: Cockpit, title: str = "", max_frames: Optional[int] = None,
            stream_stats: Optional[Callable[[], Dict]] = None,
            release_source: Optional[Callable[[], None]] = None) -> LoopStats:
        from src.ui.cockpit_gui import FrameSlot, _RestartOnAuto
        stop = threading.Event()
        shown = FrameSlot()  # for its fps

        def pilot(command: ControlCommand, detection: DetectionResult) -> ControlCommand:
            sent = cockpit.drive(command, detection)
            self._latest = (detection, sent)
            return sent

        def on_overlay(frame: np.ndarray) -> None:
            shown.put(frame)
            self.link.frame(frame)

        loop.pilot, loop.on_overlay, loop.stop_event = pilot, on_overlay, stop
        loop.controller = _RestartOnAuto(loop.controller, cockpit)
        result: dict = {}

        def work() -> None:
            try:
                result["stats"] = loop.run(max_frames)
            except BaseException as exc:  # raised again below, once the car is stopped
                result["error"] = exc

        folder = loop.logger.output_dir if loop.logger is not None else None
        self.link.event({"type": "running", "title": title, "record": folder.name if folder else None,
                         "folder": str(folder) if folder else None})
        self._alive = self.clock()
        self.cockpit = cockpit
        if self.quit_asked:  # cancelled while it was still connecting
            cockpit.request_quit(self.quit_asked)
        worker = threading.Thread(target=work, name="driving-loop", daemon=True)
        worker.start()
        quitting, released = None, False
        try:
            while worker.is_alive():
                cockpit.tick()
                if quitting is None:
                    self.watch()
                    if cockpit.quit_requested:
                        quitting = time.monotonic()
                        stop.set()
                elif release_source is not None and not released and time.monotonic() - quitting > 0.5:
                    released = True
                    release_source()  # the loop may wait for a frame of a stalled stream
                self.link.state(self._state(loop, shown.fps(), stream_stats, quitting is not None))
                worker.join(POLL_S)
        finally:
            cockpit.request_quit(cockpit.quit_reason or "run ended")
            stop.set()
            worker.join(timeout=15.0)
            self.link.state(self._state(loop, None, None, True))
        if "error" in result:
            raise result["error"]
        return result.get("stats", loop.stats)

    def _state(self, loop: AutonomousLoop, fps, stream_stats, stopping: bool) -> dict:
        s = self.cockpit.snapshot()
        stream = stream_stats() if stream_stats is not None else {}
        timing = loop.timing
        return {"type": "state", "phase": "stopping" if stopping else "running", "mode": s.badge,
                "wheel": round(s.wheel_percent, 1), "speed": round(s.speed, 1), "reversing": s.reversing,
                "steering_byte": s.steering_byte, "throttle_byte": s.throttle_byte,
                "min": s.min_throttle, "max": s.max_throttle, "held": list(s.held),
                "estop": s.badge == ESTOP, "note": self.note, "frames": loop.stats.frames,
                "lost": loop.stats.lost_frames, "fps": round(stream.get("stream_fps") or fps or 0.0, 1),
                "frame_age_ms": stream.get("frame_age_ms"), "buffer_lag_ms": stream.get("buffer_lag_ms"),
                "vision_ms": timing.get("vision_ms"), "pc_latency_ms": timing.get("pc_latency_ms"),
                "watchdog_stops": getattr(self.cockpit.actuator, "watchdog_stops", None),
                "lane": lane_state(*self._latest), **self.extra()}


def run_car(link: Link, desk: WebCockpit, argv: List[str]) -> int:
    """``python main.py live --gui ...`` with the page in place of the Tk window."""
    import main
    import src.ui.cockpit_gui as cockpit_gui
    cockpit_gui.run_cockpit = desk.run  # looked up by main.cmd_live when the loop is ready
    return main.main(argv)


# ------------------------------------------------------------------ the simulator
class ThemedDetector(LaneDetector):
    """The lane detector, rebuilt for another track theme when the camera is shown other colours."""

    def __init__(self) -> None:
        from src.vision.cv_lane_detector import CVLaneDetector, LaneDetectorConfig
        self._make = lambda theme: CVLaneDetector(LaneDetectorConfig().with_theme(theme))
        self.theme = "dark"
        self._inner = self._make(self.theme)

    def look_for(self, theme: str) -> None:
        if theme != self.theme:
            self.theme, self._inner = theme, self._make(theme)

    def detect(self, frame: np.ndarray) -> DetectionResult:
        return self._inner.detect(frame)


class SimDiagnostics:
    """``diagnostics.csv`` of a simulated drive, with who drove (as in live mode)."""

    COLUMNS = ("time", "frame", "found", "confidence", "offset", "lookahead", "curvature", "wheel", "speed",
               "steering_byte", "throttle_byte", "vision_ms", "control_ms", "mode")

    def __init__(self, path: Path, cockpit: Cockpit, timing: Callable[[], dict]) -> None:
        self._file = open(path, "w", encoding="utf-8", newline="")
        self._file.write(",".join(self.COLUMNS) + "\n")
        self.cockpit, self.timing = cockpit, timing

    def __call__(self, packet: FramePacket, d: DetectionResult, c: ControlCommand) -> None:
        steering, throttle = self.cockpit.actuator.last_bytes
        t = self.timing()
        self._file.write(f"{packet.timestamp:.3f},{packet.index},{int(d.found)},{d.confidence:.2f},{d.offset:.3f},"
                         f"{d.lookahead_offset:.3f},{d.curvature:.3f},{c.wheel_percent:.1f},{c.speed:.1f},"
                         f"{steering:#04x},{throttle:#04x},{t.get('vision_ms', 0):.2f},{t.get('control_ms', 0):.2f},"
                         f"{self.cockpit.badge}\n")

    def close(self) -> None:
        self._file.close()


def run_sim(link: Link, desk: WebCockpit, opts: dict) -> int:
    from src.actuators.actuators import ByteMappedSimActuator
    from src.control.pid_controller import PIDController
    from src.engine.benchmark import Scenario, make_simulator
    from src.io.data_logger import DataLogger
    from src.io.video_sources import SimVideoSource
    from src.runs import archive
    from src.simulation.palette import ColorSimulator, Palette, SkinRenderer

    base = make_simulator(Scenario(opts["track"], opts["duration"], noise=opts["noise"], seed=opts["seed"]))
    sim = ColorSimulator(base.track, noise=base.noise)
    detector = ThemedDetector()
    actuator = ByteMappedSimActuator(sim)
    cockpit = Cockpit(actuator)  # starts in MANUAL, stopped
    restart = threading.Event()
    colours: "queue.Queue[dict]" = queue.Queue()

    def paint(wanted: dict) -> None:
        palette = Palette.from_dict(wanted.get("palette"))
        sees = bool(wanted.get("camera_sees"))
        sim.paint(palette, sees)
        detector.look_for(palette.theme if sees else "dark")

    class Arena(SimVideoSource):
        """Timestamps run on over a restart, so log.csv and the videos stay one recording."""

        def read_frame(self) -> Optional[FramePacket]:
            if not self._active or self._index >= round(self.duration_s * self._fps):
                self._active = False
                return None
            if restart.is_set():
                restart.clear()
                auto = cockpit.mode == AUTO
                cockpit.set_manual()     # stop, and in AUTO start the controller from a standstill
                sim.reset()
                if auto:
                    cockpit.set_auto()
            elif self._index > 0:
                sim.step(1.0 / self._fps)
            packet = FramePacket(sim.render(), self._index, self._index / self._fps)
            self._index += 1
            return packet

    def painter() -> None:
        while True:
            wanted = colours.get()
            while not colours.empty():  # dragging a colour picker sends many: only the last counts
                wanted = colours.get()
            try:
                paint(wanted)
            except ValueError as exc:
                link.log(f"colours not changed: {exc}")

    paint(opts)
    threading.Thread(target=painter, daemon=True).start()
    source = PacedSource(Arena(sim, opts["duration"]))
    started, folder, logger, diagnostics = archive.now(), None, None, None
    if opts["record"]:
        replays = Path(opts["replays_dir"])
        folder = replays / archive.make_run_id(started, f"sim-{opts['track']}", None, replays)
        logger = DataLogger(str(folder), fps=sim.camera.fps)
        diagnostics = SimDiagnostics(folder / "diagnostics.csv", cockpit, lambda: loop.timing)
    loop = AutonomousLoop(source, detector, PIDController(), actuator, SkinRenderer(sim), logger,
                          on_frame=diagnostics, hud=lambda: [f"Mode {cockpit.badge}"])

    def pause(m: dict) -> None:
        if m.get("on"):
            cockpit.set_manual()
            source.paused.add("page")
        else:
            source.paused.discard("page")

    desk.handlers.update(restart=lambda m: restart.set(), pause=pause, colours=colours.put)

    def sim_state() -> dict:
        s, st = sim.state, sim.stats
        return {"sim": {"x": round(s.x, 3), "y": round(s.y, 3), "yaw": round(s.yaw, 3), "mps": round(s.speed, 2),
                        "off": sim.is_off_track, "lateral_cm": round(sim.lateral_error * 100, 1), "laps": st.laps,
                        "clean": st.clean_laps, "lap_times": [round(t, 2) for t in st.lap_times_s[-6:]],
                        "best": round(min(st.lap_times_s), 2) if st.lap_times_s else None,
                        "progress": round(max(0.0, st.progress_m / sim.track.length - st.laps), 3),
                        "off_events": st.off_track_events, "time": round(st.time_s, 1),
                        "paused": bool(source.paused)}}

    desk.extra = sim_state
    try:
        stats = desk.run(loop, cockpit, title=f"Simulator: {opts['track']}", release_source=source.release)
    finally:
        if diagnostics is not None:
            diagnostics.close()
    st = sim.stats
    link.log(f"{stats.frames} frames, {st.laps} laps ({st.clean_laps} clean), off the track {st.off_track_events} times")
    if folder is not None:
        fps = sim.camera.fps
        archive.write_meta(folder, {
            **archive.base_meta(folder.name, folder), "status": "finished", "started_at": archive.iso(started),
            "ended_at": archive.iso(archive.now()), "duration_s": round(stats.frames / fps, 1), "video_fps": fps,
            "flags": {"track_theme": detector.theme}, "summary": archive.compute_summary(folder, fps),
            "sim": {"track": opts["track"], "noise": opts["noise"], "seed": opts["seed"], "laps": st.laps,
                    "clean_laps": st.clean_laps, "lap_times_s": [round(t, 2) for t in st.lap_times_s],
                    "off_track_events": st.off_track_events}})
    return 0


# ------------------------------------------------------------------ video overlay
class VideoJob:
    """``python main.py video-overlay ...``, watched while it draws."""

    def __init__(self, link: Link, pace: float, total: Optional[int]) -> None:
        self.link, self.pace, self.total = link, pace, total
        self.source: Optional[PacedSource] = None
        self.paused: set = set()
        self.stop = threading.Event()

    def message(self, m: dict) -> None:
        kind = m.get("t")
        if kind == "quit":
            self.stop.set()
            if self.source is not None:
                self.source.stopping.set()
        elif kind == "pause":
            (self.paused.add if m.get("on") else self.paused.discard)(m.get("why", "page"))
        elif kind == "pace" and m.get("pace") in PACES:
            self.pace = m["pace"]
            if self.source is not None:
                self.source.pace = self.pace
        self._tell()

    def _tell(self, lane: Optional[dict] = None, frame: int = 0) -> None:
        if lane is not None:
            self._last = {"lane": lane, "frame": frame}
        self.link.state({"type": "state", "phase": "running", "total": self.total, "pace": self.pace,
                         "paused": sorted(self.paused), **getattr(self, "_last", {"lane": None, "frame": 0})})

    def run(self, argv: List[str]) -> int:
        import main
        job = self

        class WatchedLoop(AutonomousLoop):
            def __init__(self, source: VideoSource, *args, **kwargs) -> None:
                job.source = PacedSource(source, job.pace)
                job.source.paused = job.paused
                super().__init__(job.source, *args, **kwargs)
                self.stop_event = job.stop
                self.on_overlay = job.link.frame
                write_row = self.on_frame

                def on_frame(packet, detection, command) -> None:
                    if write_row is not None:
                        write_row(packet, detection, command)
                    job._tell(lane_state(detection, command), packet.index + 1)

                self.on_frame = on_frame

        main.AutonomousLoop = WatchedLoop
        return main.main(argv)


# ------------------------------------------------------------------ entry point
def run_session() -> int:
    spec = json.loads(os.environ.pop(ENV))
    sock = socket.create_connection(("127.0.0.1", spec["port"]), timeout=10)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.sendall(pack_message(JSON, {"type": "hello", "token": spec["token"]}))
    link = Link(sock)
    sys.stdout = sys.stderr = LogStream(link)  # type: ignore[assignment]
    signal.signal(signal.SIGINT, signal.default_int_handler)
    desk = WebCockpit(link)
    job = VideoJob(link, spec.get("pace", 0.0), spec.get("total")) if spec["kind"] == "video" else None

    def reader() -> None:
        stream = sock.makefile("rb")
        while (message := read_message(stream)) is not None:
            data = message[1]
            if spec["kind"] == "test":          # the hardware self-test has no cockpit: Ctrl+C stops it
                if data.get("t") in ("quit", "estop", "gone"):
                    _thread.interrupt_main()
                continue
            try:
                (job or desk).message(data)
            except Exception as exc:  # a message must never end the thread that hears the E-STOP
                link.log(f"ignored a message: {exc}")
        if spec["kind"] == "test":
            _thread.interrupt_main()
        else:
            (job or desk).message({"t": "quit", "why": "the web server is gone"})

    threading.Thread(target=reader, name="link-reader", daemon=True).start()
    code, error = 1, None
    try:
        if spec["kind"] == "sim":
            code = run_sim(link, desk, spec["options"])
        elif spec["kind"] == "video":
            code = job.run(spec["argv"])
        elif spec["kind"] == "test":
            import main
            link.event({"type": "running", "title": "Hardware self-test"})
            code = main.main(spec["argv"])
        else:
            code = run_car(link, desk, spec["argv"])
    except (Exception, SystemExit) as exc:
        error = str(exc) or exc.__class__.__name__
        link.log(f"error: {error}")
    if code not in (0, 130) and error is None:
        error = (link.lines[-1] if link.lines else "it ended without a message").removeprefix("error: ")
    link.event({"type": "exit", "code": code, "error": error,
                "reason": desk.quit_asked or (desk.cockpit.quit_reason if desk.cockpit else "")})
    link.close()
    return code


if __name__ == "__main__":
    sys.exit(run_session())
