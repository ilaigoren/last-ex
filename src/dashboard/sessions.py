"""Running sessions, seen from the web server: start the driving process, pass the page's messages on,
keep its newest picture and state for whoever is watching.

``Session`` is one ``worker.py`` process. ``DriveDesk`` owns the single driving session (the real car
*or* the simulator, never both: the car needs the computer to itself) and decides which browser tab
holds the controls. Overlay jobs have their own queue (``replays.py``), which the desk pauses while
the real car drives.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional

from src.dashboard.link import FRAME, JSON, WebSocket, pack_message, read_message
from src.dashboard.worker import ENV
from src.io.video_writer import _detached_from_ctrl_c
from src.runs.archive import REPO_ROOT

CONNECT_TIMEOUT_S = 60.0   # a cold start of Python + OpenCV on a busy laptop
QUIT_TIMEOUT_S = 40.0      # stop the car, finish the recording
LOG_LINES = 300


class BusyError(RuntimeError):
    """Something else is driving."""


class Session:
    """One driving process. ``changed`` is notified whenever there is something new to show."""

    def __init__(self, kind: str, spec: dict, on_end: Callable[["Session"], None] = lambda s: None) -> None:
        self.kind, self.spec, self.on_end = kind, spec, on_end
        self.id = secrets.token_hex(6)
        self.started_at = time.time()
        self.changed = threading.Condition()
        self.phase = "starting"          # starting -> running -> stopping -> ended
        self.info: dict = {}             # title, record, folder: from the "running" message
        self.state: Optional[dict] = None
        self.frame: Optional[bytes] = None
        self.frame_no = 0
        self.log: Deque[str] = deque(maxlen=LOG_LINES)
        self.log_no = 0
        self.code: Optional[int] = None
        self.error: Optional[str] = None
        self.reason = ""
        self._sock: Optional[socket.socket] = None
        self._send_lock = threading.Lock()
        self._unsent: List[dict] = []    # messages from before the process had connected
        self._stderr: Deque[str] = deque(maxlen=30)
        token = secrets.token_hex(16)
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.settimeout(CONNECT_TIMEOUT_S)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8",  # non-English folder names
               "PYTHONPATH": os.pathsep.join(filter(None, (str(REPO_ROOT), os.environ.get("PYTHONPATH")))),
               ENV: json.dumps({**spec, "kind": kind, "port": self._listener.getsockname()[1], "token": token})}
        # Its own process group: Ctrl+C in the server's terminal ends the session through close().
        self.process = subprocess.Popen([sys.executable, "-m", "src.dashboard.worker"], env=env,
                                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                        encoding="utf-8", errors="replace", **_detached_from_ctrl_c())
        threading.Thread(target=lambda: self._stderr.extend(self.process.stderr), daemon=True).start()
        self._thread = threading.Thread(target=self._run, args=(token,), name=f"session-{kind}", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ the process
    def _run(self, token: str) -> None:
        try:
            stream = self._connect(token)
            while stream is not None and (message := read_message(stream)) is not None:
                self._receive(*message)
            self.process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if self.process.poll() is None:
                self.process.kill()
            code = self.process.wait()
            self._listener.close()
            with self._send_lock:
                if self._sock is not None:
                    self._sock.close()
            with self.changed:
                if self.code is None:  # it died without saying why
                    self.code = code if code else 1
                    lines = [line.strip() for line in list(self._stderr) if line.strip()]
                    self.error = self.error or (lines[-1] if lines else "the driving process ended unexpectedly")
                self.phase = "ended"
                self.changed.notify_all()
            self.on_end(self)

    def _connect(self, token: str):
        self._listener.settimeout(0.2)
        deadline = time.monotonic() + CONNECT_TIMEOUT_S
        while time.monotonic() < deadline and self.process.poll() is None:
            try:
                sock, _ = self._listener.accept()
            except (TimeoutError, socket.timeout):
                continue
            sock.settimeout(5)
            stream = sock.makefile("rb")
            hello = read_message(stream)
            if hello is None or hello[0] != JSON or not secrets.compare_digest(str(hello[1].get("token")), token):
                sock.close()  # some other local program
                continue
            sock.settimeout(None)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._send_lock:
                self._sock = sock
                for message in self._unsent:
                    sock.sendall(pack_message(JSON, message))
                self._unsent.clear()
            return stream
        return None

    def _receive(self, kind: bytes, data) -> None:
        with self.changed:
            if kind == FRAME:
                self.frame, self.frame_no = data, self.frame_no + 1
            elif data["type"] == "state":
                self.state = data
                if self.phase != "ended":
                    self.phase = data["phase"]
            elif data["type"] == "log":
                self.log.append(data["line"])
                self.log_no += 1
            elif data["type"] == "running":
                self.info = data
                self.phase = "running"
            elif data["type"] == "exit":
                self.code, self.error, self.reason = data["code"], data["error"], data["reason"]
            self.changed.notify_all()

    # ------------------------------------------------------------------ control
    def send(self, message: dict) -> None:
        with self._send_lock:
            if self._sock is None:
                if self.alive:
                    self._unsent.append(message)
                return
            try:
                self._sock.sendall(pack_message(JSON, message))
            except OSError:
                pass  # it has ended; _run() notices

    @property
    def alive(self) -> bool:
        return self.phase != "ended"

    def quit(self, why: str = "", timeout: float = QUIT_TIMEOUT_S) -> None:
        """Ask it to stop the car and finish the recording; kill it only if it does not."""
        self.send({"t": "quit", "why": why})

        def insist() -> None:
            self._thread.join(timeout)
            if self._thread.is_alive() and self.process.poll() is None:
                self.process.kill()

        threading.Thread(target=insist, daemon=True).start()

    def join(self, timeout: Optional[float] = None) -> bool:
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def lines_after(self, seen: int) -> List[str]:
        """Log lines newer than line number ``seen`` (call with ``changed`` held)."""
        new = min(self.log_no - seen, len(self.log))
        return list(self.log)[-new:] if new > 0 else []

    def public(self) -> dict:
        return {"id": self.id, "kind": self.kind, "phase": self.phase, "started_at": self.started_at,
                "title": self.info.get("title"), "record": self.info.get("record"), "code": self.code,
                "error": self.error, "reason": self.reason, "about": self.spec.get("about", {})}


class Viewer:
    """One browser tab on a WebSocket: sends it the newest state, and the newest picture once it has
    shown the last one, so a slow tab sees fewer pictures but never old ones."""

    def __init__(self, socket_: WebSocket, tab: str = "") -> None:
        self.ws, self.tab = socket_, tab
        self.wants_frame = True
        self._session: Optional[Session] = None
        self._seen = {"state": None, "frame": 0, "log": 0, "phase": None}

    def step(self, session: Optional[Session], extra: dict, timeout: float = 0.25) -> None:
        """Wait for news about ``session`` and send it (one round of the tab's writer thread)."""
        if session is not self._session:
            self._session, self._seen = session, {"state": None, "frame": 0, "log": 0, "phase": None}
            self.wants_frame = True
        if session is None:
            self.ws.send({"type": "idle", **extra})
            time.sleep(timeout)
            return
        seen = self._seen

        def news() -> bool:
            return (session.state is not seen["state"] or session.log_no != seen["log"]
                    or session.phase != seen["phase"] or (self.wants_frame and session.frame_no != seen["frame"]))

        with session.changed:
            session.changed.wait_for(news, timeout)
            message = {"type": "session", "session": session.public(), "state": session.state,
                       "log": session.lines_after(seen["log"]), **extra}
            frame = session.frame if self.wants_frame and session.frame_no != seen["frame"] else None
            seen.update(state=session.state, log=session.log_no, phase=session.phase)
            if frame is not None:
                seen["frame"] = session.frame_no
        self.ws.send(message)
        if frame is not None:
            self.wants_frame = False
            self.ws.send(frame)


class DriveDesk:
    """The one driving session, and which tab drives it."""

    def __init__(self, on_car: Callable[[bool], None] = lambda driving: None) -> None:
        self.session: Optional[Session] = None  # the running one, or the last one (phase "ended")
        self.on_car = on_car                    # the real car starts / stops needing the computer
        self.controller = ""                    # the tab (its id) that holds the controls
        self._viewers: Dict[WebSocket, Viewer] = {}
        self._lock = threading.RLock()

    def start(self, kind: str, spec: dict, tab: str) -> Session:
        with self._lock:
            if self.session is not None and self.session.alive:
                what = "simulator" if self.session.kind == "sim" else "real car"
                raise BusyError(f"the {what} is still running: end that session first")
            self.controller = tab
            if kind != "sim":
                self.on_car(True)
            try:
                self.session = Session(kind, spec, self._ended)
            except BaseException:
                if kind != "sim":
                    self.on_car(False)
                raise
            return self.session

    def _ended(self, session: Session) -> None:
        if session.kind != "sim":
            self.on_car(False)

    def end(self, why: str = "ended from the page") -> None:
        session = self.session
        if session is not None and session.alive:
            session.quit(why)

    def close(self) -> None:
        """The web server is stopping: wait until the car stands and the recording is saved."""
        session = self.session
        if session is not None and session.alive:
            session.quit("the web server was stopped")
            session.join(QUIT_TIMEOUT_S + 5)

    # ------------------------------------------------------------------ browser tabs
    def attach(self, ws: WebSocket, tab: str) -> None:
        """Serve one tab until it closes (blocks: runs in the connection's own thread)."""
        viewer = Viewer(ws, tab)
        with self._lock:
            self._viewers[ws] = viewer
            if not self._driver_present(but=ws):
                self.controller = tab
        writer = threading.Thread(target=self._write, args=(viewer,), daemon=True)
        writer.start()
        try:
            while (message := ws.receive()) is not None:
                self._from_tab(viewer, message)
        finally:
            ws.closed = True
            with self._lock:
                del self._viewers[ws]
                gone = tab == self.controller and not any(v.tab == tab for v in self._viewers.values())
            if gone and self.session is not None:
                self.session.send({"t": "gone"})

    def _driver_present(self, but: Optional[WebSocket] = None) -> bool:
        return any(v.tab == self.controller for ws, v in self._viewers.items() if ws is not but)

    def _write(self, viewer: Viewer) -> None:
        while not viewer.ws.closed:
            viewer.step(self.session, {"driver": viewer.tab == self.controller})

    def _from_tab(self, viewer: Viewer, message: dict) -> None:
        kind, session = message.get("t"), self.session
        if kind == "frame":
            viewer.wants_frame = True
            return
        if kind == "take":
            with self._lock:
                self.controller = viewer.tab
            if session is not None:
                session.send({"t": "release"})  # whatever the other tab was holding
            return
        if session is None or not session.alive:
            return
        if kind == "estop" or viewer.tab == self.controller:  # anyone may stop the car
            session.send(message)
