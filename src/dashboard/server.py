"""The web app's HTTP server: Python standard library only, bound to localhost by default.

Pages: ``/`` (the app) and ``/static/*``; nothing is ever loaded from the internet, because the laptop
has none while it is on the car's WiFi. JSON API (``<id>`` = a run folder name; ``_live`` = an
unarchived ``outputs/live`` session, read-only until imported)::

  Driving (this computer only)
    GET    /api/setup                             start speed, rehearsals, tracks, palettes, WiFi
    GET    /api/track?name=random:7               a track's outline, for its map
    POST   /api/drive/sim                         start the simulator
    POST   /api/drive/car                         start the real car (or a rehearsal: no car, no packets)
    POST   /api/drive/test                        the hardware self-test, wheels off the ground
    POST   /api/drive/end                         stop the car, finish the recording, end the session
    WS     /ws/drive?tab=<id>                     the cockpit: state + pictures out, controls in
  Video overlay
    GET    /api/replays                           overlays and simulator recordings, jobs with progress
    PUT    /api/replays?name=<v.mp4>&theme=&camera=&pace=  upload a video (raw body) and draw on it
    DELETE /api/replays/<id>                      cancel + delete
    WS     /ws/replays/<id>                       the pictures of a running job; pause / pace in
  Runs
    GET    /api/runs                              runs + KPIs, the unarchived live session, ffmpeg
    GET    /api/runs/<id>                         run_meta.json + files + fps
    GET    /api/runs/<id>/telemetry               per-frame columns + events
    GET    /api/runs/<id>/summary.md              Markdown analysis summary
    GET    /api/access                            may this device use the website; is it the computer itself
    POST   /api/pair                              {"code": "123456"} -> the cookie that lets a phone in
    GET    /api/phone                             the code, addresses and QR codes (this computer only)
    POST   /api/runs/<id>/meta                    {"notes": "...", "tags": [...]}
    GET    /api/runs/<id>/media/<file>            browser playability / transcode progress
    POST   /api/runs/<id>/media/<file>/prepare    start the transcode
    GET    /api/runs/<id>/video/<file>            the video (Range requests -> 206)
    PUT    /api/runs/<id>/phone?name=<orig.mp4>   upload a phone video (raw body) -> phone_N.mp4
    POST   /api/runs/<id>/phone/<file>            {"offset_s": 1.25, "label": "..."}
    DELETE /api/runs/<id>/phone/<file>            detach + delete
    POST   /api/import-live                       archive the unarchived outputs/live session

A finished replay is read like a run: ``/api/runs/<id>/...`` also looks in ``outputs/replays``.

Requests that change anything must carry ``X-Dashboard: 1`` (a web page elsewhere cannot send it
without a CORS preflight, which this server never grants), a WebSocket must come from our own page
(``Origin``), and the ``Host`` header must be this machine or a plain IP address (no DNS rebinding).
By default only this computer can connect. With ``--phone`` other devices can too, but every ``/api/`` and
``/ws/`` address answers them only after they gave the code shown on this computer (access.py).
"""

from __future__ import annotations

import ipaddress
import json
import mimetypes
import re
import shutil
import socket
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import parse_qs, unquote, urlsplit

from src.dashboard import qr, setups
from src.dashboard.access import PhoneAccess, local_addresses
from src.dashboard.link import WebSocket
from src.dashboard.media import MediaCache
from src.dashboard.replays import REPLAYS_DIR, UPLOAD_DIR, ReplayJobs
from src.dashboard.sessions import BusyError, DriveDesk, Session, Viewer
from src.runs import archive
from src.runs.metrics import KPI_TABLE, compute_summary, detect_events, load_telemetry, summarize
from src.runs.report import markdown_summary
from src.simulation.palette import PALETTES

STATIC_DIR = Path(__file__).resolve().parent / "static"
LIVE_ID = "_live"
CHUNK = 256 * 1024
MAX_UPLOAD_BYTES = 8 * 1024 ** 3
MAX_JSON_BYTES = 1024 * 1024
MAX_DRAIN_BYTES = 512 * 1024 ** 2
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "[::1]", "::1")
OPEN_TO_ALL = ("/api/access", "/api/pair")  # what a phone needs before it is let in


def host_allowed(bound: str, header: Optional[str]) -> bool:
    """Whether a ``Host`` header can belong to our own page. A foreign domain name that points at this
    computer (DNS rebinding) is refused; plain addresses are fine once the server listens on the network."""
    host = (header or "").strip().lower()
    name = host.split("]")[0] + "]" if host.startswith("[") else host.rsplit(":", 1)[0]
    if name in LOOPBACK_HOSTS:
        return True
    if bound in LOOPBACK_HOSTS:
        return False
    try:
        return bool(ipaddress.ip_address(name.strip("[]")))
    except ValueError:
        return name == bound.lower()


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _round_list(values, digits: int = 3):
    return [None if v is None else round(v, digits) for v in values]


class DashboardApp:
    """Everything the handler needs; one per server."""

    def __init__(self, runs_dir: Path = archive.RUNS_DIR, live_dir: Path = archive.LIVE_DIR,
                 media: Optional[MediaCache] = None, replays_dir: Path = REPLAYS_DIR) -> None:
        self.runs_dir = Path(runs_dir)
        self.live_dir = Path(live_dir)
        self.media = media or MediaCache()
        self.replays = ReplayJobs(replays_dir)
        self.desk = DriveDesk(on_car=self.replays.hold)
        self.import_lock = threading.Lock()
        self.access = PhoneAccess()

    def close(self) -> None:
        """Stop the car and save its recording before the server goes away."""
        self.desk.close()
        self.replays.close()

    # ------------------------------------------------------------------ driving
    def setup(self) -> dict:
        return {"car": {"speed": setups.CAR_SPEED, "ip": setups.CAR_IP, "wifi": setups.on_car_wifi(),
                        "rehearsals": self.rehearsals()},
                "sim": {"tracks": [{"id": k, "label": v, **setups.outline(k)} for k, v in setups.TRACKS.items()],
                        "palettes": [{"id": k, "label": label, "colors": p.as_dict()} for k, (label, p) in PALETTES.items()]}}

    def rehearsals(self) -> list:
        """Recorded drives on our two tracks that can stand in for the car's camera, newest first."""
        found = []
        for path in archive.list_run_dirs(self.runs_dir):
            if (path / "original.mp4").is_file():
                meta = archive.read_meta(path) or {}
                theme = (meta.get("flags") or {}).get("track_theme")
                if theme in setups.CAR_THEMES:
                    found.append({"run_id": path.name, "duration_s": meta.get("duration_s"), "theme": theme})
        return found[:40]

    def start_car(self, body: dict, tab: str) -> Session:
        options, rehearse = dict(body.get("options") or {}), body.get("rehearse")
        video = None
        if rehearse:
            folder = archive.run_dir_for(str(rehearse), self.runs_dir)
            if folder is None or not (folder / "original.mp4").is_file():
                raise ApiError(404, f"no recorded video in run '{rehearse}'")
            video = folder / "original.mp4"
            theme = ((archive.read_meta(folder) or {}).get("flags") or {}).get("track_theme")
            if theme in setups.CAR_THEMES:
                options["theme"] = theme  # the track in the recording, whatever the page has selected
        argv = setups.car_argv(options, self.runs_dir, video)
        return self.desk.start("car", {"argv": argv, "about": {
            "command": archive.command_line(argv), "options": options, "rehearsal": rehearse or None}}, tab)

    def start_test(self, body: dict, tab: str) -> Session:
        argv = setups.test_argv(dict(body.get("options") or {}))
        return self.desk.start("test", {"argv": argv, "about": {"command": archive.command_line(argv)}}, tab)

    def start_sim(self, body: dict, tab: str) -> Session:
        options = setups.sim_options(body, self.replays.dir)
        about = {k: options[k] for k in ("track", "noise", "seed", "duration", "record")}
        return self.desk.start("sim", {"options": options, "about": {**about, "outline": setups.outline(options["track"])}},
                               tab)

    # ------------------------------------------------------------------ runs
    def resolve(self, run_id: str) -> Tuple[Path, bool]:
        """(folder, read_only) of a run id; ApiError 404 if there is no such run."""
        if run_id == LIVE_ID:
            if archive.unarchived_live(self.live_dir, self.runs_dir) is None:
                raise ApiError(404, "outputs/live has no unarchived session")
            return self.live_dir, True
        path = archive.run_dir_for(run_id, self.runs_dir) or archive.run_dir_for(run_id, self.replays.dir)
        if path is None:
            raise ApiError(404, f"no run '{run_id}'")
        return path, False

    def meta(self, run_id: str) -> Tuple[Path, dict, bool]:
        path, read_only = self.resolve(run_id)
        if read_only:
            meta = archive.read_meta(path) or archive.base_meta(LIVE_ID, path)
            for key, value in archive.user_field_defaults().items():
                meta.setdefault(key, value)
            if meta.get("summary") is None:
                meta["video_fps"] = archive.video_fps(path, meta)
                meta["summary"] = compute_summary(path, meta["video_fps"])
            meta = {**meta, "run_id": LIVE_ID, "status": "unarchived",
                    "original_run_id": meta.get("run_id") if meta.get("run_id") != LIVE_ID else None}
        else:
            meta = archive.ensure_meta(path, run_id)
            meta["run_id"] = run_id
        return path, meta, read_only

    @staticmethod
    def list_entry(meta: dict) -> dict:
        keys = ("run_id", "status", "started_at", "ended_at", "duration_s", "flags", "git", "summary", "notes",
                "tags", "phone_videos", "video_fps", "resolved", "inferred")
        return {k: meta.get(k) for k in keys}

    def list_runs(self) -> dict:
        runs = []
        for path in archive.list_run_dirs(self.runs_dir):
            try:
                runs.append(self.list_entry({**archive.ensure_meta(path, path.name), "run_id": path.name}))
            except OSError:
                continue
        live = archive.unarchived_live(self.live_dir, self.runs_dir)
        live_entry = None
        if live is not None:
            _, meta, _ = self.meta(LIVE_ID)
            live_entry = {**self.list_entry(meta), "live": live}
        return {"runs": runs, "live": live_entry, "ffmpeg": bool(self.media.ffmpeg),
                "runs_dir": str(self.runs_dir.resolve()), "live_dir": str(self.live_dir.resolve()),
                "kpis": [{"key": k, "label": label, "unit": unit, "better": better}
                         for k, label, unit, better in KPI_TABLE]}

    def detail(self, run_id: str) -> dict:
        path, meta, read_only = self.meta(run_id)
        files = []
        for p in sorted(path.iterdir()):
            if p.is_file() and not p.name.startswith(".") and (p.name in archive.ARTIFACTS or
                                                                archive.is_phone_filename(p.name)
                                                                or p.name == archive.META_NAME):
                files.append({"name": p.name, "size": p.stat().st_size})
        fps = archive.video_fps(path, meta)
        return {"meta": meta, "read_only": read_only, "dir": str(path.resolve()), "files": files, "fps": fps,
                "videos": [n for n in archive.VIDEO_ARTIFACTS if (path / n).is_file()]}

    def telemetry(self, run_id: str) -> dict:
        path, meta, _ = self.meta(run_id)
        tel = load_telemetry(path)
        events = detect_events(tel)
        cols = {k: (_round_list(v) if k not in ("steering_byte", "throttle_byte") else v)
                for k, v in tel["columns"].items()}
        return {"source": tel["source"], "rows": tel["rows"], "fps": archive.video_fps(path, meta),
                "columns": cols, "mode": tel["mode"], "events": events,
                "summary": summarize(tel, events, archive.video_fps(path, meta))}

    def summary_md(self, run_id: str) -> str:
        path, meta, _ = self.meta(run_id)
        events = detect_events(load_telemetry(path))
        return markdown_summary(meta, path, events)

    def video_path(self, run_id: str, name: str) -> Path:
        path, meta, _ = self.meta(run_id)
        allowed = set(archive.VIDEO_ARTIFACTS) | {p.get("file") for p in meta.get("phone_videos", [])}
        if name not in allowed or "/" in name or "\\" in name:
            raise ApiError(404, f"no video '{name}' in this run")
        file = path / name
        if not file.is_file():
            raise ApiError(404, f"{name} is missing from {path}")
        return file

    def writable(self, run_id: str) -> Path:
        path, read_only = self.resolve(run_id)
        if read_only:
            raise ApiError(409, "this outputs/live session is not archived yet: import it first")
        return path


# ------------------------------------------------------------------ HTTP
_ROUTES = [
    ("GET", re.compile(r"^/api/access$"), "get_access"),
    ("POST", re.compile(r"^/api/pair$"), "post_pair"),
    ("GET", re.compile(r"^/api/phone$"), "get_phone"),
    ("GET", re.compile(r"^/api/setup$"), "get_setup"),
    ("GET", re.compile(r"^/api/track$"), "get_track"),
    ("POST", re.compile(r"^/api/drive/(sim|car|test)$"), "post_drive"),
    ("POST", re.compile(r"^/api/drive/end$"), "post_drive_end"),
    ("GET", re.compile(r"^/ws/drive$"), "ws_drive"),
    ("GET", re.compile(r"^/ws/replays/([^/]+)$"), "ws_replay"),
    ("GET", re.compile(r"^/api/runs$"), "get_runs"),
    ("GET", re.compile(r"^/api/runs/([^/]+)$"), "get_run"),
    ("GET", re.compile(r"^/api/runs/([^/]+)/telemetry$"), "get_telemetry"),
    ("GET", re.compile(r"^/api/runs/([^/]+)/summary\.md$"), "get_summary"),
    ("POST", re.compile(r"^/api/runs/([^/]+)/meta$"), "post_meta"),
    ("GET", re.compile(r"^/api/runs/([^/]+)/media/([^/]+)$"), "get_media"),
    ("POST", re.compile(r"^/api/runs/([^/]+)/media/([^/]+)/prepare$"), "post_prepare"),
    ("GET", re.compile(r"^/api/runs/([^/]+)/video/([^/]+)$"), "get_video"),
    ("HEAD", re.compile(r"^/api/runs/([^/]+)/video/([^/]+)$"), "get_video"),
    ("PUT", re.compile(r"^/api/runs/([^/]+)/phone$"), "put_phone"),
    ("POST", re.compile(r"^/api/runs/([^/]+)/phone/([^/]+)$"), "post_phone"),
    ("DELETE", re.compile(r"^/api/runs/([^/]+)/phone/([^/]+)$"), "delete_phone"),
    ("POST", re.compile(r"^/api/import-live$"), "post_import_live"),
    ("GET", re.compile(r"^/api/replays$"), "get_replays"),
    ("PUT", re.compile(r"^/api/replays$"), "put_replay"),
    ("DELETE", re.compile(r"^/api/replays/([^/]+)$"), "delete_replay"),
]
_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")


def parse_range(header: Optional[str], size: int) -> Optional[Tuple[int, int]]:
    """(start, end inclusive) of a single ``bytes=`` range; None = whole file; ValueError = 416."""
    if not header:
        return None
    m = _RANGE.match(header.strip())
    if not m or (m.group(1) == "" and m.group(2) == ""):
        return None  # multi-range or another unit: ignore, send everything (allowed by RFC 9110)
    if m.group(1) == "":
        length = int(m.group(2))
        if length == 0 or size == 0:
            raise ValueError("empty suffix range")
        return max(0, size - length), size - 1
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else size - 1
    if start >= size or end < start:
        raise ValueError("range not satisfiable")
    return start, min(end, size - 1)


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "RaceControl/2"

    @property
    def app(self) -> DashboardApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args) -> None:
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    # ------------------------------------------------------------------ dispatch
    def do_GET(self) -> None: self._dispatch("GET")
    def do_HEAD(self) -> None: self._dispatch("HEAD")
    def do_POST(self) -> None: self._dispatch("POST")
    def do_PUT(self) -> None: self._dispatch("PUT")
    def do_DELETE(self) -> None: self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        self._body_read = False  # one handler serves every request of a keep-alive connection
        url = urlsplit(self.path)
        path = url.path
        self.query = parse_qs(url.query)
        try:
            if not self._host_ok():
                raise ApiError(403, "unexpected Host header")
            if method in ("POST", "PUT", "DELETE") and self.headers.get("X-Dashboard") != "1":
                raise ApiError(403, "missing X-Dashboard header")
            if method in ("GET", "HEAD") and not path.startswith(("/api/", "/ws/")):
                return self._static(path, head=method == "HEAD")
            if path not in OPEN_TO_ALL and not self._let_in():
                self.close_connection = True
                self._body_read = int(self.headers.get("Content-Length") or 0) > MAX_JSON_BYTES  # no big uploads
                raise ApiError(401, "this device is not connected: enter the code shown on the computer")
            for m, pattern, name in _ROUTES:
                if m == method and (match := pattern.match(path)):
                    args = [unquote(g) for g in match.groups()]
                    return getattr(self, name)(*args)
            raise ApiError(404 if method in ("GET", "HEAD") else 405, f"no route {method} {path}")
        except ApiError as exc:
            self._drain_body()
            self._json({"error": str(exc)}, exc.status)
        except BusyError as exc:
            self._drain_body()
            self._json({"error": str(exc)}, 409)
        except (ValueError, KeyError) as exc:
            self._drain_body()
            self._json({"error": str(exc).strip("'\"")}, 400 if isinstance(exc, ValueError) else 404)
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # the browser went away (seeking aborts range requests)
        except Exception as exc:  # pragma: no cover - last resort, keep the server alive
            self._drain_body()
            self._json({"error": f"{exc.__class__.__name__}: {exc}"}, 500)

    def _host_ok(self) -> bool:
        return host_allowed(self.server.server_address[0], self.headers.get("Host"))  # type: ignore[attr-defined]

    def _is_this_computer(self) -> bool:
        return self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def _let_in(self) -> bool:
        return self._is_this_computer() or self.app.access.paired(self.headers.get("Cookie"))

    def _drain_body(self) -> None:
        """Read and drop an unread request body, then close the connection. Unread, it would be parsed as
        the next request; and closing while the browser is still sending resets the connection, so a
        refused upload would show "connection failed" instead of the reason."""
        left = int(self.headers.get("Content-Length") or 0)
        if left <= 0 or getattr(self, "_body_read", False):
            return
        self.close_connection = True
        if left > MAX_DRAIN_BYTES:
            return
        try:
            self.connection.settimeout(2.0)  # part of it may have been read already: never wait for more
            while left > 0 and (chunk := self.rfile.read1(min(CHUNK, left))):
                left -= len(chunk)
        except OSError:
            pass

    def _websocket(self) -> WebSocket:
        """Accept a WebSocket from our own page. Browsers let any site open one, so ``Origin`` must
        match: a web page in another tab must not be able to drive the car."""
        key, origin = self.headers.get("Sec-WebSocket-Key"), self.headers.get("Origin")
        if "websocket" not in (self.headers.get("Upgrade") or "").lower() or not key:
            raise ApiError(426, "this address is a WebSocket")
        if origin is not None and urlsplit(origin).netloc.lower() != (self.headers.get("Host") or "").strip().lower():
            raise ApiError(403, "unexpected Origin")
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", WebSocket.accept_key(key))
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True  # when the handler returns
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return WebSocket(self.connection, self.rfile)

    # ------------------------------------------------------------------ API: phones
    def get_access(self) -> None:
        self._json({"let_in": self._let_in(), "this_computer": self._is_this_computer()})

    def post_pair(self) -> None:
        try:
            cookie = self.app.access.pair(self.client_address[0], str(self._read_json().get("code") or ""))
        except PermissionError as exc:
            raise ApiError(403, str(exc)) from None
        self._send(200, b'{"let_in": true}', "application/json", {"Set-Cookie": cookie})

    def get_phone(self) -> None:
        if not self._is_this_computer():
            raise ApiError(403, "the code is only shown on the computer")
        self._json(phone_info(*self.server.server_address[:2], self.app.access.code))  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ API: driving
    def get_setup(self) -> None:
        self._json(self.app.setup())

    def get_track(self) -> None:
        self._json(setups.outline((self.query.get("name") or [""])[0]))

    def post_drive(self, kind: str) -> None:
        body = self._read_json()
        start = {"sim": self.app.start_sim, "car": self.app.start_car, "test": self.app.start_test}[kind]
        self._json(start(body, str(body.get("tab") or "")).public(), 201)

    def post_drive_end(self) -> None:
        self._read_json()
        self.app.desk.end()
        self._json({"ok": True})

    def ws_drive(self) -> None:
        self.app.desk.attach(self._websocket(), (self.query.get("tab") or [""])[0][:64])

    def ws_replay(self, run_id: str) -> None:
        jobs = self.app.replays
        if archive.run_dir_for(run_id, jobs.dir) is None:
            raise ApiError(404, f"no replay '{run_id}'")
        ws = self._websocket()
        viewer = Viewer(ws)

        def write() -> None:
            while not ws.closed:
                viewer.step(jobs.session(run_id), {"run_id": run_id})

        threading.Thread(target=write, daemon=True).start()
        while (message := ws.receive()) is not None:
            session = jobs.session(run_id)
            if message.get("t") == "frame":
                viewer.wants_frame = True
            elif session is not None and message.get("t") in ("pause", "pace"):
                session.send({k: message[k] for k in ("t", "on", "pace") if k in message})

    # ------------------------------------------------------------------ responses
    def _send(self, status: int, body: bytes, content_type: str, extra: Optional[dict] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data, status: int = 200) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_JSON_BYTES:
            raise ApiError(413, "request too large")
        raw = self.rfile.read(length) if length else b"{}"
        self._body_read = True
        try:
            data = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, ValueError):
            raise ApiError(400, "body is not JSON")
        if not isinstance(data, dict):
            raise ApiError(400, "body must be a JSON object")
        return data

    def _static(self, path: str, head: bool = False) -> None:
        name = "index.html" if path in ("/", "/index.html") else path[len("/static/"):] \
            if path.startswith("/static/") else None
        if not name or "/" in name or "\\" in name or name.startswith("."):
            raise ApiError(404, "not found")
        file = STATIC_DIR / name
        if not file.is_file():
            raise ApiError(404, "not found")
        ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}.get(file.suffix, "application/octet-stream")
        self._send(200, file.read_bytes(), ctype)

    # ------------------------------------------------------------------ API: read
    def get_runs(self) -> None:
        self._json(self.app.list_runs())

    def get_run(self, run_id: str) -> None:
        self._json(self.app.detail(run_id))

    def get_telemetry(self, run_id: str) -> None:
        self._json(self.app.telemetry(run_id))

    def get_summary(self, run_id: str) -> None:
        self._send(200, self.app.summary_md(run_id).encode("utf-8"), "text/markdown; charset=utf-8")

    def get_media(self, run_id: str, name: str) -> None:
        self._json(self.app.media.status(self.app.video_path(run_id, name)))

    def post_prepare(self, run_id: str, name: str) -> None:
        self._json(self.app.media.prepare(self.app.video_path(run_id, name)))

    def get_video(self, run_id: str, name: str) -> None:
        source = self.app.video_path(run_id, name)
        file = self.app.media.playable_path(source)
        if file is None:
            status = self.app.media.status(source)
            raise ApiError(409, f"{name} is not browser-playable yet ({status['state']}): "
                                f"POST .../media/{name}/prepare and poll .../media/{name}")
        size = file.stat().st_size
        try:
            rng = parse_range(self.headers.get("Range"), size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, end = rng if rng else (0, size - 1)
        length = max(0, end - start + 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", mimetypes.guess_type(file.name)[0] or "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-cache")
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(file, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(CHUNK, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    # ------------------------------------------------------------------ API: write
    def post_meta(self, run_id: str) -> None:
        path = self.app.writable(run_id)
        body = self._read_json()
        unknown = set(body) - {"notes", "tags"}
        if unknown:
            raise ApiError(400, f"only notes and tags can be edited, not {', '.join(sorted(unknown))}")
        meta = archive.update_user_fields(path, notes=body.get("notes"), tags=body.get("tags"))
        self._json({"notes": meta["notes"], "tags": meta["tags"]})

    def _upload_length(self) -> int:
        length = self.headers.get("Content-Length")
        if length is None or not length.isdigit():
            raise ApiError(411, "Content-Length required")
        length = int(length)
        if length == 0:
            raise ApiError(400, "empty upload")
        if length > MAX_UPLOAD_BYTES:
            raise ApiError(413, "video larger than 8 GB")
        return length

    def _receive_file(self, target: Path, length: int) -> None:
        """The request body into ``target``; nothing is left behind if the upload breaks off."""
        tmp = target.with_name(f".{target.name}.uploading")
        remaining = length
        try:
            with open(tmp, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(CHUNK, remaining))
                    if not chunk:
                        raise ApiError(400, "upload ended early")
                    f.write(chunk)
                    remaining -= len(chunk)
            self._body_read = True
            tmp.replace(target)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    def put_phone(self, run_id: str) -> None:
        path = self.app.writable(run_id)
        original = (self.query.get("name") or [""])[0]
        length = self._upload_length()
        filename = archive.next_phone_filename(path, original)  # ValueError on a bad extension
        self._receive_file(path / filename, length)
        entry = archive.attach_phone_video(path, filename, original or filename)
        self._json(entry, 201)

    def post_phone(self, run_id: str, name: str) -> None:
        path = self.app.writable(run_id)
        body = self._read_json()
        unknown = set(body) - {"offset_s", "label"}
        if unknown:
            raise ApiError(400, f"only offset_s and label can be set, not {', '.join(sorted(unknown))}")
        self._json(archive.update_phone_video(path, name, offset_s=body.get("offset_s"), label=body.get("label")))

    def delete_phone(self, run_id: str, name: str) -> None:
        archive.remove_phone_video(self.app.writable(run_id), name)
        self._json({"deleted": name})

    def post_import_live(self) -> None:
        self._read_json()
        with self.app.import_lock:
            run_id = archive.import_live(self.app.live_dir, self.app.runs_dir)
        self._json({"run_id": run_id}, 201)


    # ------------------------------------------------------------------ API: video replay
    def _recording_now(self) -> Optional[str]:
        """The run id a driving session is still writing."""
        session = self.app.desk.session
        return session.info.get("record") if session is not None and session.alive else None

    def get_replays(self) -> None:
        busy = self._recording_now()
        self._json({"replays": [r for r in self.app.replays.list() if r["run_id"] != busy]})

    def put_replay(self) -> None:
        jobs = self.app.replays
        name, theme, camera, pace = ((self.query.get(k) or [default])[0] for k, default in (
            ("name", ""), ("theme", "auto"), ("camera", "course"), ("pace", "0")))
        pace = float(pace)
        ext = jobs.check(name, theme, camera, pace)  # ValueError -> 400
        length = self._upload_length()
        folder = jobs.new_folder()
        try:
            upload = folder / UPLOAD_DIR / f"upload{ext}"
            self._receive_file(upload, length)
            probe = self.app.media.probe(upload)
            if not probe.codec or not probe.width:
                raise ApiError(400, f"{name} is not a video this computer can read")
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        frames = round(probe.duration_s * probe.fps) if probe.duration_s and probe.fps else None
        self._json(jobs.start(folder, upload, name, theme, camera, frames, pace), 201)

    def delete_replay(self, run_id: str) -> None:
        if run_id == self._recording_now():
            raise ApiError(409, "this drive is still being recorded: end the session first")
        self.app.replays.delete(run_id)  # KeyError -> 404
        self._json({"deleted": run_id})


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, app: DashboardApp, verbose: bool = False) -> None:
        super().__init__(address, DashboardHandler)
        self.app = app
        self.verbose = verbose


def phone_info(bound: str, port: int, code: str) -> dict:
    """What the computer shows to connect a phone: the code, and a link with its QR code per network."""
    if bound in LOOPBACK_HOSTS:
        return {"on": False}
    hosts = local_addresses(setups.CAR_IP) if bound == "0.0.0.0" else [bound]
    return {"on": True, "code": code, "links": [
        {"url": f"http://{host}:{port}", "qr": qr.svg(f"http://{host}:{port}/#/pair/{code}")} for host in hosts]}


def make_server(host: str = "127.0.0.1", port: int = 8000, runs_dir: Path = archive.RUNS_DIR,
                live_dir: Path = archive.LIVE_DIR, media: Optional[MediaCache] = None,
                verbose: bool = False, replays_dir: Path = REPLAYS_DIR) -> DashboardServer:
    return DashboardServer((host, port), DashboardApp(runs_dir, live_dir, media, replays_dir), verbose=verbose)


def serve(host: str = "127.0.0.1", port: int = 8000, runs_dir: Path = archive.RUNS_DIR,
          live_dir: Path = archive.LIVE_DIR, open_browser: bool = False, verbose: bool = False,
          replays_dir: Path = REPLAYS_DIR, page: str = "") -> None:
    """``page``: "#replay" opens the browser on the video overlay page."""
    for stream in (sys.stdout, sys.stderr):  # a folder name the output cannot show must not stop the website
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    server = make_server(host, port, runs_dir, live_dir, verbose=verbose, replays_dir=replays_dir)
    shown_host = "localhost" if host in ("127.0.0.1", "0.0.0.0", "::") else host
    url = f"http://{shown_host}:{server.server_address[1]}/{page}"
    app = server.app
    count = len(archive.list_run_dirs(app.runs_dir))
    live = archive.unarchived_live(app.live_dir, app.runs_dir)
    print(f"website          : {url}  (Ctrl+C to stop)", flush=True)
    print(f"runs             : {count} in {app.runs_dir.resolve()}"
          + (f"; unarchived session in {app.live_dir} (import it from the page)" if live else ""), flush=True)
    phone = phone_info(host, server.server_address[1], app.access.code)
    if phone["on"]:
        links = " or ".join(link["url"] for link in phone["links"]) or "no network yet"
        print(f"phone            : {links}  code {phone['code']}  (QR code: button 'Use a phone' on the website)",
              flush=True)
    print(f"ffmpeg           : {app.media.ffmpeg or 'not found - only H.264 MP4s will play'}", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        server.server_close()
