"""Driving from the website, end to end: a real server, the real driving processes (``worker.py``) and a
small WebSocket client in the page's place. No car: the real-car path runs as a rehearsal (``--dry-run``,
a recorded clip as the camera) or sends its packets to a UDP socket of the test."""

import base64
import json
import os
import re
import socket
import struct
import threading
import time
from pathlib import Path

import pytest

from src.dashboard import server as server_module
from src.dashboard import setups
from src.dashboard.server import make_server
from src.dashboard.worker import AUTO_TIMEOUT_S, HELD_TIMEOUT_S, ABANDONED_S, WebCockpit
from src.runs import archive
from src.simulation.palette import PALETTES
from src.ui.cockpit import AUTO, ESTOP, MANUAL, Cockpit
from tests.test_dashboard_server import Client
from tests.test_edge_cases import write_clip


class Page:
    """What the browser does: a masked WebSocket client that answers every state with a heartbeat."""

    def __init__(self, port, path="/ws/drive?tab=me", origin=None, heartbeat=True):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        head = [f"GET {path} HTTP/1.1", f"Host: 127.0.0.1:{port}", "Upgrade: websocket", "Connection: Upgrade",
                f"Sec-WebSocket-Key: {key}", "Sec-WebSocket-Version: 13"]
        head += [f"Origin: {origin}"] if origin else []
        self.sock.sendall(("\r\n".join(head) + "\r\n\r\n").encode())
        self.stream = self.sock.makefile("rb")
        self.status = int(self.stream.readline().split()[1])
        while self.stream.readline().strip():
            pass
        self.last, self.frame, self.frames, self.log, self.heartbeat = {}, None, 0, [], heartbeat
        self.changed, self.lock = threading.Condition(), threading.Lock()
        if self.status == 101:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            while True:
                first, n = self.stream.read(2)
                n = struct.unpack(">H", self.stream.read(2))[0] if n == 126 else (
                    struct.unpack(">Q", self.stream.read(8))[0] if n == 127 else n)
                data = self.stream.read(n)
                with self.changed:
                    if first & 15 == 1:
                        self.last = json.loads(data)
                        self.log += self.last.get("log") or []
                    elif first & 15 == 2:
                        self.frame, self.frames = data, self.frames + 1
                    self.changed.notify_all()
                if first & 15 == 2:
                    self.send(t="frame")
                elif self.heartbeat:
                    self.send(t="hb")
        except (OSError, ValueError):
            pass

    def send(self, **message):
        data, mask = json.dumps(message).encode(), os.urandom(4)
        head = bytes([0x81, 0x80 | len(data)]) if len(data) < 126 else bytes([0x81, 0xFE]) + struct.pack(">H", len(data))
        with self.lock:
            self.sock.sendall(head + mask + bytes(b ^ mask[i & 3] for i, b in enumerate(data)))

    def until(self, test, timeout=40, what=""):
        with self.changed:
            ok = self.changed.wait_for(lambda: self.last and test(self.last), timeout)
        assert ok, f"timed out {what}: {json.dumps(self.last)[:900]} log={self.log[-5:]}"
        return self.last

    def state(self, test, **kw):
        return self.until(lambda m: m.get("state") and test(m["state"]), **kw)["state"]

    def ended(self):
        return self.until(lambda m: (m.get("session") or {}).get("phase") == "ended")["session"]

    def close(self):
        self.sock.shutdown(socket.SHUT_RDWR)
        self.sock.close()


@pytest.fixture
def web(tmp_path):
    server = make_server("127.0.0.1", 0, tmp_path / "runs", tmp_path / "live", replays_dir=tmp_path / "replays")
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    client = Client(server.server_address[1])
    client.app = server.app
    yield client
    server.app.close()
    server.shutdown()
    server.server_close()


def start(web, kind, **body):
    status, answer = web.json("POST", f"/api/drive/{kind}", json_body={"tab": "me", **body})
    assert status == 201, answer
    return answer


def recorded_run(web, frames=250):
    folder = web.app.runs_dir / "2026-12-28_10-00-00_pink_0x93"
    folder.mkdir(parents=True)
    write_clip(folder / "original.mp4", frames)
    archive.write_meta(folder, {"run_id": folder.name, "status": "finished", "flags": {"track_theme": "pink"}})
    return folder.name


# ------------------------------------------------------------------ the simulator
def test_simulator_drives_by_hand_and_by_itself_and_changes_colour_and_speed(web, tmp_path):
    page = Page(web.port)
    page.until(lambda m: m["type"] == "idle")
    start(web, "sim", track="oval", duration=120)
    s = page.state(lambda s: s["phase"] == "running" and s["frames"] > 3)
    assert s["mode"] == MANUAL and s["speed"] == 0 and s["throttle_byte"] == 0x80 and page.last["driver"]
    assert page.frame[:2] == b"\xff\xd8"  # a JPEG

    page.send(t="key", k="w", down=True)
    page.state(lambda s: s["speed"] == 100 and s["held"] == ["forward"] and s["sim"]["mps"] > 0.2)
    page.send(t="key", k="w", down=False)
    page.state(lambda s: s["speed"] == 0 and not s["held"])
    page.send(t="button", a="reverse", down=True)
    page.state(lambda s: s["reversing"] and s["throttle_byte"] < 0x80)
    page.send(t="button", a="reverse", down=False)

    page.send(t="restart")
    page.send(t="auto")
    page.state(lambda s: s["mode"] == AUTO and s["lane"]["found"] and s["speed"] > 30 and s["sim"]["progress"] > 0.1)
    page.send(t="throttle", max=0xA0)
    page.state(lambda s: s["max"] == 0xA0 and s["throttle_byte"] <= 0xA0 + 4)
    page.send(t="colours", palette=PALETTES["arcade"][1].as_dict(), camera_sees=False)
    n = page.last["state"]["frames"]
    s = page.state(lambda s: s["frames"] > n + 50)
    assert s["lane"]["found"] and s["mode"] == AUTO  # a skin does not disturb the autopilot
    page.send(t="colours", palette={**PALETTES["arcade"][1].as_dict(), "road": "#c02020"}, camera_sees=True)
    page.state(lambda s: not s["lane"]["found"], what="camera sees a red road")
    page.send(t="colours", palette=PALETTES["mat"][1].as_dict())
    page.state(lambda s: s["lane"]["found"])

    record = page.last["session"]["record"]  # still being written: not offered, and not deletable
    assert web.json("GET", "/api/replays")[1]["replays"] == []
    assert web.json("DELETE", f"/api/replays/{record}")[0] == 409

    page.send(t="estop")
    page.state(lambda s: s["mode"] == ESTOP and s["speed"] == 0 and s["throttle_byte"] == 0x80)
    page.send(t="manual")
    page.state(lambda s: s["mode"] == MANUAL)
    assert web.json("POST", "/api/drive/sim", json_body={})[0] == 409  # one session at a time
    assert web.json("POST", "/api/drive/end", json_body={})[0] == 200
    done = page.ended()
    assert done["code"] == 0 and done["error"] is None and done["record"].endswith("_sim-oval")

    entry = web.json("GET", "/api/replays")[1]["replays"][0]
    assert entry["kind"] == "sim" and entry["sim"]["track"] == "oval" and entry["status"] == "finished"
    detail = web.json("GET", f"/api/runs/{done['record']}")[1]
    tel = web.json("GET", f"/api/runs/{done['record']}/telemetry")[1]
    assert detail["videos"] == ["overlay.mp4", "original.mp4"] and {"AUTO", "MANUAL", "E-STOP"} <= set(tel["mode"])
    times = tel["columns"]["time"]
    assert all(b > a for a, b in zip(times, times[1:]))  # a restart does not turn the clock back
    page.close()


def test_the_simulated_car_stops_when_the_page_goes_away_and_waits_for_it(web):
    page = Page(web.port)
    start(web, "sim", track="oval", record=False)
    page.state(lambda s: s["frames"] > 3)
    watcher = Page(web.port, "/ws/drive?tab=other")
    watcher.state(lambda s: True)
    assert not watcher.last["driver"]
    watcher.send(t="auto")                                # only the driver's tab drives ...
    page.send(t="auto")
    page.state(lambda s: s["mode"] == AUTO and s["speed"] > 0)
    watcher.send(t="estop")                               # ... but any tab may stop the car
    page.state(lambda s: s["mode"] == ESTOP)
    page.send(t="auto")
    page.state(lambda s: s["mode"] == AUTO and s["speed"] > 0)
    page.close()
    s = watcher.state(lambda s: s["mode"] == ESTOP)
    assert s["speed"] == 0 and "closed" in s["note"]
    watcher.send(t="take")                                # the other tab can take the wheel
    watcher.until(lambda m: m["driver"])
    watcher.send(t="auto")
    watcher.state(lambda s: s["mode"] == AUTO)
    watcher.close()


# ------------------------------------------------------------------ the real car's own command
def test_rehearsal_runs_the_real_live_command_without_a_car(web):
    run = recorded_run(web)
    page = Page(web.port)
    answer = start(web, "car", options={"theme": "light", "min": 0x92, "max": 0x93}, rehearse=run)  # recorded on pink
    command = answer["about"]["command"]
    assert command.startswith("python main.py live --track-theme pink --gui")
    assert "--dry-run" in command and "--no-record" in command and "--pid hold.json" in command
    s = page.state(lambda s: s["frames"] > 3)
    assert s["mode"] == MANUAL and (s["steering_byte"], s["throttle_byte"]) == (0x75, 0x80)
    assert (s["min"], s["max"]) == (0x92, 0x93) and s["watchdog_stops"] == 0 and s["fps"] > 5
    page.send(t="key", k="up", down=True)
    page.state(lambda s: s["throttle_byte"] == 0x93)
    page.send(t="nudge", which="max", d=2)                # the speed changes while it drives
    page.state(lambda s: s["max"] == 0x95 and s["throttle_byte"] == 0x95)
    page.send(t="key", k="left", down=True)
    page.state(lambda s: s["steering_byte"] == 0x2A)
    page.send(t="estop")
    page.state(lambda s: s["mode"] == ESTOP and s["throttle_byte"] == 0x80 and s["steering_byte"] == 0x75)
    page.send(t="auto")
    page.state(lambda s: s["mode"] == AUTO)
    web.json("POST", "/api/drive/end", json_body={})
    assert page.ended()["code"] == 0
    assert any("steering bytes" in line for line in page.log)
    assert len(archive.list_run_dirs(web.app.runs_dir)) == 1  # a rehearsal is not archived
    page.close()


def test_the_real_packets_leave_and_end_with_stop_even_if_the_web_server_dies(web, tmp_path, monkeypatch):
    """The whole real-car path with a UDP socket in the car's place."""
    from src.dashboard.sessions import Session
    car = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    car.bind(("127.0.0.1", 0))
    car.settimeout(0.05)
    clip = write_clip(tmp_path / "cam.mp4", 500)
    session = Session("car", {"argv": ["live", "--gui", "--no-record", "--ip", "127.0.0.1", "--port",
                                       str(car.getsockname()[1]), "--url", str(clip), "--rtsp-backend", "ffmpeg",
                                       "--track-theme", "light"]})
    seen = []

    def listen(until, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not until():
            session.send({"t": "hb"}) if beating else None
            try:
                packet = car.recv(64)
                seen.append((packet[9], packet[10]))
            except OSError:
                pass
        assert until(), (seen[-5:], session.phase, session.error, list(session.log)[-5:])

    beating = True
    listen(lambda: session.state is not None and len(seen) > 3)
    assert set(seen) == {(0x80, 0x80)}                    # starts stopped
    session.send({"t": "key", "k": "w", "down": True})
    listen(lambda: (0x80, 0x98) in seen)
    beating = False                                       # the page hangs with the key held
    listen(lambda: seen[-1] == (0x80, 0x80), timeout=3)
    beating = True
    session.send({"t": "key", "k": "w", "down": False})
    session.send({"t": "key", "k": "w", "down": True})
    listen(lambda: seen[-1] == (0x80, 0x98))
    session._sock.shutdown(socket.SHUT_RDWR)              # the web server is killed
    beating = False
    listen(lambda: session.process.poll() is not None)
    assert len(seen) > 10 and set(seen[-8:]) == {(0x80, 0x80)}  # stop + center, repeated
    car.close()


def test_a_missing_car_is_explained(web):
    page = Page(web.port)
    argv = ["live", "--gui", "--no-record", "--url", "missing.mp4", "--rtsp-backend", "ffmpeg", "--dry-run"]
    web.app.desk.start("car", {"argv": argv}, "me")
    done = page.ended()
    assert done["code"] == 1 and "missing.mp4" in done["error"]
    assert web.app.replays._free.is_set()                 # the overlay queue goes on
    page.close()


def test_the_hardware_test_sends_its_steps_and_can_be_stopped(web):
    page = Page(web.port)
    car = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    car.bind(("127.0.0.1", 0))
    argv = setups.test_argv({}) + ["--ip", "127.0.0.1", "--port", str(car.getsockname()[1])]
    web.app.desk.start("test", {"argv": argv}, "me")
    page.until(lambda m: any("FULL LEFT" in line for line in page.log))
    page.send(t="estop")
    page.ended()
    assert not any("gentle forward" in line for line in page.log) and any("stop + center" in line for line in page.log)
    car.close()
    page.close()


# ------------------------------------------------------------------ overlay, live
def test_an_overlay_is_watched_while_it_is_drawn_and_waits_for_the_car(web, tmp_path):
    clip = write_clip(tmp_path / "a.mp4", 100).read_bytes()
    entry = web.json("PUT", "/api/replays?name=a.mp4&theme=light&pace=1", body=clip)[1]
    page = Page(web.port, f"/ws/replays/{entry['run_id']}")
    s = page.state(lambda s: s["frame"] > 5)
    assert s["total"] == 100 and s["pace"] == 1 and page.frame[:2] == b"\xff\xd8"
    web.app.replays.hold(True)                            # the car starts: everything else stands still
    page.state(lambda s: s["paused"] == ["car"])
    time.sleep(0.2)
    frame = page.last["state"]["frame"]
    time.sleep(0.5)
    assert page.last["state"]["frame"] <= frame + 1
    web.app.replays.hold(False)
    page.send(t="pace", pace=0)
    done = web.app.replays.wait(entry["run_id"], 60)
    assert done["status"] == "finished" and done["summary"]["frames"] == 100 and page.frames > 3
    page.close()
    assert web.json("PUT", "/api/replays?name=a.mp4&pace=7", body=clip)[0] == 400


# ------------------------------------------------------------------ who may drive, and with what
def test_other_web_sites_and_bad_settings_are_refused(web):
    assert Page(web.port, origin="http://evil.example").status == 403
    assert Page(web.port, origin=f"http://127.0.0.1:{web.port}").status == 101
    assert web.request("GET", "/ws/drive")[0] == 426
    assert web.request("POST", "/api/drive/sim", json_body={}, mutate=False)[0] == 403
    for kind, body, word in (
            ("sim", {"track": "../../x.json"}, "track"), ("sim", {"noise": "loud"}, "noise"),
            ("sim", {"palette": {"road": "red"}}, "palette"),
            ("car", {"options": {"min": 0x95, "max": 0x90}}, "min"), ("car", {"options": {"max": 0x40}}, "0x40"),
            ("car", {"options": {"max": "fast"}}, "max"), ("car", {"options": {"steer_center": 0x80}}, "steer_center"), ("car", {"options": {"theme": "x"}}, "theme"),
            ("car", {"options": {"url": "rtsp://x"}}, "url"), ("test", {"options": {"max": 0x40}}, "0x40")):
        status, answer = web.json("POST", f"/api/drive/{kind}", json_body=body)
        assert status == 400 and word in answer["error"], (kind, body, answer)
    assert web.json("POST", "/api/drive/car", json_body={"rehearse": "../x"})[0] == 404
    assert web.app.desk.session is None


@pytest.mark.parametrize("options, raced", [({}, "pink --min-throttle 0x92 --max-throttle 0x93"),
                                            ({"min": 0x94, "max": 0x95}, "pink --max-throttle 0x95"),
                                            ({"theme": "light", "min": 0x94, "max": 0x95}, "light --max-throttle 0x95"),
                                            ({"theme": "dark"}, "dark --min-throttle 0x92 --max-throttle 0x93")])
def test_the_website_drives_with_the_race_commands(options, raced):
    """README, "The car in action": the page chooses the track colour and the speed, the trim and hold.json are fixed."""
    import main
    parse = main.build_parser().parse_args
    race = f"live --gui --track-theme {raced} --steer-center-byte 0x75 --steer-left-byte 0x2A --pid hold.json"
    assert vars(parse(setups.car_argv(options, archive.RUNS_DIR))) == vars(parse(race.split()))


def test_the_page_offers_every_track_colour_the_car_can_use():
    page = (Path(server_module.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    buttons = page[page.index('id="car-theme"'):page.index('id="car-speed"')]
    assert re.findall(r'data-theme="(\w+)"', buttons) == list(setups.CAR_THEMES) == ["pink", "light", "dark"]


def test_setup_lists_everything_the_page_offers(web):
    setup = web.json("GET", "/api/setup")[1]
    assert setup["car"]["speed"] == {"min": 0x92, "max": 0x93} and len(setup["sim"]["tracks"][0]["points"]) > 100
    assert [t["track"] for t in setup["sim"]["tracks"]] == ["board", "playmat", "oval", "stadium", "bean"]
    first = setup["sim"]["palettes"][0]  # what the page starts with: our real track, pink with black lines
    assert first["id"] == "pink" and (first["colors"]["road"], first["colors"]["line"]) == ("#e57fa9", "#1c1a1f")
    assert web.json("GET", "/api/track?name=random:7")[1]["track"] == "random:7"
    assert web.json("GET", "/api/track?name=nope")[0] == 400


# ------------------------------------------------------------------ the dead man's handle, on a fake clock
class FakeActuator:
    last_bytes, throttle_range = (0x80, 0x80), (0x94, 0x98)

    def __init__(self):
        self.sent = []

    def send_command(self, command, allow_reverse=False):
        self.sent.append(command)


def test_a_silent_page_lets_go_then_stops_auto_then_ends_the_run():
    now = [0.0]
    desk = WebCockpit(link=None, clock=lambda: now[0])
    desk.cockpit = c = Cockpit(FakeActuator())
    desk.message({"t": "key", "k": "w", "down": True})
    now[0] = HELD_TIMEOUT_S - 0.1
    desk.watch()
    assert c.snapshot().speed == 100
    now[0] = HELD_TIMEOUT_S + 0.1
    desk.watch()
    assert c.snapshot().speed == 0 and c.badge == MANUAL
    desk.message({"t": "auto"})
    now[0] += AUTO_TIMEOUT_S - 0.1
    desk.watch()
    assert c.badge == AUTO
    now[0] += 0.2
    desk.watch()
    assert c.badge == ESTOP and "stopped answering" in desk.note
    now[0] += ABANDONED_S
    desk.watch()
    assert c.quit_requested and desk.quit_asked == "nobody at the controls"


def test_the_website_needs_no_internet():
    """On the car's Wi-Fi there is none: no file of the page may load anything from another address."""
    static = Path(server_module.__file__).parent / "static"
    files = [p for p in static.iterdir() if p.is_file()]
    assert {"index.html", "app.css", "app.js"} <= {p.name for p in files}
    for path in files:
        text = path.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")  # a name, never loaded
        assert not re.search(r"https?://|[\"'(]//\w|@import|@font-face", text), path.name
        for name in re.findall(r"""(?:from|import\() ?["']\./([\w.]+)["']|/static/([\w.]+)""", text):
            assert (static / (name[0] or name[1])).is_file(), f"{path.name} loads {name}"
