"""The website on a phone: who is let in, the code and its QR picture.

No second device: 127.0.0.2 is also this computer, but the server only trusts 127.0.0.1, so a request that
comes from there is a stranger's until it brings the cookie."""

import http.client
import json
import socket
import sys

import cv2
import numpy as np
import pytest

from src.dashboard import qr
from src.dashboard import server as server_module
from src.dashboard.access import MAX_TRIES, WAIT_S, PhoneAccess, local_addresses
from src.dashboard.server import host_allowed, phone_info
from tests.test_web_sessions import web  # noqa: F401 - the fixture

phone_only = pytest.mark.skipif(sys.platform == "darwin", reason="macOS has no 127.0.0.2")


class Phone:
    def __init__(self, port):
        self.port, self.cookie = port, None

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30, source_address=("127.0.0.2", 0))
        h = {"X-Dashboard": "1", **({"Cookie": self.cookie} if self.cookie else {}), **(headers or {})}
        conn.request(method, path, body=None if body is None else json.dumps(body), headers=h)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, dict(r.getheaders()), data

    def pair(self, code):
        status, headers, data = self.request("POST", "/api/pair", {"code": code})
        if status == 200:
            self.cookie = headers["Set-Cookie"].split(";")[0]
        return status, headers, json.loads(data)


def wrong(code):
    return "000000" if code != "000000" else "111111"


@phone_only
def test_a_phone_gets_nothing_before_the_code(web):  # noqa: F811
    phone = Phone(web.port)
    assert phone.request("GET", "/")[0] == 200 and phone.request("GET", "/static/app.js")[0] == 200
    assert json.loads(phone.request("GET", "/api/access")[2]) == {"let_in": False, "this_computer": False}
    for method, path in (("GET", "/api/setup"), ("GET", "/api/runs"), ("GET", "/api/replays"), ("GET", "/api/phone"),
                         ("GET", "/ws/drive"), ("GET", "/ws/replays/x"), ("PUT", "/api/replays?name=a.mp4"),
                         ("POST", "/api/drive/sim"), ("POST", "/api/drive/car"), ("POST", "/api/drive/test"),
                         ("POST", "/api/drive/end"), ("POST", "/api/import-live"), ("DELETE", "/api/replays/x")):
        status, _, answer = phone.request(method, path, {} if method != "GET" else None)
        assert status == 401 and b"enter the code" in answer, (method, path)
    phone.cookie = "race_control=guess"
    assert phone.request("GET", "/api/runs")[0] == 401
    assert web.app.desk.session is None
    assert web.request("GET", "/api/runs")[0] == 200  # the computer itself needs no code


@phone_only
def test_a_phone_with_the_code_drives_and_stops_the_simulator(web):  # noqa: F811
    phone = Phone(web.port)
    status, _, answer = phone.pair(wrong(web.app.access.code))
    assert status == 403 and "six digits" in answer["error"]
    status, headers, _ = phone.pair(web.app.access.code)
    assert status == 200 and "HttpOnly" in headers["Set-Cookie"] and "SameSite=Strict" in headers["Set-Cookie"]
    assert web.app.access.code not in headers["Set-Cookie"]
    assert phone.request("GET", "/api/runs")[0] == 200
    assert phone.request("GET", "/ws/drive")[0] == 426   # let in; only the WebSocket upgrade is missing
    assert phone.request("GET", "/api/phone")[0] == 403  # the code is only shown on the computer
    assert phone.request("POST", "/api/drive/sim", {"tab": "phone", "record": False})[0] == 201
    assert web.app.desk.controller == "phone"
    assert phone.request("POST", "/api/drive/end", {})[0] == 200
    assert web.app.desk.session.join(60)


@phone_only
def test_a_connected_phone_still_needs_our_own_page(web):  # noqa: F811
    phone = Phone(web.port)
    phone.pair(web.app.access.code)
    upgrade = {"Upgrade": "websocket", "Connection": "Upgrade", "Sec-WebSocket-Key": "x", "Origin": "http://evil.example"}
    assert phone.request("GET", "/ws/drive", headers=upgrade)[0] == 403
    assert phone.request("POST", "/api/drive/sim", {}, headers={"X-Dashboard": "0"})[0] == 403


def test_guessing_the_code_is_slowed_down():
    now = [100.0]
    access = PhoneAccess(clock=lambda: now[0])
    for _ in range(MAX_TRIES):
        with pytest.raises(PermissionError, match="wrong code"):
            access.pair("10.0.0.9", wrong(access.code))
    with pytest.raises(PermissionError, match="too many"):
        access.pair("10.0.0.9", access.code)     # even the right one has to wait now
    assert access.pair("10.0.0.7", access.code)  # another phone is not held up
    now[0] += WAIT_S
    cookie = access.pair("10.0.0.9", access.code).split(";")[0]
    assert access.paired(cookie) and access.paired(f"a=b; {cookie}; c=d")
    assert not access.paired(None) and not access.paired("race_control=") and not PhoneAccess().paired(cookie)
    with pytest.raises(PermissionError):
        access.pair("10.0.0.5", "קוד")


def test_the_computer_shows_a_link_for_every_network(web, monkeypatch):  # noqa: F811
    assert web.json("GET", "/api/phone")[1] == {"on": False}  # without --phone
    monkeypatch.setattr(server_module, "local_addresses", lambda car_ip: ["172.16.11.7", "192.168.1.20"])
    info = phone_info("0.0.0.0", 8000, "012345")
    assert info["on"] and info["code"] == "012345"
    assert [link["url"] for link in info["links"]] == ["http://172.16.11.7:8000", "http://192.168.1.20:8000"]
    assert info["links"][0]["qr"] == qr.svg("http://172.16.11.7:8000/#/pair/012345")


@pytest.mark.parametrize("bound, header, ok", [
    ("127.0.0.1", "localhost:8000", True), ("127.0.0.1", "192.168.1.20:8000", False),
    ("0.0.0.0", "192.168.1.20:8000", True), ("0.0.0.0", "localhost:8000", True), ("0.0.0.0", "[::1]:8000", True),
    ("0.0.0.0", "evil.example:8000", False), ("0.0.0.0", None, False)])
def test_a_foreign_name_for_this_computer_is_refused(bound, header, ok):
    assert host_allowed(bound, header) is ok


def test_the_cars_network_comes_first(monkeypatch):
    found = [(socket.AF_INET, 0, 0, "", (a, 0)) for a in ("127.0.0.1", "169.254.3.3", "192.168.1.20", "172.16.11.7")]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: found)
    monkeypatch.setattr("src.dashboard.access._route_address", lambda target: "192.168.1.20")
    assert local_addresses("172.16.11.1") == ["172.16.11.7", "192.168.1.20"]


@pytest.mark.parametrize("text", ["http://10.0.0.5:8000/#/pair/012345", "http://192.168.100.200:65535/#/pair/999999",
                                  "http://1.1.1.1:80"])
def test_the_qr_code_can_be_read(text):
    picture = np.pad(np.array(qr.matrix(text)), 4)
    picture = (255 * (1 - np.kron(picture, np.ones((8, 8))))).astype(np.uint8)
    assert cv2.QRCodeDetector().detectAndDecode(picture)[0] == text


def test_the_qr_code_refuses_too_much_text():
    with pytest.raises(ValueError, match="too long"):
        qr.matrix("x" * 107)


def test_only_the_phone_flag_opens_the_website_to_the_network(monkeypatch):
    import main
    asked = []
    monkeypatch.setattr(server_module, "serve", lambda **kw: asked.append(kw["host"]))
    for line in ("dashboard", "dashboard --phone"):
        args = main.build_parser().parse_args(line.split())
        args.func(args)
    assert asked == ["127.0.0.1", "0.0.0.0"]
