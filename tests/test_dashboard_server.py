"""The dashboard's HTTP API on a real server (ephemeral port, temporary folders): run list, run
detail / telemetry / summary, notes & tags, Range streaming, phone upload / offset / removal,
import of outputs/live, request guards, and missing ffmpeg / files."""

import http.client
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.dashboard import media as media_mod
from src.dashboard.media import MediaCache, find_ffmpeg, parse_probe
from src.dashboard.server import make_server, parse_range
from src.io.video_writer import VideoWriter
from src.runs import archive
from tests.test_run_archive import make_run

FFMPEG = find_ffmpeg()
RUN = "2026-12-15_14-30-00_pink_0x95"


def write_h264(path: Path, frames: int = 12) -> None:
    writer = VideoWriter(str(path), 25.0)
    for i in range(frames):
        img = np.full((120, 160, 3), i * 20 % 255, np.uint8)
        writer.write(img)
    writer.release()


def write_mp4v(path: Path, frames: int = 12) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 120))
    for i in range(frames):
        w.write(np.full((120, 160, 3), i * 20 % 255, np.uint8))
    w.release()


class Client:
    def __init__(self, port: int) -> None:
        self.port = port

    def request(self, method, path, body=None, headers=None, json_body=None, mutate=True):
        h = dict(headers or {})
        if json_body is not None:
            body = json.dumps(json_body).encode()
            h["Content-Type"] = "application/json"
        if mutate and method in ("POST", "PUT", "DELETE"):
            h.setdefault("X-Dashboard", "1")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request(method, path, body=body, headers=h)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, dict(r.getheaders()), data

    def json(self, method, path, **kw):
        status, headers, data = self.request(method, path, **kw)
        return status, json.loads(data) if data else None


@pytest.fixture
def dash(tmp_path):
    """A server over runs/<RUN> (CSV + H.264 overlay) and an unarchived live session."""
    runs, live = tmp_path / "runs", tmp_path / "live"
    run = make_run(runs / RUN)
    write_h264(run / "overlay.mp4")
    make_run(live)
    with open(live / "log.csv", "a", encoding="utf-8") as f:  # another session than the archived one
        f.write("1.200,30,50.0,0.0\n")
    servers = []

    def start(media=None):
        server = make_server("127.0.0.1", 0, runs, live, media=media or MediaCache())
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        servers.append(server)
        return Client(server.server_address[1])

    yield start, runs, live
    for s in servers:
        s.shutdown()
        s.server_close()


# ------------------------------------------------------------------ pure helpers
def test_parse_range():
    assert parse_range(None, 100) is None
    assert parse_range("bytes=0-", 100) == (0, 99)
    assert parse_range("bytes=10-19", 100) == (10, 19)
    assert parse_range("bytes=90-500", 100) == (90, 99)
    assert parse_range("bytes=-30", 100) == (70, 99)
    assert parse_range("bytes=0-1,5-6", 100) is None      # multi-range: whole file
    for bad in ("bytes=100-", "bytes=50-10", "bytes=-0"):
        with pytest.raises(ValueError):
            parse_range(bad, 100)


def test_parse_probe_reads_codec_pixel_format_and_audio():
    text = ("  Duration: 00:01:02.50, start: 0.000000, bitrate: 1373 kb/s\n"
            "  Stream #0:0[0x1](und): Video: hevc (Main 10) (hvc1 / 0x31637668), yuv420p10le(tv, bt2020nc), "
            "1920x1080, 9000 kb/s, 29.97 fps, 30 tbr\n"
            "  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 44100 Hz, stereo\n")
    p = parse_probe(text)
    assert (p.codec, p.pix_fmt, p.width, p.height, p.fps, p.audio) == ("hevc", "yuv420p10le", 1920, 1080, 29.97, "aac")
    assert p.duration_s == pytest.approx(62.5)
    assert not media_mod.is_browser_playable(Path("a.mp4"), p)


# ------------------------------------------------------------------ reading
def test_list_runs_detail_telemetry_and_summary(dash):
    start, runs, live = dash
    c = start()
    status, data = c.json("GET", "/api/runs")
    assert status == 200 and [r["run_id"] for r in data["runs"]] == [RUN]
    run = data["runs"][0]
    assert run["summary"]["lane_found_pct"] == 76.0 and run["summary"]["stop_events"] == 1
    assert data["live"]["run_id"] == "_live" and data["live"]["live"]["files"]
    assert any(k["key"] == "vision_ms_p95" for k in data["kpis"])
    status, detail = c.json("GET", f"/api/runs/{RUN}")
    assert status == 200 and detail["videos"] == ["overlay.mp4"] and not detail["read_only"]
    assert detail["fps"] == pytest.approx(25.0, abs=0.01)
    status, tel = c.json("GET", f"/api/runs/{RUN}/telemetry")
    assert tel["rows"] == 30 and len(tel["columns"]["wheel"]) == 30 and tel["mode"][0] == "MANUAL"
    assert {"lost_lane", "stop", "full_lock", "manual"} <= {e["kind"] for e in tel["events"]}
    status, headers, md = c.request("GET", f"/api/runs/{RUN}/summary.md")
    assert status == 200 and headers["Content-Type"].startswith("text/markdown") and RUN in md.decode()
    status, page = c.request("GET", "/")[0], c.request("GET", "/static/app.js")
    assert status == 200 and page[0] == 200
    assert c.request("GET", "/static/../server.py")[0] == 404


def test_unknown_and_unsafe_ids_are_404(dash):
    c = dash[0]()
    for path in ("/api/runs/nope", "/api/runs/..%2F..%2Fmain.py", "/api/runs/.cache",
                 f"/api/runs/{RUN}/video/log.csv", f"/api/runs/{RUN}/video/..%2Flog.csv", "/api/nothing"):
        assert c.request("GET", path)[0] == 404, path


# ------------------------------------------------------------------ writing
def test_notes_and_tags_persist_and_are_validated(dash):
    start, runs, _ = dash
    c = start()
    status, body = c.json("POST", f"/api/runs/{RUN}/meta", json_body={"notes": "wide in T3", "tags": ["T3", "wide"]})
    assert status == 200 and body == {"notes": "wide in T3", "tags": ["T3", "wide"]}
    meta = archive.read_meta(runs / RUN)
    assert meta["notes"] == "wide in T3" and meta["tags"] == ["T3", "wide"]
    assert c.json("POST", f"/api/runs/{RUN}/meta", json_body={"summary": {}})[0] == 400
    assert c.json("POST", f"/api/runs/{RUN}/meta", json_body={"tags": "a"})[0] == 200
    assert c.json("POST", f"/api/runs/{RUN}/meta", body=b"not json", headers={"Content-Type": "application/json"})[0] == 400
    assert c.json("POST", "/api/runs/_live/meta", json_body={"notes": "x"})[0] == 409  # import first


def test_mutations_need_the_dashboard_header_and_a_local_host(dash):
    start, runs, _ = dash
    c = start()
    status, _ = c.json("POST", f"/api/runs/{RUN}/meta", json_body={"notes": "csrf"}, mutate=False)
    assert status == 403 and (archive.read_meta(runs / RUN) or {}).get("notes") != "csrf"
    assert c.request("GET", "/api/runs", headers={"Host": "evil.example:8000"})[0] == 403
    assert c.request("GET", "/api/runs", headers={"Host": "localhost:8000"})[0] == 200


def test_video_range_requests(dash):
    start, runs, _ = dash
    c = start()
    size = (runs / RUN / "overlay.mp4").stat().st_size
    status, headers, data = c.request("GET", f"/api/runs/{RUN}/video/overlay.mp4", headers={"Range": "bytes=10-109"})
    assert status == 206 and len(data) == 100 and headers["Content-Range"] == f"bytes 10-109/{size}"
    assert data == (runs / RUN / "overlay.mp4").read_bytes()[10:110]
    assert headers["Accept-Ranges"] == "bytes" and headers["Content-Type"] == "video/mp4"
    status, headers, data = c.request("GET", f"/api/runs/{RUN}/video/overlay.mp4", headers={"Range": "bytes=-16"})
    assert status == 206 and len(data) == 16
    status, headers, data = c.request("GET", f"/api/runs/{RUN}/video/overlay.mp4")
    assert status == 200 and len(data) == size
    status, headers, _ = c.request("GET", f"/api/runs/{RUN}/video/overlay.mp4", headers={"Range": f"bytes={size}-"})
    assert status == 416 and headers["Content-Range"] == f"bytes */{size}"
    status, headers, data = c.request("HEAD", f"/api/runs/{RUN}/video/overlay.mp4")
    assert status == 200 and headers["Content-Length"] == str(size) and data == b""
    assert c.request("GET", f"/api/runs/{RUN}/video/original.mp4")[0] == 404  # optional file missing


def test_phone_upload_offset_and_removal(dash):
    start, runs, _ = dash
    c = start()
    clip = runs.parent / "clip.mp4"
    write_h264(clip, frames=20)
    status, entry = c.json("PUT", f"/api/runs/{RUN}/phone?name=IMG_0001.MP4", body=clip.read_bytes())
    assert status == 201 and entry["file"] == "phone_1.mp4" and entry["offset_s"] == 0.0
    assert (runs / RUN / "phone_1.mp4").read_bytes() == clip.read_bytes()
    assert not list((runs / RUN).glob(".*uploading"))
    status, st = c.json("GET", f"/api/runs/{RUN}/media/phone_1.mp4")
    assert st["state"] == "ready" and not st["transcoded"]
    assert c.request("GET", f"/api/runs/{RUN}/video/phone_1.mp4", headers={"Range": "bytes=0-9"})[0] == 206
    status, entry = c.json("POST", f"/api/runs/{RUN}/phone/phone_1.mp4", json_body={"offset_s": -4.32})
    assert status == 200 and archive.read_meta(runs / RUN)["phone_videos"][0]["offset_s"] == -4.32
    assert c.json("POST", f"/api/runs/{RUN}/phone/phone_1.mp4", json_body={"offset_s": "soon"})[0] == 400
    assert c.json("POST", f"/api/runs/{RUN}/phone/phone_9.mp4", json_body={"offset_s": 1})[0] == 404
    assert c.json("PUT", f"/api/runs/{RUN}/phone?name=notes.txt", body=b"abc")[0] == 400
    assert c.json("PUT", f"/api/runs/{RUN}/phone?name=a.mp4", body=b"")[0] == 400
    assert c.json("PUT", "/api/runs/_live/phone?name=a.mp4", body=b"abc")[0] == 409
    status, _ = c.json("DELETE", f"/api/runs/{RUN}/phone/phone_1.mp4")
    assert status == 200 and not (runs / RUN / "phone_1.mp4").exists()
    assert archive.read_meta(runs / RUN)["phone_videos"] == []


def test_import_live_endpoint(dash):
    start, runs, live = dash
    c = start()
    status, body = c.json("POST", "/api/import-live", json_body={})
    assert status == 201 and (runs / body["run_id"] / "log.csv").exists()
    status, data = c.json("GET", "/api/runs")
    assert data["live"] is None and len(data["runs"]) == 2
    assert c.json("POST", "/api/import-live", json_body={})[0] == 400       # nothing left to import
    assert c.request("GET", "/api/runs/_live")[0] == 404


# ------------------------------------------------------------------ media: missing ffmpeg / transcoding
def test_non_browser_video_without_ffmpeg_is_reported_not_crashed(dash):
    start, runs, _ = dash
    write_mp4v(runs / RUN / "original.mp4")
    c = start(media=MediaCache(ffmpeg=None))
    status, st = c.json("GET", f"/api/runs/{RUN}/media/original.mp4")
    assert status == 200 and st["state"] == "unavailable" and "ffmpeg" in st["error"]
    assert c.json("POST", f"/api/runs/{RUN}/media/original.mp4/prepare")[1]["state"] == "unavailable"
    assert c.request("GET", f"/api/runs/{RUN}/video/original.mp4")[0] == 409
    assert c.json("GET", f"/api/runs/{RUN}/media/overlay.mp4")[1]["state"] == "ready"  # H.264 still plays


@pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg (imageio-ffmpeg) installed")
def test_mp4v_video_is_transcoded_once_and_streamed(dash):
    start, runs, _ = dash
    write_mp4v(runs / RUN / "original.mp4", frames=12)
    cache = MediaCache()
    c = start(media=cache)
    assert c.json("GET", f"/api/runs/{RUN}/media/original.mp4")[1]["state"] == "needs_transcode"
    assert c.request("GET", f"/api/runs/{RUN}/video/original.mp4")[0] == 409
    assert c.json("POST", f"/api/runs/{RUN}/media/original.mp4/prepare")[1]["state"] in ("transcoding", "ready")
    st = cache.wait(runs / RUN / "original.mp4", timeout=60)
    assert st["state"] == "ready" and st["transcoded"]
    cached = runs / RUN / ".cache" / "original.mp4.browser.mp4"
    probe = cache.probe(cached)
    assert probe.codec == "h264" and probe.pix_fmt == "yuv420p"
    cap = cv2.VideoCapture(str(cached))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12  # every frame kept: frame <-> CSV row sync
    cap.release()
    status, _, data = c.request("GET", f"/api/runs/{RUN}/video/original.mp4", headers={"Range": "bytes=0-99"})
    assert status == 206 and data[4:8] == b"ftyp"
    (cached).unlink()  # a deleted cache is simply made again
    assert c.json("GET", f"/api/runs/{RUN}/media/original.mp4")[1]["state"] == "needs_transcode"


def test_runs_without_videos_or_telemetry_still_load(dash):
    start, runs, _ = dash
    (runs / "2026-01-01_00-00-00_dark_0x90").mkdir()
    archive.write_meta(runs / "2026-01-01_00-00-00_dark_0x90", {"run_id": "x", "status": "error"})
    make_run(runs / "2026-01-02_00-00-00_light_0x90", diagnostics=False)
    c = start()
    status, data = c.json("GET", "/api/runs")
    assert status == 200 and len(data["runs"]) == 3
    status, tel = c.json("GET", "/api/runs/2026-01-01_00-00-00_dark_0x90/telemetry")
    assert status == 200 and tel["rows"] == 0 and tel["events"] == []
    status, detail = c.json("GET", "/api/runs/2026-01-01_00-00-00_dark_0x90")
    assert detail["videos"] == [] and detail["meta"]["notes"] == ""
    status, tel = c.json("GET", "/api/runs/2026-01-02_00-00-00_light_0x90/telemetry")
    assert tel["source"] == "log.csv" and "found" not in tel["columns"]
    assert c.request("GET", "/api/runs/2026-01-02_00-00-00_light_0x90/video/overlay.mp4")[0] == 404
