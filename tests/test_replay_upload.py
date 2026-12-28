"""The dashboard's "Upload video" button: a user's own clip goes in, the overlay, CSV and telemetry come
out - and everything that is not a usable video is refused without leaving anything behind."""

import threading
import time
from urllib.parse import quote

import pytest

import main
from src.dashboard.media import find_ffmpeg
from src.dashboard.replays import ReplayJobs
from src.dashboard.server import make_server
from src.runs import archive
from tests.test_dashboard_server import Client, write_mp4v
from tests.test_edge_cases import write_clip

pytestmark = pytest.mark.skipif(find_ffmpeg() is None, reason="no ffmpeg (imageio-ffmpeg) installed")


@pytest.fixture
def replay_server(tmp_path):
    server = make_server("127.0.0.1", 0, tmp_path / "runs", tmp_path / "live", replays_dir=tmp_path / "replays")
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield Client(server.server_address[1]), server.app.replays
    for entry in server.app.replays.list():
        server.app.replays.delete(entry["run_id"])
    server.shutdown()
    server.server_close()


def upload(client, data, name="clip.mp4", query="&theme=dark"):
    return client.json("PUT", f"/api/replays?name={quote(name)}{query}", body=data)


def test_an_uploaded_video_becomes_a_run_with_overlay_csv_and_telemetry(replay_server, tmp_path):
    client, jobs = replay_server
    status, entry = upload(client, write_clip(tmp_path / "a.mp4", 12).read_bytes(), "הנהיגה שלי.MP4")
    assert status == 201 and entry["original_name"] == "הנהיגה שלי.MP4" and entry["theme"] == "dark"
    run, done = entry["run_id"], jobs.wait(entry["run_id"], 60)
    assert done["status"] == "finished" and done["progress"] == 1.0 and done["error"] is None
    assert done["summary"]["frames"] == 12 and done["summary"]["lane_found_pct"] == 100.0
    assert (jobs.dir / run / "log.csv").read_text().startswith("time,frame,wheel,speed")
    assert not (jobs.dir / run / ".upload").exists()  # original.mp4 is the recorded copy
    status, detail = client.json("GET", f"/api/runs/{run}")
    assert detail["videos"] == ["overlay.mp4", "original.mp4"] and not detail["read_only"]
    assert client.json("GET", f"/api/runs/{run}/telemetry")[1]["rows"] == 12
    assert client.json("GET", f"/api/runs/{run}/media/overlay.mp4")[1]["state"] == "ready"
    assert client.request("GET", f"/api/runs/{run}/video/overlay.mp4", headers={"Range": "bytes=0-9"})[0] == 206
    assert client.json("GET", "/api/runs")[1]["runs"] == []  # not mixed up with the live runs
    assert [r["run_id"] for r in client.json("GET", "/api/replays")[1]["replays"]] == [run]
    assert client.json("DELETE", f"/api/replays/{run}")[0] == 200 and not (jobs.dir / run).exists()


def test_other_codecs_and_our_own_cars_camera(replay_server, tmp_path):
    client, jobs = replay_server
    write_mp4v(tmp_path / "old.mp4", 12)
    status, entry = upload(client, (tmp_path / "old.mp4").read_bytes(), query="&theme=pink&camera=car")
    done = jobs.wait(entry["run_id"], 60)
    assert status == 201 and done["status"] == "finished" and done["camera"] == "car"
    assert done["summary"]["frames"] == 12 and done["summary"]["lane_found_pct"] == 0.0  # a flat colour: no lane


@pytest.mark.parametrize("name, body, query", [
    ("notes.txt", b"abc", ""), ("noextension", b"abc", ""), ("", b"abc", ""), ("a.mp4", b"", ""),
    ("text.mp4", b"not a video at all", ""), ("a.mp4", b"abc", "&theme=green"), ("a.mp4", b"abc", "&camera=drone"),
], ids=["text file", "no extension", "no name", "empty", "text named .mp4", "unknown theme", "unknown camera"])
def test_bad_uploads_are_refused_and_leave_nothing_behind(replay_server, name, body, query):
    client, jobs = replay_server
    status, answer = upload(client, body, name, query)
    assert status == 400 and answer["error"]
    assert not jobs.dir.exists() or not list(jobs.dir.iterdir())
    assert client.json("GET", "/api/replays") == (200, {"replays": []})


def test_a_foreign_web_page_cannot_upload_and_ids_cannot_leave_the_folder(replay_server, tmp_path):
    client, jobs = replay_server
    assert client.request("PUT", "/api/replays?name=a.mp4", body=b"abc", mutate=False)[0] == 403
    outside = tmp_path / "keep"
    outside.mkdir()
    for bad in ("..%2Fkeep", "..", "nope", "%2e%2e%2fkeep"):
        assert client.request("DELETE", f"/api/replays/{bad}")[0] == 404
    assert outside.is_dir()
    entry = upload(client, write_clip(tmp_path / "a.mp4", 2).read_bytes(), "../../evil.mp4")[1]
    assert entry["original_name"] == "evil.mp4" and (jobs.dir / entry["run_id"]).is_dir()


def test_a_damaged_video_fails_alone_and_the_next_one_still_runs(replay_server, tmp_path):
    client, jobs = replay_server
    good = write_clip(tmp_path / "good.mp4", 40).read_bytes()
    header_only = bytearray(good)
    media = good.index(b"mdat") + 4
    header_only[media:] = bytes(len(good) - media)  # valid index, every picture zeroed
    first, second = upload(client, bytes(header_only))[1], upload(client, good)[1]
    assert first["run_id"] != second["run_id"]
    broken, fine = jobs.wait(first["run_id"], 60), jobs.wait(second["run_id"], 60)
    assert broken["status"] == "error" and broken["error"]
    assert fine["status"] == "finished" and fine["summary"]["frames"] == 40


def test_cancelling_stops_the_job_and_removes_the_folder(replay_server, tmp_path):
    client, jobs = replay_server
    long_clip = write_clip(tmp_path / "long.mp4", 400, (1280, 720)).read_bytes()
    running, waiting = upload(client, long_clip)[1]["run_id"], upload(client, long_clip)[1]["run_id"]
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and client.json("GET", "/api/replays")[1]["replays"][-1]["status"] != "running":
        time.sleep(0.05)
    for run in (waiting, running):
        assert client.json("DELETE", f"/api/replays/{run}")[0] == 200 and not (jobs.dir / run).exists()
    assert client.json("GET", "/api/replays")[1]["replays"] == []


def test_a_job_cut_off_by_a_server_restart_is_shown_as_interrupted(tmp_path):
    folder = ReplayJobs(tmp_path).new_folder()
    archive.write_meta(folder, {"run_id": folder.name, "status": "running", "replay": {"original_name": "a.mp4"}})
    assert [r["status"] for r in ReplayJobs(tmp_path).list()] == ["interrupted"]


def test_video_overlay_without_input_opens_the_upload_page(monkeypatch):
    calls = []
    monkeypatch.setattr("src.dashboard.server.serve", lambda **kw: calls.append(kw))
    assert main.main(["video-overlay"]) == 0
    assert calls == [{"port": 0, "open_browser": True, "page": "#replay"}]
