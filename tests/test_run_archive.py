"""Run archive: run ids, run_meta.json, KPIs / events, the live recorder, importing outputs/live,
phone attachments, the Markdown summary, .gitignore safety and the ``live`` integration."""

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

import main
from src.runs import archive
from src.runs.archive import (LiveRunRecorder, import_live, make_run_id, mirror_run, read_meta,
                              unarchived_live, update_phone_video, update_user_fields)
from src.runs.metrics import compute_summary, detect_events, load_telemetry, spans
from src.runs.report import markdown_summary

REPO = Path(__file__).resolve().parents[1]
WHITE_TRACK = REPO / "videos" / "white_track.mp4"
DIAG_HEADER = "time,frame,found,confidence,offset,lookahead,curvature,wheel,speed,steering_byte,throttle_byte," \
              "vision_ms,pc_latency_ms,mode"


def _diag_rows():
    """30 frames with known events (see test_events_and_kpis_of_a_known_run)."""
    rows = []
    for i in range(30):
        mode = "MANUAL" if i < 5 else "AUTO"
        found = 0 if i < 5 or 15 <= i <= 19 or i == 27 else 1
        speed = 0.0 if i < 7 or 16 <= i <= 19 else 50.0
        wheel = 100.0 if 10 <= i <= 12 else 0.0 if 24 <= i <= 25 else 50.0
        steering = 0xC0 if wheel == 100 else 0x40 if wheel == 0 else 0x75
        throttle = 0x80 if speed == 0 else 0x96
        vision = 20.0 if i >= 28 else 5.0
        rows.append(f"{i * 0.04:.3f},{i},{found},1.00,0.100,0.200,0.000,{wheel},{speed},{steering:#04x},"
                    f"{throttle:#04x},{vision},{vision + 1},{mode}")
    return rows


def make_run(folder: Path, diagnostics=True, log=True, videos=()) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rows = _diag_rows()
    if diagnostics:
        (folder / "diagnostics.csv").write_text(DIAG_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    if log:
        lines = ["time,frame,wheel,speed"] + [f"{r.split(',')[0]},{r.split(',')[1]},{r.split(',')[7]},{r.split(',')[8]}"
                                              for r in rows]
        (folder / "log.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name in videos:
        (folder / name).write_bytes(b"\x00" * 64)
    return folder


# ------------------------------------------------------------------ metrics
def test_spans_merge_short_gaps_and_drop_short_runs():
    mask = [1, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1]
    assert spans([bool(m) for m in mask]) == [(0, 1), (3, 3), (7, 7), (9, 11)]
    assert spans([bool(m) for m in mask], merge_gap=1) == [(0, 3), (7, 11)]
    assert spans([bool(m) for m in mask], min_len=3) == [(9, 11)]
    assert spans([]) == []


def test_events_and_kpis_of_a_known_run(tmp_path):
    run = make_run(tmp_path / "r")
    tel = load_telemetry(run)
    assert tel["source"] == "diagnostics.csv" and tel["rows"] == 30
    events = detect_events(tel)
    kinds = [(e["kind"], e["start"], e["end"], e.get("direction")) for e in events]
    assert ("manual", 0, 4, None) in kinds
    assert ("lost_lane", 15, 19, None) in kinds            # 5 frames, AUTO
    assert not any(k[0] == "lost_lane" and k[1] == 27 for k in kinds)  # a single miss is no event
    assert ("stop", 16, 19, None) in kinds                 # speed 0 after moving
    assert not any(k[0] == "stop" and k[1] == 5 for k in kinds)        # start-confirm after MANUAL
    assert ("full_lock", 10, 12, "R") in kinds and ("full_lock", 24, 25, "L") in kinds
    s = compute_summary(run, fps=25.0)
    assert s["frames"] == 30 and s["auto_frames"] == 25 and s["manual_frames"] == 5
    assert s["lane_found_pct"] == 76.0                      # 19 of 25 AUTO frames
    assert s["lane_found_pct_all"] == round(100 * 19 / 30, 1)
    assert s["lost_lane_events"] == 1 and s["lost_lane_frames"] == 5
    assert s["stop_events"] == 1
    assert s["full_lock_pct"] == 20.0 and s["full_lock_events"] == 2
    assert s["vision_ms_median"] == 5.0 and s["vision_ms_p95"] == 13.25  # numpy linear: 5 + 0.55 * 15
    assert s["auto_duration_s"] == 1.0 and s["duration_s"] == 1.16
    assert s["steering_byte_center_seen"] == "0x75" and s["throttle_byte_max_seen"] == "0x96"


def test_log_csv_only_and_empty_folders_give_partial_kpis(tmp_path):
    s = compute_summary(make_run(tmp_path / "log_only", diagnostics=False))
    assert s["source"] == "log.csv" and s["frames"] == 30
    assert s["lane_found_pct"] is None and s["vision_ms_p95"] is None   # not recorded there
    assert s["stop_events"] is not None and s["full_lock_events"] == 2
    empty = compute_summary(tmp_path / "missing")
    assert empty["frames"] == 0 and empty["source"] is None and empty["lane_found_pct"] is None


# ------------------------------------------------------------------ ids, meta, git
def test_run_id_format_and_collisions(tmp_path):
    t = datetime(2026, 12, 15, 14, 30, 0)
    assert make_run_id(t, "pink", 0x95, tmp_path) == "2026-12-15_14-30-00_pink_0x95"
    (tmp_path / "2026-12-15_14-30-00_pink_0x95").mkdir()
    assert make_run_id(t, "pink", 0x95, tmp_path) == "2026-12-15_14-30-00_pink_0x95_2"
    assert archive.is_valid_run_id("2026-12-15_14-30-00_pink_0x95")
    for bad in ("", "..", "../x", "a/b", ".hidden", "a\\b"):
        assert not archive.is_valid_run_id(bad)


def test_git_info_inside_and_outside_a_repository(tmp_path):
    info = archive.git_info(REPO)
    if info["commit"] is None:
        pytest.skip("git not available")
    assert len(info["commit"]) == 40 and info["short"] == info["commit"][:7] and isinstance(info["dirty"], bool)
    outside = archive.git_info(tmp_path)
    assert outside["commit"] is None and outside["dirty"] is None


def test_user_fields_are_validated_and_saved(tmp_path):
    run = make_run(tmp_path / "r")
    meta = update_user_fields(run, notes="ran wide\nin the hairpin", tags="hairpin, lap-2,  HAIRPIN , <b>x</b>")
    assert meta["tags"] == ["hairpin", "lap-2", "bx/b"]
    saved = read_meta(run)
    assert saved["notes"] == "ran wide\nin the hairpin" and saved["tags"] == meta["tags"]
    assert saved["summary"]["frames"] == 30                 # a folder without meta gets one
    with pytest.raises(ValueError):
        update_user_fields(run, notes="x" * (archive.MAX_NOTES_CHARS + 1))
    with pytest.raises(ValueError):
        update_user_fields(run, tags=[1, 2])
    assert read_meta(run)["notes"] == "ran wide\nin the hairpin"   # a rejected edit changes nothing


def test_phone_videos_attach_offset_and_remove(tmp_path):
    run = make_run(tmp_path / "r")
    name = archive.next_phone_filename(run, "IMG_1234.MOV")
    assert name == "phone_1.mov"
    (run / name).write_bytes(b"x")
    archive.attach_phone_video(run, name, "IMG_1234.MOV")
    assert archive.next_phone_filename(run, "b.mp4") == "phone_2.mp4"
    with pytest.raises(ValueError):
        archive.next_phone_filename(run, "notes.txt")
    entry = update_phone_video(run, name, offset_s=-3.25, label="top-down")
    assert entry["offset_s"] == -3.25 and read_meta(run)["phone_videos"][0]["label"] == "top-down"
    for bad in ("1.5", True, float("nan"), 99999):
        with pytest.raises(ValueError):
            update_phone_video(run, name, offset_s=bad)
    with pytest.raises(KeyError):
        update_phone_video(run, "phone_9.mp4", offset_s=1.0)
    archive.remove_phone_video(run, name)
    assert not (run / name).exists() and read_meta(run)["phone_videos"] == []


# ------------------------------------------------------------------ recorder + mirror
class _Args:
    track_theme, max_throttle, min_throttle = "pink", 0x95, 0x8C
    steer_left_byte, steer_center_byte, steer_right_byte = 0x40, 0x75, 0xC0
    steer_throttle_boost, pid, vision_config = 4, None, None


def test_recorder_writes_meta_at_start_and_finish_and_mirrors(tmp_path, capsys):
    run, live = tmp_path / "runs" / "r1", tmp_path / "live"
    live.mkdir()
    (live / "overlay.mp4").write_bytes(b"old run")    # an artifact this run will not have
    (live / "phone_clip.mp4").write_bytes(b"keep me")  # not an artifact: left alone
    rec = LiveRunRecorder(run, "r1", _Args(), argv=["live", "--track-theme", "pink", "--max-throttle", "0x95"],
                          mirror_to=live, git={"commit": "a" * 40, "short": "aaaaaaa", "dirty": True})
    rec.start(theme="pink", pid_config={"kp": 1.0}, video_fps=25.0)
    started = read_meta(run)
    assert started["status"] == "running" and started["command"] == \
        "python main.py live --track-theme pink --max-throttle 0x95"
    assert started["flags"]["max_throttle"] == "0x95" and started["flags"]["steer_center_byte"] == "0x75"
    assert started["resolved"]["pid_config"] == {"kp": 1.0} and started["git"]["dirty"] is True
    make_run(run)                                       # the loop records meanwhile...
    update_user_fields(run, notes="typed in the dashboard during the run")  # ...and the user edits
    meta = rec.finish("finished", theme_summary="pink")
    assert meta["status"] == "finished" and meta["ended_at"] and meta["duration_s"] >= 0
    assert meta["summary"]["frames"] == 30 and meta["files"] == ["log.csv", "diagnostics.csv"]
    assert read_meta(run)["notes"] == "typed in the dashboard during the run"   # not overwritten
    assert (live / "log.csv").read_bytes() == (run / "log.csv").read_bytes()
    assert read_meta(live)["run_id"] == "r1"
    assert not (live / "overlay.mp4").exists()          # stale artifact of the previous run removed
    assert (live / "phone_clip.mp4").read_bytes() == b"keep me"
    assert unarchived_live(live, tmp_path / "runs") is None   # the mirror counts as archived


def test_recorder_never_raises(tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    rec = LiveRunRecorder(blocker / "run", "r", _Args(), git={})
    assert rec.start(theme="pink", pid_config=None, video_fps=25.0) is not None  # could not write: warns
    assert "could not write" in capsys.readouterr().out
    assert LiveRunRecorder(tmp_path / "x", "x", _Args()).finish("finished") is None  # never started


# ------------------------------------------------------------------ import of outputs/live
def test_unarchived_legacy_session_is_imported_once(tmp_path):
    live, runs = make_run(tmp_path / "live", videos=("overlay.mp4",)), tmp_path / "runs"
    info = unarchived_live(live, runs)
    assert info is not None and not info["has_meta"] and "log.csv" in info["files"]
    run_id = import_live(live, runs)
    assert run_id.endswith("_imported") and archive.is_valid_run_id(run_id)
    meta = read_meta(runs / run_id)
    assert meta["status"] == "imported" and meta["git"] is None and meta["summary"]["frames"] == 30
    assert meta["inferred"]["steering_byte_center_seen"] == "0x75"
    assert set(meta["files"]) == {"overlay.mp4", "log.csv", "diagnostics.csv"}
    assert unarchived_live(live, runs) is None and not (live / archive.META_NAME).exists()  # live untouched
    with pytest.raises(ValueError):
        import_live(live, runs)
    assert unarchived_live(tmp_path / "nothing", runs) is None


def test_session_recorded_with_out_live_keeps_its_meta_on_import(tmp_path):
    live, runs = tmp_path / "live", tmp_path / "runs"
    rec = LiveRunRecorder(live, "2026-12-15_10-00-00_pink_0x95", _Args(), git={"commit": None})
    rec.start(theme="pink", pid_config=None, video_fps=25.0)
    make_run(live)
    rec.finish("interrupted")
    run_id = import_live(live, runs)
    assert run_id == "2026-12-15_10-00-00_pink_0x95"
    meta = read_meta(runs / run_id)
    assert meta["status"] == "interrupted" and meta["flags"]["max_throttle"] == "0x95"


def test_markdown_summary_has_what_a_debugging_session_needs(tmp_path):
    run = make_run(tmp_path / "r")
    meta = {**archive.base_meta("r", run), "command": "python main.py live --track-theme pink",
            "flags": {"track_theme": "pink", "max_throttle": "0x95", "steer_center_byte": "0x75"},
            "git": {"commit": "b" * 40, "short": "bbbbbbb", "branch": "main", "dirty": True, "changed_files": ["main.py"]},
            "video_fps": 25.0, "summary": compute_summary(run, 25.0), "notes": "hairpin exit",
            "phone_videos": [{"file": "phone_1.mp4", "original_name": "IMG.MOV", "offset_s": -1.5}]}
    md = markdown_summary(meta, run, detect_events(load_telemetry(run)))
    for needle in ("python main.py live --track-theme pink", "max_throttle=0x95", "`bbbbbbb`", "dirty working tree",
                   "| Lane found (AUTO) | 76 % |", "lost lane: frames 15-19", "offset_s = -1.5", "hairpin exit",
                   str(run.resolve())):
        assert needle in md, needle


# ------------------------------------------------------------------ .gitignore
def test_gitignore_keeps_every_race_but_no_caches_or_uploads():
    """The assignment asks for every race's videos and CSV, so they belong in git; temporary files do not."""
    if shutil.which("git") is None or archive.git_info(REPO)["commit"] is None:
        pytest.skip("git not available")
    run = "outputs/runs/2026-12-15_14-30-00_pink_0x95/"
    for path, ignored in ((run + "original.mp4", False), (run + "overlay.mp4", False), (run + "phone_1.mp4", False),
                          (run + "log.csv", False), (run + "run_meta.json", False),
                          (run + ".cache/a.mp4", True), (run + ".phone_1.mp4.uploading", True),
                          ("outputs/replays/2026-12-28_10-00-00_replay/overlay.mp4", True), ("outputs/live/original.mp4", True)):
        out = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=REPO)
        assert out.returncode == (0 if ignored else 1), f"{path}: ignored should be {ignored}"
    tracked = subprocess.run(["git", "ls-files", "outputs/video_1", "outputs/video_4", "outputs/benchmark"],
                             cwd=REPO, capture_output=True, text=True).stdout.split()
    assert "outputs/video_1/overlay.mp4" in tracked and "outputs/video_4/log.csv" in tracked


# ------------------------------------------------------------------ live mode integration
def test_live_parser_archive_flags():
    args = main.build_parser().parse_args(["live"])
    assert args.runs_dir == str(archive.RUNS_DIR) and not args.no_archive and args.out is None
    assert main.build_parser().parse_args(["live", "--no-archive", "--runs-dir", "x"]).runs_dir == "x"
    d = main.build_parser().parse_args(["dashboard", "--port", "8123"])
    assert d.port == 8123 and d.host == "127.0.0.1"


@pytest.mark.skipif(not WHITE_TRACK.exists(), reason="videos/white_track.mp4 not present")
def test_live_dry_run_is_archived_with_run_meta(tmp_path, monkeypatch):
    runs, live = tmp_path / "runs", tmp_path / "live"
    monkeypatch.setattr(main, "LIVE_DIR", live)  # never touch the real outputs/live in tests
    argv = ["live", "--url", str(WHITE_TRACK), "--dry-run", "--headless", "--max-frames", "15",
            "--track-theme", "light", "--max-throttle", "0x95", "--steer-center-byte", "0x75",
            "--runs-dir", str(runs)]
    assert main.main(argv) == 0
    (run,) = list(runs.iterdir())
    assert run.name.endswith("_light_0x95")
    meta = read_meta(run)
    assert meta["run_id"] == run.name and meta["status"] == "finished"
    assert meta["argv"] == argv and meta["command"].startswith("python main.py live --url")
    assert meta["flags"]["max_throttle"] == "0x95" and meta["flags"]["steer_center_byte"] == "0x75"
    assert meta["flags"]["track_theme"] == "light" and meta["resolved"]["track_theme"] == "light"
    assert meta["resolved"]["pid_config"]["max_speed"] is not None and meta["video_fps"] > 0
    assert meta["git"]["commit"] is None or len(meta["git"]["commit"]) == 40
    assert meta["summary"]["frames"] == 15 and meta["summary"]["auto_frames"] == 15
    assert set(meta["files"]) == {"original.mp4", "overlay.mp4", "log.csv", "diagnostics.csv"}
    assert meta["notes"] == "" and meta["tags"] == [] and meta["phone_videos"] == []
    for name in ("log.csv", "diagnostics.csv", "overlay.mp4", "run_meta.json"):  # outputs/live = latest run
        assert (live / name).read_bytes() == (run / name).read_bytes()


@pytest.mark.skipif(not WHITE_TRACK.exists(), reason="videos/white_track.mp4 not present")
def test_live_with_out_records_there_without_an_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "LIVE_DIR", tmp_path / "live")
    out, runs = tmp_path / "custom", tmp_path / "runs"
    assert main.main(["live", "--url", str(WHITE_TRACK), "--dry-run", "--headless", "--max-frames", "10",
                      "--track-theme", "light", "--out", str(out), "--runs-dir", str(runs)]) == 0
    assert not runs.exists() and not (tmp_path / "live").exists()
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "finished" and meta["summary"]["frames"] == 10 and meta["mirrored_to"] is None
    assert main.main(["live", "--url", str(WHITE_TRACK), "--dry-run", "--headless", "--max-frames", "5",
                      "--track-theme", "light", "--no-record", "--runs-dir", str(runs)]) == 0
    assert not runs.exists()


def test_git_info_keeps_the_first_changed_file_name_whole(monkeypatch):
    # `git status --porcelain` starts a worktree change with a space (" M main.py"); stripping the whole
    # output cut the first name to "ain.py" in every run_meta.json.
    import subprocess

    outputs = {"rev-parse HEAD": "c" * 40 + "\n", "rev-parse --abbrev-ref HEAD": "main\n",
               "status --porcelain --untracked-files=no": " M main.py\n M src/control/pid_controller.py\n"}

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=outputs[" ".join(cmd[1:])], stderr="")

    monkeypatch.setattr(archive.subprocess, "run", fake_run)
    info = archive.git_info()
    assert info["changed_files"] == ["main.py", "src/control/pid_controller.py"] and info["dirty"]
