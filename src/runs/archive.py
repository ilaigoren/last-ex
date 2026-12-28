"""The run archive: ``outputs/runs/<run_id>/`` folders, each with its artifacts and ``run_meta.json``.

A live run (``python main.py live`` without ``--out``) records straight into its own folder,
``outputs/runs/2026-12-15_14-30-00_pink_0x95``, and when it ends the artifacts are copied to
``outputs/live/`` as before (plus ``run_meta.json``, whose ``run_id`` says it is archived).
All of this happens before the first frame and after the car has stopped: the loop itself
only writes to a different folder.

``run_meta.json`` (schema 1)::

    run_id, schema, status (running | finished | interrupted | error), started_at, ended_at,
    duration_s, command, argv, flags {track_theme, max_throttle, steer_*_byte, pid, ...},
    resolved {track_theme, theme_summary, pid_config, pid_file, pid_file_contents, ...},
    git {commit, short, branch, dirty, changed_files}, video_fps, files, summary {KPIs},
    notes, tags, phone_videos [{file, original_name, offset_s, label, added_at}]

``notes``, ``tags`` and ``phone_videos`` are the user's: the recorder never overwrites them, and
the dashboard edits only them.
"""

from __future__ import annotations

import filecmp
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.runs.metrics import compute_summary

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = Path("outputs") / "runs"
LIVE_DIR = Path("outputs") / "live"
META_NAME = "run_meta.json"
SCHEMA_VERSION = 1
ARTIFACTS = ("original.mp4", "overlay.mp4", "log.csv", "diagnostics.csv")
VIDEO_ARTIFACTS = ("overlay.mp4", "original.mp4")
CACHE_DIR = ".cache"            # the dashboard's browser-playable transcodes, inside a run folder
PHONE_EXTENSIONS = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi")
MAX_NOTES_CHARS = 20000
MAX_TAGS = 32

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
_PHONE_FILE = re.compile(r"^phone_(\d{1,4})\.([a-z0-9]{2,4})$")
_TAG_CLEAN = re.compile(r"[^\w.\-+/ ]", re.UNICODE)
_META_LOCK = threading.RLock()  # read-modify-write of run_meta.json within one process


# ------------------------------------------------------------------ small helpers
def now() -> datetime:
    return datetime.now().astimezone()


def iso(t: Optional[datetime]) -> Optional[str]:
    return t.isoformat(timespec="seconds") if t else None


def is_valid_run_id(run_id: str) -> bool:
    """Folder-name-safe: letters, digits, ``_ . -``; no leading dot (no ``..``, no paths)."""
    return bool(run_id) and bool(_RUN_ID.match(run_id)) and ".." not in run_id


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.\-]+", "-", str(text)).strip("-") or "x"


def make_run_id(started: datetime, theme: Optional[str], max_throttle: Optional[int],
                runs_dir: Path = RUNS_DIR) -> str:
    """``2026-12-15_14-30-00_pink_0x95``; ``_2``, ``_3``... if that folder already exists."""
    parts = [started.strftime("%Y-%m-%d_%H-%M-%S")]
    if theme:
        parts.append(_slug(theme))
    if max_throttle is not None:
        parts.append(f"{max_throttle:#04x}")
    base = "_".join(parts)
    run_id, k = base, 2
    while (Path(runs_dir) / run_id).exists():
        run_id, k = f"{base}_{k}", k + 1
    return run_id


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def git_info(repo: Path = REPO_ROOT, timeout: float = 5.0) -> dict:
    """Commit, branch and whether tracked files differ from it (untracked files are ignored:
    recordings and notes must not make every run 'dirty'). ``commit`` is None outside git."""
    def git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True,
                             timeout=timeout, encoding="utf-8", errors="replace")
        if out.returncode != 0:
            raise RuntimeError(out.stderr.strip() or f"git {args[0]} failed")
        return out.stdout.rstrip()  # not strip(): porcelain lines start with a status column (" M x")

    try:
        commit = git("rev-parse", "HEAD")
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        changed = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()
                   if len(line) > 3]
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return {"commit": None, "short": None, "branch": None, "dirty": None, "changed_files": [],
                "error": str(exc)[:200]}
    return {"commit": commit, "short": commit[:7], "branch": branch, "dirty": bool(changed),
            "changed_files": changed[:50]}


def _read_json_file(path: Optional[str]) -> Any:
    if not path:
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"error": f"could not read {path}: {exc}"}


def command_line(argv: Optional[Sequence[str]]) -> Optional[str]:
    return None if argv is None else "python main.py " + shlex.join(list(argv))


# ------------------------------------------------------------------ run_meta.json
def user_field_defaults() -> dict:
    return {"notes": "", "tags": [], "phone_videos": []}


def meta_path(run_dir: Path) -> Path:
    return Path(run_dir) / META_NAME


def read_meta(run_dir: Path) -> Optional[dict]:
    """The folder's ``run_meta.json``, or None if it is missing or unreadable."""
    try:
        data = json.loads(meta_path(run_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_meta(run_dir: Path, meta: dict) -> None:
    """Atomic: a reader (the dashboard, another process) never sees half a file."""
    path = meta_path(run_dir)
    tmp = path.with_name(f".{META_NAME}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(_jsonable(meta), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def present_files(run_dir: Path) -> List[str]:
    return [name for name in ARTIFACTS if (Path(run_dir) / name).is_file()]


def video_fps(run_dir: Path, meta: Optional[dict] = None) -> Optional[float]:
    """The recorded videos' frame rate: run_meta's ``video_fps``, else read from the MP4."""
    if meta and meta.get("video_fps"):
        return float(meta["video_fps"])
    for name in VIDEO_ARTIFACTS:
        path = Path(run_dir) / name
        if path.is_file():
            try:
                import cv2
                cap = cv2.VideoCapture(str(path))
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                if fps and fps > 0:
                    return float(fps)
            except Exception:
                pass
    return None


def base_meta(run_id: str, run_dir: Path) -> dict:
    """A minimal meta for a folder that has none (copied in by hand, or an older run)."""
    run_dir = Path(run_dir)
    stamps = [(run_dir / n).stat().st_mtime for n in present_files(run_dir)]
    ended = datetime.fromtimestamp(max(stamps)).astimezone() if stamps else None
    return {"schema": SCHEMA_VERSION, "run_id": run_id, "status": "unknown", "started_at": None,
            "ended_at": iso(ended), "duration_s": None, "command": None, "argv": None, "flags": {},
            "resolved": {}, "git": None, "video_fps": None, "files": present_files(run_dir),
            "summary": None, **user_field_defaults()}


def ensure_meta(run_dir: Path, run_id: Optional[str] = None, persist_summary: bool = True) -> dict:
    """The folder's meta with every field present; a missing summary is computed (and saved,
    unless the run is still recording)."""
    run_dir = Path(run_dir)
    with _META_LOCK:
        meta = read_meta(run_dir)
        created = meta is None
        if created:
            meta = base_meta(run_id or run_dir.name, run_dir)
        for key, value in user_field_defaults().items():
            meta.setdefault(key, value)
        if not isinstance(meta.get("tags"), list):
            meta["tags"] = []
        if not isinstance(meta.get("phone_videos"), list):
            meta["phone_videos"] = []
        changed = created
        if meta.get("summary") is None and present_files(run_dir):
            meta["video_fps"] = meta.get("video_fps") or video_fps(run_dir, meta)
            meta["summary"] = compute_summary(run_dir, meta.get("video_fps"))
            changed = True
        if changed and persist_summary and meta.get("status") != "running":
            try:
                write_meta(run_dir, meta)
            except OSError:
                pass  # read-only folder: still show it
        return meta


def normalize_tags(tags: Any) -> List[str]:
    """A list (or comma-separated text) of tags: trimmed, de-duplicated, at most 32 of <= 40 chars."""
    if isinstance(tags, str):
        tags = tags.split(",")
    if not isinstance(tags, (list, tuple)):
        raise ValueError("tags must be a list of strings")
    out: List[str] = []
    for tag in tags:
        if not isinstance(tag, str):
            raise ValueError("tags must be a list of strings")
        tag = " ".join(_TAG_CLEAN.sub("", tag).split())[:40]
        if tag and tag.lower() not in (t.lower() for t in out):
            out.append(tag)
    if len(out) > MAX_TAGS:
        raise ValueError(f"at most {MAX_TAGS} tags")
    return out


def update_user_fields(run_dir: Path, notes: Optional[str] = None, tags: Any = None) -> dict:
    """Set ``notes`` and / or ``tags`` in run_meta.json (other fields untouched)."""
    if notes is not None:
        if not isinstance(notes, str):
            raise ValueError("notes must be text")
        if len(notes) > MAX_NOTES_CHARS:
            raise ValueError(f"notes are limited to {MAX_NOTES_CHARS} characters")
    clean_tags = normalize_tags(tags) if tags is not None else None
    with _META_LOCK:
        meta = ensure_meta(run_dir, persist_summary=False)
        if notes is not None:
            meta["notes"] = notes
        if clean_tags is not None:
            meta["tags"] = clean_tags
        write_meta(run_dir, meta)
        return meta


# ------------------------------------------------------------------ phone videos
def phone_entry(meta: dict, filename: str) -> Optional[dict]:
    return next((p for p in meta.get("phone_videos", []) if p.get("file") == filename), None)


def is_phone_filename(name: str) -> bool:
    return bool(_PHONE_FILE.match(name or ""))


def next_phone_filename(run_dir: Path, original_name: str) -> str:
    """``phone_1.mp4``, ``phone_2.mov``... (the extension of the uploaded file)."""
    ext = Path(original_name or "").suffix.lower()
    if ext not in PHONE_EXTENSIONS:
        raise ValueError(f"unsupported video type '{ext or '?'}': use one of {', '.join(PHONE_EXTENSIONS)}")
    used = {int(m.group(1)) for p in Path(run_dir).iterdir() if (m := _PHONE_FILE.match(p.name))}
    k = 1
    while k in used:
        k += 1
    return f"phone_{k}{ext}"


def attach_phone_video(run_dir: Path, filename: str, original_name: str) -> dict:
    """Record an uploaded ``phone_N.ext`` (already in the folder) in run_meta.json, offset 0."""
    if not is_phone_filename(filename) or not (Path(run_dir) / filename).is_file():
        raise ValueError(f"no phone video {filename}")
    with _META_LOCK:
        meta = ensure_meta(run_dir, persist_summary=False)
        entry = phone_entry(meta, filename)
        if entry is None:
            entry = {"file": filename, "original_name": Path(original_name or filename).name[:200],
                     "offset_s": 0.0, "label": "", "added_at": iso(now())}
            meta["phone_videos"].append(entry)
        write_meta(run_dir, meta)
        return entry


def update_phone_video(run_dir: Path, filename: str, offset_s: Any = None, label: Any = None) -> dict:
    """Set a phone video's sync ``offset_s`` (phone time = run video time + offset_s) or label."""
    if offset_s is not None:
        if isinstance(offset_s, bool) or not isinstance(offset_s, (int, float)):
            raise ValueError("offset_s must be a number of seconds")
        if not -3600.0 <= float(offset_s) <= 3600.0:
            raise ValueError("offset_s must be within +-3600 s")
    if label is not None and not isinstance(label, str):
        raise ValueError("label must be text")
    with _META_LOCK:
        meta = ensure_meta(run_dir, persist_summary=False)
        entry = phone_entry(meta, filename)
        if entry is None:
            raise KeyError(filename)
        if offset_s is not None:
            entry["offset_s"] = round(float(offset_s), 3)
        if label is not None:
            entry["label"] = label[:200]
        write_meta(run_dir, meta)
        return entry


def remove_phone_video(run_dir: Path, filename: str) -> None:
    """Detach a phone video and delete its file (and its browser transcode)."""
    with _META_LOCK:
        meta = ensure_meta(run_dir, persist_summary=False)
        if phone_entry(meta, filename) is None:
            raise KeyError(filename)
        meta["phone_videos"] = [p for p in meta["phone_videos"] if p.get("file") != filename]
        write_meta(run_dir, meta)
    for path in (Path(run_dir) / filename, Path(run_dir) / CACHE_DIR / f"{filename}.browser.mp4"):
        try:
            path.unlink()
        except OSError:
            pass


# ------------------------------------------------------------------ live mode
LIVE_FLAG_NAMES = ("track_theme", "min_throttle", "max_throttle", "steer_left_byte", "steer_center_byte",
                   "steer_right_byte", "steer_throttle_boost", "steer_deadzone", "invert_steering", "pid",
                   "vision_config", "video_scale", "max_frames", "gui", "headless", "dry_run", "ip", "port",
                   "url", "rtsp_backend", "rtsp_transport")
_HEX_FLAGS = {"min_throttle", "max_throttle", "steer_left_byte", "steer_center_byte", "steer_right_byte"}


def live_flags(args: Any) -> dict:
    """The ``live`` arguments worth keeping, bytes written in hex as on the command line."""
    flags = {}
    for name in LIVE_FLAG_NAMES:
        if hasattr(args, name):
            value = getattr(args, name)
            flags[name] = f"{value:#04x}" if name in _HEX_FLAGS and isinstance(value, int) else value
    return flags


class LiveRunRecorder:
    """``run_meta.json`` for one live recording: ``start()`` before the first frame, ``finish()``
    after the car stopped. Neither ever raises (a metadata problem must not stop a run or hide
    the real error); problems are printed once."""

    def __init__(self, run_dir: Path, run_id: str, args: Any, argv: Optional[Sequence[str]] = None,
                 mirror_to: Optional[Path] = None, started: Optional[datetime] = None,
                 git: Optional[dict] = None) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.args = args
        self.argv = list(argv) if argv is not None else None
        self.mirror_to = Path(mirror_to) if mirror_to else None
        self.started = started or now()
        self._git = git
        self.meta: Optional[dict] = None

    def start(self, *, theme: Optional[str], pid_config: Any, video_fps: Optional[float],
              vision_config: Any = None) -> Optional[dict]:
        try:
            args = self.args
            self.meta = {
                "schema": SCHEMA_VERSION, "run_id": self.run_id, "status": "running",
                "started_at": iso(self.started), "ended_at": None, "duration_s": None,
                "command": command_line(self.argv), "argv": self.argv,
                "flags": live_flags(args),
                "resolved": {"track_theme": theme, "theme_summary": None,
                             "pid_config": _jsonable(pid_config), "pid_file": getattr(args, "pid", None),
                             "pid_file_contents": _read_json_file(getattr(args, "pid", None)),
                             "vision_config_file": getattr(args, "vision_config", None),
                             "vision_config": _jsonable(vision_config)},
                "git": self._git if self._git is not None else git_info(),
                "video_fps": video_fps, "files": [], "summary": None,
                "archive_dir": str(self.run_dir), "mirrored_to": None,
                **user_field_defaults(),
            }
            self.run_dir.mkdir(parents=True, exist_ok=True)
            write_meta(self.run_dir, self.meta)
        except Exception as exc:  # never stop a run for its metadata
            print(f"warning          : could not write {META_NAME}: {exc}")
        return self.meta

    def finish(self, status: str, theme_summary: Optional[str] = None,
               pid_config: Any = None) -> Optional[dict]:
        """``pid_config``: the controller settings, if they changed during the run (``auto``
        switches to the preset of the theme it settles on)."""
        if self.meta is None:
            return None
        try:
            ended = now()
            with _META_LOCK:
                on_disk = read_meta(self.run_dir) or {}
                meta = dict(self.meta)
                for key in user_field_defaults():  # the dashboard may have edited them meanwhile
                    if key in on_disk:
                        meta[key] = on_disk[key]
                meta.update(status=status, ended_at=iso(ended),
                            duration_s=round((ended - self.started).total_seconds(), 1),
                            files=present_files(self.run_dir))
                meta["resolved"] = dict(meta.get("resolved") or {}, theme_summary=theme_summary)
                if pid_config is not None:
                    meta["resolved"]["pid_config"] = _jsonable(pid_config)
                meta["summary"] = compute_summary(self.run_dir, meta.get("video_fps"))
                if self.mirror_to is not None:
                    meta["mirrored_to"] = str(self.mirror_to)
                write_meta(self.run_dir, meta)
                self.meta = meta
            if self.mirror_to is not None:
                mirror_run(self.run_dir, self.mirror_to)
        except Exception as exc:
            print(f"warning          : could not finish {META_NAME} / copy to {self.mirror_to}: {exc}")
        return self.meta


def mirror_run(run_dir: Path, live_dir: Path) -> None:
    """Make ``live_dir`` hold this run's artifacts + run_meta.json (copies, never links: a later
    recording into ``live_dir`` must not be able to overwrite the archive). Artifacts the run
    does not have are removed from ``live_dir`` so they cannot be mistaken for this run's; any
    other file there (phone clips, pictures) is left alone."""
    live_dir = Path(live_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS + (META_NAME,):
        src, dst = Path(run_dir) / name, live_dir / name
        if src.is_file():
            tmp = dst.with_name(f".{name}.copying")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        elif dst.is_file():
            dst.unlink()


# ------------------------------------------------------------------ listing / importing
def list_run_dirs(runs_dir: Path = RUNS_DIR) -> List[Path]:
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        return []
    return sorted((p for p in runs_dir.iterdir() if p.is_dir() and is_valid_run_id(p.name)
                   and (present_files(p) or meta_path(p).is_file())), key=lambda p: p.name, reverse=True)


def run_dir_for(run_id: str, runs_dir: Path = RUNS_DIR) -> Optional[Path]:
    """The folder of an archived run, or None (also for ids that are not plain folder names)."""
    if not is_valid_run_id(run_id):
        return None
    path = Path(runs_dir) / run_id
    return path if path.is_dir() else None


def _same_file_copy(a: Path, b: Path) -> bool:
    """Same bytes (log.csv has a timestamp per frame, so two sessions never match)."""
    try:
        return a.stat().st_size == b.stat().st_size and filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def _is_archived(log_csv: Path, runs_dir: Path, hint: Optional[str] = None) -> bool:
    first = run_dir_for(str(hint), runs_dir) if hint else None
    if first is not None and _same_file_copy(log_csv, first / "log.csv"):
        return True
    return any(_same_file_copy(log_csv, d / "log.csv") for d in list_run_dirs(runs_dir))


def unarchived_live(live_dir: Path = LIVE_DIR, runs_dir: Path = RUNS_DIR) -> Optional[dict]:
    """Describe the session in ``live_dir`` if it is not in the archive, else None.

    Archived = some run folder holds a byte-identical copy of its log.csv (made by ``mirror_run``
    or ``import_live``); its run_meta.json, if any, names the folder to check first."""
    live_dir = Path(live_dir)
    if not (live_dir / "log.csv").is_file():
        return None
    meta = read_meta(live_dir)
    if _is_archived(live_dir / "log.csv", runs_dir, meta.get("run_id") if meta else None):
        return None
    files = present_files(live_dir)
    mtime = max((live_dir / n).stat().st_mtime for n in files)
    return {"dir": str(live_dir), "files": files, "has_meta": meta is not None,
            "run_id": meta.get("run_id") if meta else None,
            "recorded_at": iso(datetime.fromtimestamp(mtime).astimezone())}


def import_live(live_dir: Path = LIVE_DIR, runs_dir: Path = RUNS_DIR) -> str:
    """Copy an unarchived ``live_dir`` session into the archive; returns its run id.

    Its own run_meta.json (a run recorded with ``--out outputs/live``) is kept. An older session
    has none: the meta then says ``imported``, with the start time from the log, git unknown
    (today's commit says nothing about the recording) and the bytes the log shows in ``inferred``."""
    info = unarchived_live(live_dir, runs_dir)
    if info is None:
        raise ValueError(f"{live_dir} has no unarchived session")
    live_dir, runs_dir = Path(live_dir), Path(runs_dir)
    meta = read_meta(live_dir)
    fps = video_fps(live_dir, meta)
    summary = compute_summary(live_dir, fps)
    if meta and meta.get("run_id") and is_valid_run_id(str(meta["run_id"])) \
            and not (runs_dir / str(meta["run_id"])).exists():
        run_id = str(meta["run_id"])
    else:
        mtime = (live_dir / "log.csv").stat().st_mtime
        started = datetime.fromtimestamp(mtime - (summary.get("duration_s") or 0.0)).astimezone()
        run_id = make_run_id(started, (meta or {}).get("resolved", {}).get("track_theme") if meta else "imported",
                             None, runs_dir)
    target = runs_dir / run_id
    target.mkdir(parents=True, exist_ok=False)
    for name in info["files"]:
        shutil.copy2(live_dir / name, target / name)
    if meta is None:
        mtime = (live_dir / "log.csv").stat().st_mtime
        ended = datetime.fromtimestamp(mtime).astimezone()
        duration = summary.get("duration_s")
        meta = {**base_meta(run_id, target), "status": "imported",
                "started_at": iso(datetime.fromtimestamp(mtime - (duration or 0.0)).astimezone()),
                "ended_at": iso(ended), "duration_s": duration,
                "inferred": {"steering_byte_center_seen": summary.get("steering_byte_center_seen"),
                             "throttle_byte_max_seen": summary.get("throttle_byte_max_seen"),
                             "note": "imported from an unarchived outputs/live session: the command, "
                                     "flags and git commit of the recording are unknown"}}
    meta = {**meta, "run_id": run_id, "files": present_files(target), "video_fps": fps, "summary": summary,
            "archive_dir": str(target), "imported_from": str(live_dir), "imported_at": iso(now())}
    for key, value in user_field_defaults().items():
        meta.setdefault(key, value)
    meta["phone_videos"] = [p for p in meta["phone_videos"] if (target / str(p.get("file", ""))).is_file()]
    write_meta(target, meta)
    return run_id
