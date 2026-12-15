"""Telemetry, events and summary KPIs of a recorded run (``diagnostics.csv``, else ``log.csv``).

Frame ``i`` of ``original.mp4`` / ``overlay.mp4`` is CSV row ``i`` (the logger writes exactly one
video frame per row), so everything here is indexed by row = video frame.

Events (spans of rows, ``end`` inclusive) - all are judged on AUTO frames only, because in MANUAL
the person drives and a missing lane or a stop says nothing about the autopilot. Files without a
``mode`` column (replays, old runs) count every frame as AUTO.

* ``lost_lane`` - the detector found no lane for >= 3 frames (~0.12 s at 25 fps); gaps of <= 2
  found frames inside one loss do not split it. Single-frame misses only lower ``lane_found_pct``.
* ``stop``      - the autopilot commanded speed 0 after it had been moving in AUTO (the start-confirm
  frames right after switching to AUTO are not a stop).
* ``full_lock`` - the wheel at full lock (<= 0.5 % or >= 99.5 %) for >= 2 frames, per direction
  (gaps <= 2 frames merged). The controller's corner lock is not logged per frame, so this is its
  visible effect; partial-lock corners do not show here.
* ``manual``    - spans driven in MANUAL (shaded grey in the dashboard).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DIAGNOSTICS = "diagnostics.csv"
LOG = "log.csv"
# Columns read as numbers (anything else in the file is ignored, except the hex bytes and mode).
NUMERIC_COLUMNS = ("time", "frame", "found", "confidence", "offset", "lookahead", "curvature", "wheel",
                   "speed", "stream_fps", "frame_age_ms", "buffer_lag_ms", "skipped", "vision_ms",
                   "control_ms", "send_ms", "pc_latency_ms", "post_ms", "post_backlog")
BYTE_COLUMNS = ("steering_byte", "throttle_byte")
FULL_LOCK_LOW, FULL_LOCK_HIGH = 0.5, 99.5     # wheel % at full lock left / right
LOST_MIN_FRAMES, LOST_MERGE_GAP = 3, 2
LOCK_MIN_FRAMES, LOCK_MERGE_GAP = 2, 2

Span = Tuple[int, int]  # (first row, last row), inclusive


def _number(text: str) -> Optional[float]:
    if text is None or text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _byte(text: str) -> Optional[int]:
    try:
        return int(text, 0) if text else None
    except ValueError:
        return None


def load_telemetry(run_dir: Path) -> dict:
    """Per-frame columns of a run: ``{"source", "rows", "columns": {name: [float|None]}, "mode"}``.

    ``diagnostics.csv`` is preferred (it has the detector's view and timings); ``log.csv`` alone
    gives time / frame / wheel / speed. With neither file, ``rows`` is 0 and ``source`` None.
    ``mode`` is the list of AUTO / MANUAL per frame, or None when the file has no mode column.
    """
    run_dir = Path(run_dir)
    for name in (DIAGNOSTICS, LOG):
        path = run_dir / name
        if not path.is_file():
            continue
        try:
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                header = reader.fieldnames or []
                rows = list(reader)
        except (OSError, UnicodeDecodeError, csv.Error):
            continue
        if not header:
            continue
        columns: Dict[str, List] = {}
        for col in NUMERIC_COLUMNS:
            if col in header:
                columns[col] = [_number(r.get(col)) for r in rows]
        for col in BYTE_COLUMNS:
            if col in header:
                columns[col] = [_byte(r.get(col)) for r in rows]
        mode = [(r.get("mode") or "").strip().upper() for r in rows] if "mode" in header else None
        return {"source": name, "rows": len(rows), "columns": columns, "mode": mode}
    return {"source": None, "rows": 0, "columns": {}, "mode": None}


# ------------------------------------------------------------------ spans
def spans(mask: Sequence[bool], min_len: int = 1, merge_gap: int = 0) -> List[Span]:
    """Runs of True in ``mask`` as inclusive (start, end) pairs.

    Runs separated by at most ``merge_gap`` False values become one; afterwards runs shorter than
    ``min_len`` are dropped."""
    runs: List[List[int]] = []
    for i, on in enumerate(mask):
        if not on:
            continue
        if runs and i - runs[-1][1] - 1 <= merge_gap:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return [(a, b) for a, b in runs if b - a + 1 >= min_len]


def _auto_mask(tel: dict) -> List[bool]:
    mode = tel.get("mode")
    if mode is None:
        return [True] * tel["rows"]
    return [m == "AUTO" for m in mode]


def detect_events(tel: dict) -> List[dict]:
    """Event spans of a telemetry dict (see the module docstring), sorted by start frame."""
    n = tel["rows"]
    cols = tel["columns"]
    auto = _auto_mask(tel)
    events: List[dict] = []

    def add(kind: str, found: Iterable[Span], **extra) -> None:
        for a, b in found:
            events.append({"kind": kind, "start": a, "end": b, "frames": b - a + 1, **extra})

    if tel.get("mode") is not None:
        add("manual", spans([m == "MANUAL" for m in tel["mode"]]))
    found = cols.get("found")
    if found is not None:
        lost = [auto[i] and found[i] is not None and found[i] < 0.5 for i in range(n)]
        add("lost_lane", spans(lost, LOST_MIN_FRAMES, LOST_MERGE_GAP))
    speed = cols.get("speed")
    if speed is not None:
        stopped = [auto[i] and speed[i] is not None and speed[i] <= 0.0 for i in range(n)]
        for a, b in spans(stopped):
            if a > 0 and auto[a - 1] and (speed[a - 1] or 0.0) > 0.0:  # was moving in AUTO just before
                events.append({"kind": "stop", "start": a, "end": b, "frames": b - a + 1})
    wheel = cols.get("wheel")
    if wheel is not None:
        for direction, test in (("L", lambda w: w <= FULL_LOCK_LOW), ("R", lambda w: w >= FULL_LOCK_HIGH)):
            mask = [auto[i] and wheel[i] is not None and test(wheel[i]) for i in range(n)]
            add("full_lock", spans(mask, LOCK_MIN_FRAMES, LOCK_MERGE_GAP), direction=direction)
    events.sort(key=lambda e: (e["start"], e["kind"]))
    return events


# ------------------------------------------------------------------ KPIs
def _pct(part: int, whole: int) -> Optional[float]:
    return round(100.0 * part / whole, 1) if whole else None


def _stat(values: Iterable[Optional[float]], q: float) -> Optional[float]:
    clean = [v for v in values if v is not None]
    return round(float(np.percentile(clean, q)), 2) if clean else None


def _most_common(values: Iterable[Optional[int]]) -> Optional[int]:
    counts: Dict[int, int] = {}
    for v in values:
        if v is not None:
            counts[v] = counts.get(v, 0) + 1
    return max(counts, key=counts.get) if counts else None


def compute_summary(run_dir: Path, fps: Optional[float] = None) -> dict:
    """Summary KPIs of a run folder (``None`` for anything its files do not record).

    ``fps`` (the video's) turns AUTO frames into seconds; without it the CSV clock is used."""
    tel = load_telemetry(run_dir)
    return summarize(tel, detect_events(tel), fps)


def summarize(tel: dict, events: List[dict], fps: Optional[float] = None) -> dict:
    n = tel["rows"]
    cols = tel["columns"]
    auto = _auto_mask(tel)
    auto_idx = [i for i in range(n) if auto[i]]
    times = [t for t in cols.get("time", []) if t is not None]
    duration = round(times[-1] - times[0], 2) if len(times) > 1 else None
    if fps:
        auto_duration = round(len(auto_idx) / fps, 2)
    elif duration and n > 1:
        auto_duration = round(duration * len(auto_idx) / (n - 1), 2)
    else:
        auto_duration = None
    found = cols.get("found")
    wheel = cols.get("wheel")
    speed = cols.get("speed")
    count = lambda kind: sum(1 for e in events if e["kind"] == kind)  # noqa: E731
    frames_in = lambda kind: sum(e["frames"] for e in events if e["kind"] == kind)  # noqa: E731
    summary = {
        "source": tel["source"],
        "frames": n,
        "auto_frames": len(auto_idx) if tel["source"] else 0,
        "manual_frames": (n - len(auto_idx)) if tel.get("mode") is not None else 0,
        "duration_s": duration,
        "auto_duration_s": auto_duration,
        "lane_found_pct": None, "lane_found_pct_all": None,
        "lost_lane_events": None, "lost_lane_frames": None,
        "stop_events": None,
        "full_lock_pct": None, "full_lock_events": None,
        "vision_ms_median": _stat(cols.get("vision_ms", []), 50),
        "vision_ms_p95": _stat(cols.get("vision_ms", []), 95),
        "pc_latency_ms_p95": _stat(cols.get("pc_latency_ms", []), 95),
        "mean_speed_auto_pct": None,
        "steering_byte_center_seen": None,
        "throttle_byte_max_seen": None,
    }
    if found is not None:
        hits = [i for i in auto_idx if (found[i] or 0) >= 0.5]
        summary["lane_found_pct"] = _pct(len(hits), len(auto_idx))
        summary["lane_found_pct_all"] = _pct(sum(1 for v in found if (v or 0) >= 0.5), n)
        summary["lost_lane_events"] = count("lost_lane")
        summary["lost_lane_frames"] = frames_in("lost_lane")
    if speed is not None:
        summary["stop_events"] = count("stop")
        moving = [speed[i] for i in auto_idx if speed[i] is not None]
        summary["mean_speed_auto_pct"] = round(sum(moving) / len(moving), 1) if moving else None
    if wheel is not None:
        locked = [i for i in auto_idx if wheel[i] is not None
                  and (wheel[i] <= FULL_LOCK_LOW or wheel[i] >= FULL_LOCK_HIGH)]
        summary["full_lock_pct"] = _pct(len(locked), len(auto_idx))
        summary["full_lock_events"] = count("full_lock")
    steering, throttle = cols.get("steering_byte"), cols.get("throttle_byte")
    if steering is not None and wheel is not None:
        summary["steering_byte_center_seen"] = _most_common(
            s for s, w in zip(steering, wheel) if w is not None and abs(w - 50.0) < 1e-6)
    if throttle is not None:
        seen = [t for t in throttle if t is not None]
        summary["throttle_byte_max_seen"] = max(seen) if seen else None
    for key in ("steering_byte_center_seen", "throttle_byte_max_seen"):
        if summary[key] is not None:
            summary[key] = f"{summary[key]:#04x}"
    return summary


# Displayed / compared KPIs: (key, label, unit, which way is better: +1 higher, -1 lower, 0 neither)
KPI_TABLE = (
    ("lane_found_pct", "Lane found (AUTO)", "%", +1),
    ("lost_lane_events", "Lost-lane events", "", -1),
    ("stop_events", "Stop events", "", -1),
    ("full_lock_pct", "Full lock (AUTO)", "%", 0),
    ("full_lock_events", "Full-lock segments", "", 0),
    ("vision_ms_median", "Vision median", "ms", -1),
    ("vision_ms_p95", "Vision p95", "ms", -1),
    ("pc_latency_ms_p95", "PC latency p95", "ms", -1),
    ("mean_speed_auto_pct", "Mean speed (AUTO)", "%", 0),
    ("auto_duration_s", "AUTO time", "s", 0),
    ("duration_s", "Duration", "s", 0),
    ("frames", "Frames", "", 0),
    ("auto_frames", "AUTO frames", "", 0),
)
