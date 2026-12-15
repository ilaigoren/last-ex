"""The Markdown analysis summary of one run (the dashboard's "Copy summary" button).

Meant to be pasted into a debugging session: where the files are, exactly how the run was
started, on which commit, what the KPIs and the first events were, and how the phone clips
line up with the recording.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from src.runs.metrics import KPI_TABLE

EVENT_LABELS = {"lost_lane": "lost lane", "stop": "stop", "full_lock": "full lock", "manual": "manual"}
MAX_EVENTS = 12


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _time(frame: int, fps: Optional[float]) -> str:
    return f"{frame / fps:.2f} s" if fps else f"frame {frame}"


def markdown_summary(meta: dict, run_dir: Path, events: Optional[List[dict]] = None) -> str:
    run_dir = Path(run_dir)
    fps = meta.get("video_fps")
    flags = meta.get("flags") or {}
    resolved = meta.get("resolved") or {}
    git = meta.get("git") or {}
    summary = meta.get("summary") or {}
    lines = [f"## Run `{meta.get('run_id')}`", ""]
    lines.append(f"- **Folder:** `{run_dir.resolve()}`")
    files = meta.get("files") or []
    if files:
        lines.append("- **Files:** " + ", ".join(f"`{f}`" for f in files))
    lines.append(f"- **Status:** {_fmt(meta.get('status'))}; started {_fmt(meta.get('started_at'))}, "
                 f"duration {_fmt(meta.get('duration_s'))} s" + (f", video {fps:.3f} fps" if fps else ""))
    if meta.get("command"):
        lines.append(f"- **Command:** `{meta['command']}`")
    if flags:
        keys = ("track_theme", "max_throttle", "min_throttle", "steer_left_byte", "steer_center_byte",
                "steer_right_byte", "steer_throttle_boost", "pid", "vision_config")
        shown = [f"{k}={_fmt(flags.get(k))}" for k in keys if k in flags]
        lines.append("- **Flags:** " + ", ".join(shown))
    if resolved.get("theme_summary") or resolved.get("track_theme"):
        lines.append(f"- **Theme:** {_fmt(resolved.get('theme_summary') or resolved.get('track_theme'))}")
    if resolved.get("pid_file"):
        lines.append(f"- **PID override file:** `{resolved['pid_file']}` -> "
                     f"`{resolved.get('pid_file_contents')}`")
    if git.get("commit"):
        dirty = git.get("dirty")
        state = "dirty working tree" if dirty else "clean working tree" if dirty is False else "tree state unknown"
        changed = git.get("changed_files") or []
        lines.append(f"- **Commit:** `{git.get('short')}` on `{git.get('branch')}` ({state}"
                     + (f": {', '.join(changed[:8])}" if dirty and changed else "") + ")")
    else:
        lines.append("- **Commit:** unknown")
    inferred = meta.get("inferred")
    if inferred:
        lines.append(f"- **Inferred from the log:** center byte {_fmt(inferred.get('steering_byte_center_seen'))}, "
                     f"max throttle byte seen {_fmt(inferred.get('throttle_byte_max_seen'))}")
    tags = meta.get("tags") or []
    if tags:
        lines.append("- **Tags:** " + ", ".join(tags))
    lines += ["", "| KPI | Value |", "|---|---|"]
    for key, label, unit, _ in KPI_TABLE:
        if key in summary:
            value = summary.get(key)
            lines.append(f"| {label} | {_fmt(value)}{(' ' + unit) if unit and value is not None else ''} |")
    if events:
        failures = [e for e in events if e["kind"] in ("lost_lane", "stop")]
        locks = [e for e in events if e["kind"] == "full_lock"]
        if failures:
            lines += ["", f"**Failures** (lost lane / stop in AUTO: {len(failures)}"
                      + (f", first {MAX_EVENTS}" if len(failures) > MAX_EVENTS else "") + "):"]
            for e in failures[:MAX_EVENTS]:
                lines.append(f"- {EVENT_LABELS[e['kind']]}: frames {e['start']}-{e['end']} "
                             f"({_time(e['start'], fps)}, {e['frames']} frames)")
        if locks:
            lines += ["", f"**Full-lock segments** ({len(locks)}): " + ", ".join(
                f"{e['direction']} {e['start']}-{e['end']}" for e in locks[:MAX_EVENTS])
                + (" ..." if len(locks) > MAX_EVENTS else "")]
    phones = meta.get("phone_videos") or []
    if phones:
        lines += ["", "**Phone videos** (phone time = run video time + offset_s):"]
        for p in phones:
            label = f" \"{p['label']}\"" if p.get("label") else ""
            lines.append(f"- `{run_dir.resolve() / p['file']}`{label} (uploaded as `{p.get('original_name')}`), "
                         f"offset_s = {_fmt(p.get('offset_s'))}")
    notes = (meta.get("notes") or "").strip()
    lines += ["", "**Notes:**", "", notes if notes else "_none_"]
    return "\n".join(lines) + "\n"
