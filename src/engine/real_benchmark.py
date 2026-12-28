"""Benchmark on REAL driving: one row per archived run of the real car, from its own recording.

    python -m src.engine.real_benchmark        # outputs/runs -> outputs/benchmark/real_runs.csv + .json

The simulator benchmark (``python main.py benchmark``) knows where the car really is; a real run does not,
so it is scored on what the recording proves:

* ``lane_found_pct``, ``lost_lane_events``, ``stop_events`` - the detector and the failsafe, AUTO frames only;
* ``vision_ms_*``, ``pc_latency_ms_p95`` - the real-time budget (40 ms per frame at 25 fps);
* ``throttle_straight`` - the throttle bytes really sent while driving straight. The launch flags do not
  show a range changed on the cockpit's slider during the run; the bytes do;
* ``synced`` - original.mp4, overlay.mp4 and log.csv hold exactly the same number of frames.

Laps are counted from the phone videos: ``python -m src.engine.lap_counter``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

from src.dashboard.media import find_ffmpeg
from src.runs import archive
from src.runs.metrics import compute_summary, load_telemetry

KPIS = ("lane_found_pct", "lost_lane_events", "stop_events", "full_lock_pct", "vision_ms_median", "vision_ms_p95",
        "pc_latency_ms_p95")
HEADER = "time,frame,wheel,speed"


def video_frames(path: Path, ffmpeg: Optional[str]) -> Optional[int]:
    """Pictures in a video file, counted without decoding them."""
    if not ffmpeg or not path.is_file():
        return None
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
                         capture_output=True, encoding="utf-8", errors="replace").stderr
    counts = re.findall(r"frame=\s*(\d+)", out)
    return int(counts[-1]) if counts else None


def straight_throttle(run_dir: Path) -> Optional[str]:
    """The throttle bytes of AUTO driving with the wheel within 2 % of straight, e.g. ``0x94-0x95``
    (bytes under 5 % of that time are left out). Steering adds a boost on top, so corners send more."""
    tel = load_telemetry(run_dir)
    throttle, wheel, mode = tel["columns"].get("throttle_byte"), tel["columns"].get("wheel"), tel["mode"]
    if not throttle or not wheel or mode is None:
        return None
    sent = Counter(t for t, w, m in zip(throttle, wheel, mode)
                   if m == "AUTO" and t and t > 0x80 and w is not None and abs(w - 50) <= 2)
    usual = [byte for byte, n in sent.items() if n >= 0.05 * sum(sent.values())]
    return f"{min(usual):#04x}-{max(usual):#04x}" if usual else None


def score_run(run_dir: Path, ffmpeg: Optional[str]) -> dict:
    meta = archive.read_meta(run_dir) or {}
    summary = compute_summary(run_dir, meta.get("video_fps"))
    lines = (run_dir / "log.csv").read_text(encoding="utf-8").splitlines() if (run_dir / "log.csv").is_file() else []
    frames = [video_frames(run_dir / name, ffmpeg) for name in ("original.mp4", "overlay.mp4")]
    return {"run_id": run_dir.name, "theme": (meta.get("resolved") or {}).get("track_theme"),
            "frames": summary["frames"], "auto_s": summary["auto_duration_s"], **{k: summary[k] for k in KPIS},
            "throttle_straight": straight_throttle(run_dir), "phone_video": bool(meta.get("phone_videos")),
            "synced": bool(lines) and lines[0] == HEADER and all(n == len(lines) - 1 for n in frames)}


def totals(rows: List[dict]) -> dict:
    out = {}
    for theme in sorted({r["theme"] or "unknown" for r in rows}):
        group = [r for r in rows if (r["theme"] or "unknown") == theme]
        found = [r["lane_found_pct"] for r in group if r["lane_found_pct"] is not None]
        out[theme] = {"runs": len(group), "auto_minutes": round(sum(r["auto_s"] or 0 for r in group) / 60, 1),
                      "median_lane_found_pct": round(statistics.median(found), 1) if found else None,
                      "all_synced": all(r["synced"] for r in group)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Score every archived run of the real car")
    p.add_argument("--runs-dir", default=str(archive.RUNS_DIR))
    p.add_argument("--out", default="outputs/benchmark")
    args = p.parse_args()
    ffmpeg = find_ffmpeg()
    folders = sorted(archive.list_run_dirs(Path(args.runs_dir)), key=lambda f: f.name)
    if not folders:
        raise SystemExit(f"no runs in {args.runs_dir}")
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(lambda f: score_run(f, ffmpeg), folders))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "real_runs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {"runs": len(rows), "frames": sum(r["frames"] for r in rows),
               "not_synced": [r["run_id"] for r in rows if not r["synced"]], "by_theme": totals(rows)}
    (out / "real_runs.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
