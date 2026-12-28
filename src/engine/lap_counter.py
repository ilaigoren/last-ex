"""Count the real car's laps from a top-down phone video - the referee for the race results.

    python -m src.engine.lap_counter                       # the three demo videos in docs/media
    python -m src.engine.lap_counter clip.mp4 --gate left  # any top-down clip

The phone is held by hand, so the picture moves. Every frame is therefore registered onto the first one
(ORB features + a RANSAC homography), the yellow car is located in it, and a lap is counted each time the
car crosses the middle of the long outer straight (the gate). It uses nothing from the car's own software:
a lap counted here is a lap somebody could count by eye.

Writes ``<name>_path.jpg`` (the driven path, blue = start, red = end) and ``laps.json``.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

WIDTH = 560                 # working width of the top-down picture
SIDE_BY_SIDE = 285 / 900    # the phone picture's share of our side-by-side videos
CAR_HSV = ((10, 85, 90), (38, 255, 255))                        # the yellow taxi body
SHEET_HSV = {"pink": ((145, 45, 100), (179, 255, 255)), "white": ((0, 0, 150), (179, 50, 255))}
DEMOS = (  # video, sheet colour, side of the long outer straight, title
    ("docs/media/track2_hard_pink_side_by_side.mp4", "pink", "right", "Hard pink course"),
    ("docs/media/track1_easy_pink_side_by_side.mp4", "pink", "right", "Easy pink course"),
    ("docs/media/white_track_side_by_side.mp4", "white", "left", "White board"),
)


def gate_crossings(path: np.ndarray, side: str) -> List[float]:
    """Times at which a path (rows of t, x, y) crosses mid-height on the ``side`` ("left" / "right") straight,
    always in the direction of the first crossing. Interpolated between frames. A crossing only counts after
    the car has been on the other half of the track: standing on the line is not a lap."""
    if len(path) < 2:
        return []
    t, x, y = np.asarray(path, float).T
    middle_x, span = (x.min() + x.max()) / 2, x.max() - x.min()
    gate_y = (np.percentile(y, 2) + np.percentile(y, 98)) / 2
    on_side = x > middle_x + 0.28 * span if side == "right" else x < middle_x - 0.28 * span
    times: List[float] = []
    direction, been_away = 0.0, True
    for i in range(len(t) - 1):
        been_away = been_away or (x[i] < middle_x if side == "right" else x[i] > middle_x)
        a, b = y[i] - gate_y, y[i + 1] - gate_y
        if not on_side[i] or a * b >= 0 or t[i + 1] - t[i] > 0.8:
            continue
        if direction and np.sign(b - a) != direction:
            continue
        if been_away:
            times.append(float(t[i] + (t[i + 1] - t[i]) * a / (a - b)))
            direction, been_away = np.sign(b - a), False
    return times


def lap_report(crossings: Sequence[float], race_s: float = 60.0) -> dict:
    """Laps between gate crossings; ``laps_in_race``: finished within ``race_s`` of the first crossing."""
    laps = np.diff(crossings)
    return {"laps": len(laps), "lap_times_s": [round(float(v), 2) for v in laps],
            "best_lap_s": round(float(laps.min()), 2) if len(laps) else None,
            "mean_lap_s": round(float(laps.mean()), 2) if len(laps) else None,
            "laps_in_race": sum(1 for c in crossings[1:] if c - crossings[0] <= race_s),
            "pace_laps_per_min": round(60.0 / float(laps.mean()), 2) if len(laps) else None}


def trace(video: str, sheet: str = "pink", crop: float = 1.0, step: int = 3) -> Tuple[np.ndarray, np.ndarray, float]:
    """(path of the car as rows of t, x, y; the empty track; video length in s), all in the first frame's view."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    orb, matcher = cv2.ORB_create(1500, fastThreshold=8), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    first = previous = None
    path, views, index = [], [], -1
    while cap.grab():
        index += 1
        if index % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        frame = frame[:, : int(frame.shape[1] * crop)]
        frame = cv2.resize(frame, (WIDTH, round(frame.shape[0] * WIDTH / frame.shape[1])))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        car = cv2.dilate(cv2.inRange(hsv, *CAR_HSV), np.ones((9, 9), np.uint8))
        still = cv2.bitwise_not(cv2.dilate(car, np.ones((25, 25), np.uint8)))  # match the track, not the car
        points, descriptors = orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), still)
        view = (points, descriptors, np.eye(3))
        if first is None:
            first = view
        else:
            to_first = _register(matcher, view, first) if descriptors is not None else None
            if to_first is None and descriptors is not None:
                to_first = _register(matcher, view, previous)
            if to_first is None:
                continue
            view = (points, descriptors, to_first)
        previous = view
        if len(views) < 40 and index % (step * 12) == 0:
            views.append(cv2.warpPerspective(frame, view[2], (frame.shape[1], frame.shape[0])))
        spot = _find_car(car, hsv, SHEET_HSV[sheet])
        if spot is not None:
            path.append((index / fps, *cv2.perspectiveTransform(np.float32([[spot]]), view[2])[0, 0]))
    cap.release()
    track = np.median(np.stack(views), 0).astype(np.uint8) if views else np.zeros((1, 1, 3), np.uint8)
    return np.array(path, float).reshape(-1, 3), track, (index + 1) / fps


def _register(matcher, view, target) -> Optional[np.ndarray]:
    matches = sorted(matcher.match(view[1], target[1]), key=lambda m: m.distance)[:400]
    if len(matches) < 25:
        return None
    here = np.float32([view[0][m.queryIdx].pt for m in matches])
    there = np.float32([target[0][m.trainIdx].pt for m in matches])
    h, inliers = cv2.findHomography(here, there, cv2.RANSAC, 3)
    if h is None or inliers.sum() < 40 or not 0.7 < abs(np.linalg.det(h[:2, :2])) < 1.4:
        return None
    return target[2] @ h


def _find_car(car: np.ndarray, hsv: np.ndarray, sheet_range) -> Optional[Tuple[float, float]]:
    """Center of the largest yellow blob on (or right beside) the sheet."""
    sheet = cv2.morphologyEx(cv2.inRange(hsv, *sheet_range), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    sheet = cv2.dilate(sheet, np.ones((31, 31), np.uint8))
    count, _, stats, centers = cv2.connectedComponentsWithStats(car)
    blobs = [(stats[i, cv2.CC_STAT_AREA], tuple(centers[i])) for i in range(1, count)
             if 80 <= stats[i, cv2.CC_STAT_AREA] <= 6000 and sheet[int(centers[i][1]), int(centers[i][0])]]
    return max(blobs)[1] if blobs else None


def draw_path(track: np.ndarray, path: np.ndarray, title: str = "") -> np.ndarray:
    img = track.copy()
    for a, b in zip(path[:-1], path[1:]):
        if b[0] - a[0] < 0.7 and np.hypot(*(b - a)[1:]) < 90:
            share = np.uint8([[int(30 + 200 * a[0] / path[-1, 0])]])
            color = cv2.applyColorMap(share, cv2.COLORMAP_TURBO)[0, 0].tolist()
            cv2.line(img, tuple(map(int, a[1:])), tuple(map(int, b[1:])), color, 2, cv2.LINE_AA)
    if title:
        cv2.rectangle(img, (0, 0), (img.shape[1], 36), (25, 25, 25), -1)
        cv2.putText(img, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def referee(video: str, sheet: str, side: str, title: str, crop: float, out: str) -> dict:
    path, track, seconds = trace(video, sheet, crop)
    report = {"video": Path(video).as_posix(), "title": title, "video_s": round(seconds, 1),
              "gate_crossings_s": [round(t, 2) for t in gate_crossings(path, side)]}
    report.update(lap_report(report["gate_crossings_s"]))
    Path(out).mkdir(parents=True, exist_ok=True)
    picture = cv2.imencode(".jpg", draw_path(track, path, title), [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
    picture.tofile(str(Path(out) / f"{Path(video).stem}_path.jpg"))  # cv2.imwrite fails on non-English folders
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Count laps in top-down videos of the real car")
    p.add_argument("video", nargs="?", help="a top-down clip (default: the three demo videos)")
    p.add_argument("--gate", choices=("left", "right"), default="right", help="side of the long outer straight")
    p.add_argument("--sheet", choices=tuple(SHEET_HSV), default="pink")
    p.add_argument("--out", default="outputs/laps")
    args = p.parse_args()
    jobs = [(args.video, args.sheet, args.gate, Path(args.video).stem, 1.0, args.out)] if args.video else \
        [(video, sheet, side, title, SIDE_BY_SIDE, args.out) for video, sheet, side, title in DEMOS]
    with ProcessPoolExecutor(min(3, len(jobs))) as pool:
        reports = list(pool.map(referee, *zip(*jobs)))
    for r in reports:
        print(f"{r['title']:<18} {r['laps']} laps in {r['video_s']} s of video ({r['laps_in_race']} within 60 s), "
              f"best {r['best_lap_s']} s, mean {r['mean_lap_s']} s = {r['pace_laps_per_min']} laps/min, "
              f"laps {r['lap_times_s']}")
    (Path(args.out) / "laps.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
