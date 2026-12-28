"""What the page may ask for, checked: the real car's settings as a ``main.py live`` command line, and
the simulator's options. The page never sends a command or a path, only these named fields."""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import socket
from pathlib import Path
from typing import List, Optional

from src.runs import archive
from src.simulation.palette import DEFAULT_PALETTE, PALETTES, Palette
from src.simulation.track import Track

CAR_IP = "172.16.11.1"
TRACKS = {"board": "Our track", "playmat": "Play-mat", "oval": "Oval", "stadium": "Stadium", "bean": "Bean"}
_TRACK = re.compile(r"^(board|oval|stadium|bean|playmat|random:\d{1,6})$")
SIM_MAX_S = 3600.0

# Our car: its steering trim and controller settings are fixed. The page chooses the speed, and which of
# the three tracks it stands on (pink sheet, white board, navy play-mat): the lane finder must know the colour.
CAR_THEMES = ("pink", "light", "dark")
CAR_ARGV = ["--gui", "--steer-center-byte", "0x75", "--steer-left-byte", "0x2A",
            "--pid", "hold.json"]
CAR_SPEED = {"min": 0x92, "max": 0x93}  # what the page starts with: the hard course's race speed


def car_argv(options: dict, runs_dir: Path, rehearse_with: Optional[Path] = None) -> List[str]:
    """``main.py`` arguments for ``options`` (theme, min, max, record); ValueError with a readable reason if
    they cannot drive.

    ``rehearse_with``: a recorded run's video instead of the car's camera; no packet is sent and
    nothing is recorded, everything else is the real thing."""
    import main
    if unknown := set(options) - {"theme", "min", "max", "record"}:
        raise ValueError(f"unknown setting: {', '.join(sorted(unknown))}")
    theme = options.get("theme", CAR_THEMES[0])
    if theme not in CAR_THEMES:
        raise ValueError("theme must be " + " or ".join(CAR_THEMES))
    argv = ["live", "--track-theme", theme, *CAR_ARGV]
    for name, flag in (("min", "--min-throttle"), ("max", "--max-throttle")):
        value = options.get(name, CAR_SPEED[name])
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be a whole number")
        argv += [flag, f"{value:#04x}"]
    if rehearse_with is not None:
        argv += ["--dry-run", "--no-record", "--url", str(rehearse_with), "--rtsp-backend", "ffmpeg"]
    elif not options.get("record", True):
        argv.append("--no-record")
    elif Path(runs_dir) != archive.RUNS_DIR:
        argv += ["--runs-dir", str(runs_dir)]
    check_car_argv(main, argv)
    return argv


def check_car_argv(main_module, argv: List[str]) -> argparse.Namespace:
    """The command line's own checks (choices, byte ranges, min <= max, trim inside the locks)."""
    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said):
            args = main_module.build_parser().parse_args(argv)
    except SystemExit:
        raise ValueError((said.getvalue().strip().splitlines() or ["bad settings"])[-1].split("error: ")[-1]) from None
    main_module.live_rc_config(args)  # RCConfig: ValueError
    return args


def test_argv(options: dict) -> List[str]:
    """The hardware self-test (wheels off the ground) with the same steering and throttle bytes."""
    argv = car_argv({**options, "record": True}, archive.RUNS_DIR)
    return [a for a in argv if a != "--gui"] + ["--test-hardware"]


def sim_options(body: dict, replays_dir: Path) -> dict:
    track = body.get("track", "board")
    if not isinstance(track, str) or not _TRACK.match(track):
        raise ValueError("unknown track: choose " + ", ".join(TRACKS) + " or random:<number>")
    noise, duration, seed = body.get("noise", 0), body.get("duration", 600), body.get("seed", 0)
    for name, value, low, high in (("noise", noise, 0, 3), ("duration", duration, 5, SIM_MAX_S),
                                   ("seed", seed, 0, 10 ** 6)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"{name} must be a number from {low} to {high:g}")
    palette = Palette.from_dict(body["palette"]) if body.get("palette") else PALETTES[DEFAULT_PALETTE][1]
    return {"track": track, "noise": float(noise), "duration": float(duration), "seed": int(seed),
            "record": bool(body.get("record", True)), "palette": palette.as_dict(),
            "camera_sees": bool(body.get("camera_sees")), "replays_dir": str(replays_dir)}


def outline(name: str, points: int = 240) -> dict:
    """A track's center line for drawing its map (meters, x right, y up)."""
    if not _TRACK.match(name or ""):
        raise ValueError(f"unknown track '{name}'")
    track = Track.by_name(name)
    step = max(1, len(track.points) // points)
    return {"track": name, "width": track.road_width, "length": round(track.length, 2),
            "points": track.points[::step].round(3).tolist()}


def on_car_wifi(ip: str = CAR_IP) -> bool:
    """Whether this computer has an address on the car's network. Sends nothing: connecting a UDP
    socket only asks the routing table which local address would be used."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((ip, 9))
            return s.getsockname()[0].rsplit(".", 1)[0] == ip.rsplit(".", 1)[0]
        except OSError:
            return False
