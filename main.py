"""Autonomous FPV RC car - command line entry point.

    python main.py video-overlay --input videos/2026110811243200.mp4
    python main.py simulate --track oval --display
    python main.py benchmark
    python main.py tune --trials 20
    python main.py live --min-throttle 0x90 --max-throttle 0xA8 --track-theme light   # the real car
    python main.py calibrate --input videos/2026110811243200.mp4   # race-day colour tuning

Run ``python main.py <mode> --help`` for all options of a mode.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, fields
from functools import partial
from pathlib import Path

from src.actuators.actuators import (DEFAULT_MAX_THROTTLE, DEFAULT_MIN_THROTTLE, MockActuator, RCActuator,
                                     RCConfig, SimActuator)
from src.control.pid_controller import PIDConfig, PIDController
from src.engine.autonomous_loop import AutonomousLoop, LoopStats
from src.engine.benchmark import (DEFAULT_SCENARIOS, TABLE_HEADER, Scenario, format_row,
                                  make_simulator, run_benchmark, tune)
from src.io.data_logger import DataLogger
from src.io.overlay_renderer import OverlayRenderer
from src.io.video_sources import DEFAULT_RTSP_URL, FileVideoSource, LiveStreamVideoSource, SimVideoSource
from src.vision.calibrator import VisionCalibrator
from src.vision.cv_lane_detector import THEMES, CVLaneDetector, LaneDetectorConfig


def load_pid(path: str | None) -> PIDConfig:
    """PID settings from a JSON file (e.g. the output of ``tune``), else defaults."""
    if not path:
        return PIDConfig()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f.name for f in fields(PIDConfig)}
    return PIDConfig(**{k: v for k, v in data.items() if k in known})


def load_vision(args: argparse.Namespace) -> LaneDetectorConfig:
    """Detector settings: ``--vision-config`` (if any), with ``--track-theme`` on top.

    Without either flag the theme is ``auto``; a calibrated JSON keeps its own theme.
    """
    cfg = LaneDetectorConfig.load(args.vision_config)
    return cfg.with_theme(args.track_theme or (None if args.vision_config else "auto"))


def print_summary(stats: LoopStats, out_dir: str | None, source_fps: float) -> None:
    print(f"frames processed : {stats.frames}  (lane lost in {stats.lost_frames})")
    print(f"latency          : mean {stats.mean_latency_ms:.1f} ms, p95 {stats.p95_latency_ms:.1f} ms "
          f"(frame budget at {source_fps:.0f} fps = {1000 / source_fps:.0f} ms)")
    print(f"processing speed : {stats.processing_fps:.1f} fps including video encoding")
    if out_dir:
        print(f"outputs          : {out_dir}/original.mp4, overlay.mp4, log.csv")


def cmd_video_overlay(args: argparse.Namespace) -> None:
    # Load the configs first: a typo in --vision-config / --pid must not truncate an existing log.csv.
    detector = CVLaneDetector(load_vision(args))
    controller = PIDController(load_pid(args.pid))
    source = FileVideoSource(args.input, max_frames=args.max_frames)
    out_dir = args.out or str(Path("outputs") / Path(args.input).stem)
    logger = DataLogger(out_dir, fps=source.get_fps(), video_scale=args.video_scale)
    loop = AutonomousLoop(source, detector, controller, MockActuator(),
                          OverlayRenderer(), logger, display=args.display)
    print(f"processing {args.input} ({source.frame_count()} frames @ {source.get_fps():.2f} fps) ...")
    stats = loop.run()
    print_summary(stats, out_dir, source.get_fps())
    print(f"track theme      : {detector.theme_summary()}")


def cmd_simulate(args: argparse.Namespace) -> None:
    scenario = Scenario(args.track, args.duration, noise=args.noise, seed=args.seed)
    sim = make_simulator(scenario)
    controller = PIDController(load_pid(args.pid))  # before the logger truncates an old log.csv
    name = Path(args.track).stem if args.track.endswith(".json") else args.track.replace(":", "_")
    out_dir = None if args.no_record else (args.out or str(Path("outputs") / f"sim_{name}"))
    logger = DataLogger(out_dir, fps=sim.camera.fps) if out_dir else None
    loop = AutonomousLoop(SimVideoSource(sim, args.duration), CVLaneDetector(), controller, SimActuator(sim),
                          OverlayRenderer(), logger, display=args.display,
                          realtime=not args.fast)  # pacing only applies with --display
    stats = loop.run()
    st = sim.stats
    print_summary(stats, out_dir, sim.camera.fps)
    print(f"race             : {st.laps} laps ({st.clean_laps} clean) in {st.time_s:.1f} s, "
          f"lap times {[round(t, 1) for t in st.lap_times_s]}, off-track events {st.off_track_events}")


def throttle_byte(text: str) -> int:
    """``--min/--max-throttle``: a byte from 0x80 (stop) to 0xFF. Anything lower would mean REVERSE."""
    try:
        value = int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number; write the byte in hex, e.g. 0x90")
    if not 0x80 <= value <= 0xFF:
        raise argparse.ArgumentTypeError(
            f"{text} = {value:#x} is outside 0x80 (stop) .. 0xFF; bytes below 0x80 drive in reverse. "
            "Write it in hex, e.g. 0x90 (a plain 90 is decimal = 0x5a)")
    return value


def cmd_live(args: argparse.Namespace) -> None:
    # Everything that can fail on bad arguments happens before anything talks to the car.
    # RCConfig also refuses --min-throttle above --max-throttle (ValueError -> "error: ..." exit 1).
    rc = RCConfig(car_ip=args.ip, control_port=args.port, min_throttle=args.min_throttle,
                  max_throttle=args.max_throttle, invert_steering=args.invert_steering, dry_run=args.dry_run)
    detector = CVLaneDetector(load_vision(args))
    controller = PIDController(load_pid(args.pid))
    url = args.url or f"rtsp://{args.ip}/live/ch00_1"
    source = LiveStreamVideoSource(url)
    out_dir = args.out or str(Path("outputs") / "live")
    actuator = None
    try:
        actuator = RCActuator(rc)  # starts the heartbeat (stop + center until the first command)
        logger = None if args.no_record else DataLogger(out_dir, fps=source.get_fps(),
                                                         video_scale=args.video_scale)
        loop = AutonomousLoop(source, detector, controller, actuator,
                              OverlayRenderer(), logger, display=not args.headless)
        print(f"throttle bytes   : stop {0x80:#x}, Speed > 0 % -> {rc.min_throttle:#x} .. {rc.max_throttle:#x}")
        print("Driving autonomously. Press Q in the video window (or Ctrl+C) to STOP the car.")
        try:
            stats = loop.run(max_frames=args.max_frames)
        except KeyboardInterrupt:
            stats = loop.stats  # loop.run() already stopped the car in its finally-block
    finally:
        # Normally loop.run() did both already (both are safe to repeat); this covers a
        # failure or Ctrl+C before the loop started.
        if actuator is not None:
            actuator.stop()
        source.release()
    print_summary(stats, out_dir if logger else None, source.get_fps())
    print(f"track theme      : {detector.theme_summary()}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    # A factory, not a source: a video file is reopened each time it ends, so it loops.
    if args.input:
        open_source = partial(FileVideoSource, args.input)
    else:
        open_source = partial(LiveStreamVideoSource, args.url or DEFAULT_RTSP_URL)
    start = load_vision(args)
    print("Move the sliders until only the road is white in the mask. S = save, SPACE = pause, Q = quit.")
    VisionCalibrator(open_source, args.save, start).run()


def cmd_benchmark(args: argparse.Namespace) -> None:
    if args.tracks:
        scenarios = [Scenario(t, args.duration, noise=args.noise) for t in args.tracks.split(",")]
    else:
        scenarios = [Scenario(s.track, args.duration, s.noise, s.seed) for s in DEFAULT_SCENARIOS]
    print(TABLE_HEADER)
    results = run_benchmark(scenarios, load_pid(args.pid), output_dir=args.out)
    passed = sum(m.passed for m in results)
    print(f"\n{passed}/{len(results)} scenarios pass the bar (>=1 lap < 60 s, never off-track). "
          f"Saved to {args.out}/benchmark.json and .csv")


def cmd_tune(args: argparse.Namespace) -> None:
    train = [Scenario(t, args.duration) for t in args.train.split(",")]
    validate = [Scenario(t, args.duration) for t in args.validate.split(",")]
    best = tune(train, validate, trials=args.trials, seed=args.seed, base=load_pid(args.pid))
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save).write_text(json.dumps(asdict(best), indent=2), encoding="utf-8")
    print(f"saved to {args.save}  (use it with: --pid {args.save})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Autonomous FPV RC car framework (Ex4 - The Amazing Race)")
    sub = p.add_subparsers(dest="mode", required=True)

    v = sub.add_parser("video-overlay", help="run the pipeline on a recorded FPV video")
    v.add_argument("--input", required=True, help="path to an .mp4 file")
    v.add_argument("--out", help="output folder (default outputs/<video name>)")
    v.add_argument("--max-frames", type=int)
    v.add_argument("--video-scale", type=float, default=1.0, help="scale saved videos, e.g. 0.5")
    v.add_argument("--display", action="store_true", help="show the overlay while processing")
    v.add_argument("--pid", help="JSON file with PID settings (from 'tune')")
    v.add_argument("--vision-config", help="JSON file with detector settings (from 'calibrate')")
    v.add_argument("--track-theme", choices=THEMES,
                   help="dark = navy road + white dashes, light = white road + black dashes, "
                        "auto = decide from the first second (default; a --vision-config keeps its own)")
    v.set_defaults(func=cmd_video_overlay)

    s = sub.add_parser("simulate", help="drive the simulated car")
    s.add_argument("--track", default="oval", help="oval | stadium | bean | playmat | random:<seed> | file.json")
    s.add_argument("--duration", type=float, default=60.0, help="race length in seconds")
    s.add_argument("--noise", type=float, default=0.0, help="0 = clean camera, 1 = noise + glare")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", help="output folder (default outputs/sim_<track>)")
    s.add_argument("--no-record", action="store_true")
    s.add_argument("--display", action="store_true",
                   help="watch the race in real time (1x, 25 fps); Q or ESC quits")
    s.add_argument("--fast", action="store_true", help="with --display: play as fast as the CPU allows")
    s.add_argument("--pid")
    s.set_defaults(func=cmd_simulate)

    lv = sub.add_parser("live", help="drive the REAL car over WiFi")
    lv.add_argument("--ip", default="172.16.11.1")
    lv.add_argument("--port", type=int, default=23458)
    lv.add_argument("--url", help=f"video URL (default {DEFAULT_RTSP_URL})")
    lv.add_argument("--min-throttle", default=DEFAULT_MIN_THROTTLE, type=throttle_byte,
                    help="throttle byte for the slightest Speed > 0%%, in hex: just enough to overcome the "
                         f"motor's stiction (default {DEFAULT_MIN_THROTTLE:#x}; must be <= --max-throttle)")
    lv.add_argument("--max-throttle", default=DEFAULT_MAX_THROTTLE, type=throttle_byte,
                    help="throttle byte at Speed 100%%, in hex: 0x80 = stop .. 0xFF "
                         f"(default {DEFAULT_MAX_THROTTLE:#x})")
    lv.add_argument("--invert-steering", action="store_true", help="use if the car steers the wrong way")
    lv.add_argument("--dry-run", action="store_true", help="do not send UDP packets")
    lv.add_argument("--headless", action="store_true", help="no video window")
    lv.add_argument("--max-frames", type=int)
    lv.add_argument("--out")
    lv.add_argument("--no-record", action="store_true")
    lv.add_argument("--video-scale", type=float, default=0.5,
                    help="scale of recorded videos (smaller = less CPU while driving)")
    lv.add_argument("--pid")
    lv.add_argument("--vision-config", help="JSON file with detector settings (from 'calibrate')")
    lv.add_argument("--track-theme", choices=THEMES,
                   help="dark = navy road + white dashes, light = white road + black dashes, "
                        "auto = decide from the first second (default; a --vision-config keeps its own)")
    lv.set_defaults(func=cmd_live)

    c = sub.add_parser("calibrate", help="tune the road colours / ROI with sliders (race day)")
    c.add_argument("--input", help="video file to calibrate on (looped)")
    c.add_argument("--url", help=f"live stream to calibrate on (default {DEFAULT_RTSP_URL})")
    c.add_argument("--vision-config", help="start from this JSON instead of the defaults")
    c.add_argument("--track-theme", choices=THEMES,
                   help="dark = navy road + white dashes, light = white road + black dashes, "
                        "auto = decide from the first second (default; a --vision-config keeps its own)")
    c.add_argument("--save", default="outputs/calibrated_vision.json")
    c.set_defaults(func=cmd_calibrate)

    b = sub.add_parser("benchmark", help="race the simulator on several tracks and report metrics")
    b.add_argument("--tracks", help="comma separated, e.g. oval,bean,random:7 (default: standard set)")
    b.add_argument("--duration", type=float, default=60.0)
    b.add_argument("--noise", type=float, default=0.0)
    b.add_argument("--out", default="outputs/benchmark")
    b.add_argument("--pid")
    b.set_defaults(func=cmd_benchmark)

    t = sub.add_parser("tune", help="random-search the controller gains in the simulator")
    t.add_argument("--train", default="oval,bean,random:1")
    t.add_argument("--validate", default="stadium,random:2,random:3")
    t.add_argument("--trials", type=int, default=15)
    t.add_argument("--duration", type=float, default=30.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--save", default="outputs/tuned_pid.json")
    t.add_argument("--pid", help="starting point")
    t.set_defaults(func=cmd_tune)
    return p


def main(argv: list[str] | None = None) -> int:
    # Windows consoles may not be able to print non-English folder names: never crash on that.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ConnectionError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # the loop's finally-block already stopped the car and closed the files
        print("interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
