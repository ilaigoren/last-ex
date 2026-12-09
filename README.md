# 🏎️ Autonomous 1:64 FPV RC Car

**A self-driving brain for a tiny WiFi race car: real-time computer vision, PID control, a custom FPV simulator and live UDP car control.**
Camera → lane detection → steering & speed → car, with no human in the loop and no GPU or training data.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/tests-156%2F156%20passing-brightgreen)
![Benchmark](https://img.shields.io/badge/benchmark-10%2F10%20passing-brightgreen)

---

## ✨ At a glance

| | |
|---|---|
| ⚡ **Real-time** | ~3–7 ms per frame in simulation, ~8 ms per 1080p frame on real FPV video, against a 40 ms budget at 25 fps |
| 🪶 **Lean (KISS)** | 4 packages: `opencv-python`, `numpy`, `imageio-ffmpeg` (optional: small H.264 videos) and `pytest`. CPU only, no GPU, no training data |
| 🧩 **Clean OOP** | 4 abstract interfaces (`VideoSource`, `LaneDetector`, `Controller`, `CarActuator`) with dependency injection: one loop drives a video, the simulator or the real car |
| ✅ **Verified** | 156 automated unit and integration tests, and 10/10 benchmark scenarios passing with 0 off-track events |

**The task:** drive the most clean laps in 1 minute on a play-mat track. The passing bar is 1 full lap in under 60 s without leaving the track.

## 🚀 Quickstart

```bash
pip install -r requirements.txt
python -m pytest                                                   # 156 tests
python main.py simulate --track bean --display                     # watch the simulated car race
python main.py video-overlay --input videos/2026110811243200.mp4   # run on a real FPV video
```

Each run writes to `outputs/<name>/`: `original.mp4`, `overlay.mp4` and `log.csv`. The videos are web-playable H.264 (`libx264`, CRF 28, `yuv420p`), at most 960 px wide (1080p → 960×540). They have exactly one frame per `log.csv` row, at the exact source FPS. This needs `imageio-ffmpeg` (in `requirements.txt`, ships its own ffmpeg); without it, OpenCV's larger `mp4v` is used. `*.mp4` is git-ignored: only the `overlay.mp4` files of `video_1`–`video_4` and `sim_playmat` are committed; `original.mp4` is a local copy of the input.

## 🎮 CLI modes

| Mode | Example | What it does |
|---|---|---|
| `simulate` | `python main.py simulate --track oval --noise 1 --display` | Races the simulated car for 60 s and prints laps, lap times and off-track events. `--noise 1` adds camera noise and glare. `--display` plays in real time (1×, 25 fps, so a 60 s race takes ~60 s; Q/ESC quits); add `--fast` to watch at full CPU speed. Without `--display` it never waits. |
| `video-overlay` | `python main.py video-overlay --input videos/<file>.mp4` | Runs the full pipeline on a recorded FPV video and writes the overlay video and `log.csv` to `outputs/<file>/` (or `--out <folder>`). Nothing moves. Prints the track theme it used. |
| `benchmark` | `python main.py benchmark` | Races 10 scenarios (tracks × noise) and writes a metrics table to `outputs/benchmark/`. |
| `tune` | `python main.py tune --trials 20` | Random search over the PID gains in the simulator, checked on held-out tracks. Saves `outputs/tuned_pid.json` (use it with `--pid`). |
| `calibrate` | `python main.py calibrate --input videos/<file>.mp4` | HSV and ROI sliders, with the road mask next to the overlay. The HSV sliders set the road surface of the active theme (navy asphalt or white mat). **S** saves `outputs/calibrated_vision.json`, including `track_theme` (use it with `--vision-config`). Also works on the live stream with `--url`. |
| `live` | `python main.py live --max-throttle 0x8A --track-theme light` | Drives the **real car** over WiFi. See the [race-day checklist](#-race-day-checklist-live-mode). |

**Track theme** (`video-overlay`, `live`, `calibrate`): `--track-theme auto | dark | light`.
- `dark`: a navy road with a **white** dashed center line (the original play-mat).
- `light`: a **white** road with a **black** dashed center line and solid black edge lines (`videos/white_track.mp4`).
- `auto` (the default): decides by majority vote over the first 25 frames (1 s) that show a mat, prints its choice and then locks it. Frames with neither enough navy road nor enough white mat (the car still in a hand, a wall, the floor) do not vote.
- A `--vision-config` JSON keeps the theme it was calibrated with.
- **In a live demo, pass the theme explicitly** anyway: off-mat frames no longer vote, but a hand-held shot that happens to look like a mat still could, and a locked theme stays for the whole run.

Tracks: `oval`, `stadium`, `bean`, `playmat`, `random:<seed>`, or your own `track.json`. `playmat` copies the real assignment mat: an outer loop plus an inner S made of a 180° **left** hairpin and a 180° **right** hairpin (22 cm radius), a right/left chicane, and red/white kerbs on the sharp curves. It is the only preset with sharp right turns.

## 🧠 Architecture

```mermaid
flowchart LR
    VS["VideoSource<br/>file · simulator · live RTSP"] -->|FramePacket| LD["LaneDetector<br/>OpenCV asphalt mask + scanlines"]
    LD -->|DetectionResult| C["Controller<br/>PID steering + adaptive speed"]
    C -->|ControlCommand| CA["CarActuator<br/>mock · simulator · UDP car"]
    LD -.-> OR["OverlayRenderer<br/>yellow line · arrow · HUD"]
    C -.-> OR
    OR -.-> DL["DataLogger (async thread)<br/>original.mp4 · overlay.mp4 · log.csv"]
    C -.->|exact command| DL
```

Every box is an abstract interface in [`src/interfaces/`](src/interfaces/), injected into one short [`AutonomousLoop`](src/engine/autonomous_loop.py).

**Commands.** `Wheel` runs 0–100 %: 0 = full left, **50 = straight**, 100 = full right. `Speed` runs 0–100 % and never reverses.

**Overlay vs. log.** The overlay is smoothed so people can read it:
- The yellow center line uses an adaptive EMA: steady when the line barely moves, quick to follow a real turn.
- The green steering arrow uses an EMA of the wheel.
- The HUD shows a 5-frame average.

`log.csv` (`time,frame,wheel,speed`) and the car always get the **exact per-frame** command.

<details>
<summary><b>How each stage works</b></summary>

* **Vision** ([cv_lane_detector.py](src/vision/cv_lane_detector.py)):
  - Masks the dark navy asphalt in the lower ~45 % of the frame, with HSV ranges measured on the real videos. White dashes and glare between asphalt count as road.
  - Finds the **white dashes of the center line**: unsaturated blobs ~2.3× brighter than the frame's own asphalt, with asphalt on both sides, and sized like a dash at their depth (edge lines, glare and mat texture are rejected).
  - **Light theme** (white mat): the road is the white surface, and the dashes are dark blobs inside it.
    - Solid black edge lines are rejected as too long for a dash. They stay road borders, because the mat continues past them.
    - The line is built from the dashes alone.
    - A frame counts as found only with at least 2 scanline dashes and at least 45 % white in view, so walls and hands are rejected.
    - The dark-theme code path is unchanged: the 3 original `log.csv` files are byte-identical.
  - Walks 28 scanlines bottom-up. Where a dash crosses a scanline the center is the dash centroid. In the gaps between dashes it uses the middle of the road, shifted onto the dash line. If only one road edge is visible, the other is estimated from perspective.
  - Where the scanlines stop (sharp bend, a road running sideways across the image), it hops from dash to dash in 2D.
  - A straight-line fit gives the near and look-ahead offsets in [−1, 1] for steering. The drawn line is a smooth curve along the arc length through all points, so it can bend sideways.
* **Control** ([pid_controller.py](src/control/pid_controller.py)):
  - PID on a blend of the near and far offsets, with a limit on how fast the steering can change.
  - Slows down in curves, crawls when the lane is lost, and stops if it stays lost.
* **Simulator** ([fpv_simulator.py](src/simulation/fpv_simulator.py)):
  - A kinematic bicycle model. Each frame is rendered by projecting the camera onto the flat mat with one `cv2.remap`.
  - Camera height, field of view, colours and road width are calibrated to the real videos.

</details>

## 📊 Results

**Simulator benchmark** (`python main.py benchmark`, 60 s races):

| Scenario | Laps (clean) | Best lap | Off-track | Mean \|lateral error\| | Latency mean / p95 |
|---|---|---|---|---|---|
| oval | 9 (9) | 6.6 s | 0 | 0.3 cm | 2.5 / 3.3 ms |
| stadium | 8 (8) | 7.2 s | 0 | 0.4 cm | 2.5 / 3.3 ms |
| bean | 7 (7) | 7.7 s | 0 | 0.3 cm | 2.8 / 3.6 ms |
| **playmat** (left + right hairpins) | 4 (4) | 12.0 s | 0 | 0.8 cm | 2.8 / 3.6 ms |
| random:1 | 7 (7) | 7.8 s | 0 | 0.2 cm | 2.8 / 3.6 ms |
| random:2 | 8 (8) | 6.6 s | 0 | 0.4 cm | 2.7 / 3.6 ms |
| random:3 | 8 (8) | 7.1 s | 0 | 0.3 cm | 2.6 / 3.6 ms |
| oval + noise/glare | 9 (9) | 6.6 s | 0 | 0.3 cm | 2.8 / 4.0 ms |
| random:4 + noise/glare | 7 (7) | 7.4 s | 0 | 0.2 cm | 2.7 / 3.9 ms |
| **playmat + noise/glare** | 4 (4) | 12.0 s | 0 | 0.8 cm | 2.8 / 4.2 ms |

**10/10 pass**, with zero off-track events. The left-turning loops get 7–9 clean laps per minute. `playmat` gets 4: its 22 cm hairpins force the car to slow down. On `playmat` the car cuts ~1.1 cm toward the inside on both left and right curves (worst 2.3 cm, limit 5.5 cm), so steering is symmetric.

**Real FPV videos** (`python main.py video-overlay`):

| Video | Frames | Lane found | On the dashes | Latency mean / p95 |
|---|---|---|---|---|
| `2026110811243200.mp4` → `--out outputs/video_1` | 893 | 98.5 % | 88.0 % | 8.6 / 13.3 ms |
| `2026110811251900.mp4` → `--out outputs/video_2` | 712 | 97.9 % | 89.6 % | 7.6 / 12.5 ms |
| `2026110811270800.mp4` → `--out outputs/video_3` | 736 | 98.5 % | 77.9 % | 7.9 / 12.3 ms |
| `white_track.mp4` (848×478, **light** theme) → `--out outputs/video_4` | 818 | 83.6 % | 83.6 % | 3.5 / 4.9 ms |

Videos 1–3 are 1920×1080 navy play-mat footage.

On `white_track`, `auto` picked **light** (25/25 frames):
- **Driving sections:** straight 98.6 %, S-curve 94.5 %, frames 381–650 99.3 %.
- **Hand-held section** (frames 695–765, camera lifted off the mat): **0 %** found, reported as LANE LOST rather than a made-up line.
- **The rest of the lost frames:** the camera looking away from its lane (651–694), and a hand in front of the lens while the car was put back down (766–800).

`overlay.mp4` is written at the exact source FPS with the same frame count as `log.csv`, as H.264 of ~3–5.5 MB that plays in GitHub's web UI.

Most "lane lost" frames are ones where the human driver pointed the car at a wall or off the mat. The full report, with tuning results and conclusions, is in [docs/results_summary.md](docs/results_summary.md).

## 🛡️ Race-day checklist (live mode)

1. Power on the car and join its WiFi (see [reference/my-car-control-master/README.md](reference/my-car-control-master/README.md)). Check the stream in VLC: `rtsp://172.16.11.1/live/ch00_1`.
2. **Lift the wheels off the ground** for the first run, with a gentle throttle:
   ```bash
   python main.py live --max-throttle 0x8A    # 0x80 = stop, 0x8A = the starter code's "gentle forward"
   ```
   `--max-throttle` is a byte from `0x80` to `0xFF`, written in hex. Anything else is refused, because bytes below `0x80` drive in reverse (a plain `90` would be decimal 90 = `0x5A`).
3. If the wheels steer the wrong way, add `--invert-steering`. To check the pipeline without sending packets, use `--dry-run`.
4. For new lighting (such as the classroom) or a different mat, run `python main.py calibrate` first, then add `--vision-config outputs/calibrated_vision.json`.
5. Put the car on the track and raise `--max-throttle` step by step.
6. **Emergency stop:** press **Q** in the video window, or **Ctrl+C**. The car is always sent stop + center on exit (10 packets over 0.5 s), even after an error or a failed start-up. Ctrl+C does not reach the video encoder, so the recording up to that moment is kept intact.
7. **Dead-man switch:** if no new command is computed for 0.5 s (frozen video stream, stuck loop), the heartbeat sends stop + center instead of repeating the last command. After 5 s without a frame the run ends.

The UDP protocol is unchanged from the course starter code and lives in [src/actuators/actuators.py](src/actuators/actuators.py):
- 16-byte packet, with steering in byte 9, throttle in byte 10 and an XOR checksum in byte 14.
- A 20 Hz heartbeat re-sends the current command, or stop + center once commands are 0.5 s stale.
- Wheel 0 / 50 / 100 % maps to steering byte 0x40 / 0x80 / 0xC0.

## 📁 Project layout

```
main.py                         CLI: simulate | video-overlay | benchmark | tune | calibrate | live
requirements.txt                opencv-python, numpy, imageio-ffmpeg, pytest
src/
├── interfaces/                 VideoSource, LaneDetector, Controller, CarActuator (ABCs)
├── models/data_models.py       FramePacket, DetectionResult, ControlCommand, RaceMetrics
├── vision/
│   ├── cv_lane_detector.py     OpenCV lane detector
│   └── calibrator.py           HSV / ROI slider calibration
├── control/pid_controller.py   PID steering + adaptive speed
├── io/                         video sources, overlay renderer, async data logger
├── actuators/actuators.py      Mock / Sim / RC (UDP) actuators
├── simulation/                 tracks + FPV simulator
└── engine/                     autonomous loop, benchmark and tuning
tests/                          156 unit + integration tests (pytest)
docs/                           SRS, simulator review, testing, results
videos/                         real FPV course videos
outputs/                        benchmark results, tuned PID, per-run log.csv + overlay.mp4
reference/my-car-control-master/   course starter code (car protocol reference)
```

## 📚 Documentation

| Document | Contents |
|---|---|
| [docs/SRS.md](docs/SRS.md) | Requirements specification (functional and non-functional) |
| [docs/simulation_review.md](docs/simulation_review.md) | Review of existing simulators, our FPV simulator, calibration to the real videos, sim-to-real gaps |
| [docs/testing_and_benchmark.md](docs/testing_and_benchmark.md) | PID tuning mechanism, benchmark metrics and test strategy |
| [docs/results_summary.md](docs/results_summary.md) | Full measured results, tuning study and conclusions |

## 🔧 Extending it

* **Different track colours:** run `calibrate`, or change `asphalt_lower` / `asphalt_upper` in `LaneDetectorConfig`.
* **Different car:** write a new `CarActuator` subclass. Nothing else changes.
* **Smarter vision (for example a neural net):** write a new `LaneDetector` subclass and pass it to `AutonomousLoop`.
