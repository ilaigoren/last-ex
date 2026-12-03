# 🏎️ Autonomous 1:64 FPV RC Car

**A self-driving brain for a tiny WiFi race car: real-time computer vision, PID control, a custom FPV simulator and live UDP car control.**
Camera → lane detection → steering & speed → car, with no human in the loop and no GPU or training data.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/tests-62%2F62%20passing-brightgreen)
![Benchmark](https://img.shields.io/badge/benchmark-8%2F8%20passing-brightgreen)

---

## ✨ At a glance

| | |
|---|---|
| ⚡ **Real-time** | ~1.0 ms per frame in simulation, ~2.8 ms per 1080p frame on real FPV video, against a 40 ms budget at 25 fps |
| 🪶 **Lean (KISS)** | Only 3 packages: `opencv-python`, `numpy`, `pytest`. CPU only, no GPU, no training data |
| 🧩 **Clean OOP** | 4 abstract interfaces (`VideoSource`, `LaneDetector`, `Controller`, `CarActuator`) with dependency injection: one loop drives a video, the simulator or the real car |
| ✅ **Verified** | 62 automated unit and integration tests, and 8/8 benchmark scenarios passing with 0 off-track events |

**The task:** drive the most clean laps in 1 minute on a play-mat track. The passing bar is 1 full lap in under 60 s without leaving the track.

## 🚀 Quickstart

```bash
pip install -r requirements.txt
python -m pytest                                                   # 62 tests
python main.py simulate --track bean --display                     # watch the simulated car race
python main.py video-overlay --input videos/2026110811243200.mp4   # run on a real FPV video
```

Each run writes to `outputs/<name>/`: `original.mp4`, `overlay.mp4` and `log.csv`.

## 🎮 CLI modes

| Mode | Example | What it does |
|---|---|---|
| `simulate` | `python main.py simulate --track oval --noise 1 --display` | Races the simulated car for 60 s and prints laps, lap times and off-track events. `--noise 1` adds camera noise and glare. |
| `video-overlay` | `python main.py video-overlay --input videos/<file>.mp4` | Runs the full pipeline on a recorded FPV video and writes the overlay video and `log.csv`. Nothing moves. |
| `benchmark` | `python main.py benchmark` | Races 8 scenarios (tracks × noise) and writes a metrics table to `outputs/benchmark/`. |
| `tune` | `python main.py tune --trials 20` | Random search over the PID gains in the simulator, checked on held-out tracks. Saves `outputs/tuned_pid.json` (use it with `--pid`). |
| `calibrate` | `python main.py calibrate --input videos/<file>.mp4` | HSV and ROI sliders, with the road mask next to the overlay. **S** saves `outputs/calibrated_vision.json` (use it with `--vision-config`). Also works on the live stream with `--url`. |
| `live` | `python main.py live --max-throttle 0x8A` | Drives the **real car** over WiFi. See the [race-day checklist](#-race-day-checklist-live-mode). |

Tracks: `oval`, `stadium`, `bean`, `random:<seed>`, or your own `track.json`.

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

Every box is an abstract interface in [`src/interfaces/`](src/interfaces/), injected into a ~25-line [`AutonomousLoop`](src/engine/autonomous_loop.py).

**Commands.** `Wheel` runs 0–100 %: 0 = full left, **50 = straight**, 100 = full right. `Speed` runs 0–100 % and never reverses.

**Overlay vs. log.** The overlay is smoothed so people can read it:
- The yellow center line uses an EMA on its curve coefficients.
- The green steering arrow uses an EMA of the wheel.
- The HUD shows a 5-frame average.

`log.csv` (`time,frame,wheel,speed`) and the car always get the **exact per-frame** command.

<details>
<summary><b>How each stage works</b></summary>

* **Vision** ([cv_lane_detector.py](src/vision/cv_lane_detector.py)):
  - Masks the dark navy asphalt in the lower ~45 % of the frame, with HSV ranges measured on the real videos. White dashes and glare between asphalt count as road.
  - Walks 12 scanlines bottom-up and takes the middle of the road on each. If only one road edge is visible, the other is estimated from perspective.
  - A straight-line fit gives the near and look-ahead offsets in [−1, 1] for steering. A curve fit is used only for the drawn line.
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
| oval | 9 (9) | 6.6 s | 0 | 0.4 cm | 1.2 / 1.7 ms |
| stadium | 8 (8) | 7.1 s | 0 | 0.5 cm | 0.9 / 1.1 ms |
| bean | 7 (7) | 7.7 s | 0 | 0.4 cm | 0.9 / 1.1 ms |
| random:1 | 7 (7) | 7.8 s | 0 | 0.3 cm | 0.9 / 1.1 ms |
| random:2 | 9 (9) | 6.6 s | 0 | 0.4 cm | 0.9 / 1.1 ms |
| random:3 | 8 (8) | 7.1 s | 0 | 0.3 cm | 0.9 / 1.1 ms |
| oval + noise/glare | 9 (9) | 6.6 s | 0 | 0.4 cm | 0.9 / 1.0 ms |
| random:4 + noise/glare | 7 (7) | 7.5 s | 0 | 0.4 cm | 0.9 / 1.2 ms |

**8/8 pass**, with 7–9 clean laps per minute and zero off-track events.

**Real FPV videos** (`python main.py video-overlay`, 1920×1080):

| Video | Frames | Lane found | Latency mean / p95 |
|---|---|---|---|
| `2026110811243200.mp4` → `outputs/video_1` | 893 | 93.3 % | 2.9 / 4.0 ms |
| `2026110811251900.mp4` → `outputs/video_2` | 712 | 93.1 % | 2.8 / 3.9 ms |
| `2026110811270800.mp4` → `outputs/video_3` | 736 | 93.5 % | 2.8 / 4.0 ms |

Most "lane lost" frames are ones where the human driver pointed the car at a wall or off the mat. The full report, with tuning results and conclusions, is in [docs/results_summary.md](docs/results_summary.md).

## 🛡️ Race-day checklist (live mode)

1. Power on the car and join its WiFi (see [reference/my-car-control-master/README.md](reference/my-car-control-master/README.md)). Check the stream in VLC: `rtsp://172.16.11.1/live/ch00_1`.
2. **Lift the wheels off the ground** for the first run, with a gentle throttle:
   ```bash
   python main.py live --max-throttle 0x8A    # 0x80 = stop, 0x8A = the starter code's "gentle forward"
   ```
3. If the wheels steer the wrong way, add `--invert-steering`. To check the pipeline without sending packets, use `--dry-run`.
4. For new lighting (such as the classroom) or a different mat, run `python main.py calibrate` first, then add `--vision-config outputs/calibrated_vision.json`.
5. Put the car on the track and raise `--max-throttle` step by step.
6. **Emergency stop:** press **Q** in the video window, or **Ctrl+C**. The car is always sent stop + center on exit, even after an error.

The UDP protocol is unchanged from the course starter code and lives in [src/actuators/actuators.py](src/actuators/actuators.py):
- 16-byte packet, with steering in byte 9, throttle in byte 10 and an XOR checksum in byte 14.
- A 20 Hz heartbeat re-sends the current command.
- Wheel 0 / 50 / 100 % maps to steering byte 0x40 / 0x80 / 0xC0.

## 📁 Project layout

```
main.py                         CLI: simulate | video-overlay | benchmark | tune | calibrate | live
requirements.txt                opencv-python, numpy, pytest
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
tests/                          62 unit + integration tests (pytest)
docs/                           SRS, simulator review, testing, results
videos/                         real FPV course videos
outputs/                        benchmark results, tuned PID, per-video log.csv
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
