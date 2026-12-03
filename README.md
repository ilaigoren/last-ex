# 🏎️ The Amazing Race: an autonomous FPV RC car

> **Ex4, OOP course.** A tiny WiFi car with a roof camera has to drive laps on a
> play-mat race track **with no human in the loop**. This repository is the full
> brain: camera → lane detection → steering & speed → car, in real time.

| | |
|---|---|
| **Goal** | Most clean laps in 1 minute |
| **Passing bar** | 1 full lap in < 60 s without leaving the track |
| **Input** | Live FPV video (the real car over WiFi), a recorded video, or the built-in simulator |
| **Output** | Steering `Wheel %` (0 = full left, **50 = straight**, 100 = full right) and throttle `Speed %` (0 … 100, never reverse) |
| **Recorded** | Original video, overlay video (yellow center line + HUD), and `log.csv` (`time,frame,wheel,speed`, exact per-frame commands; the HUD shows a 5-frame average so it is readable) |

---

## ⚡ Quickstart (3 commands)

```bash
pip install -r requirements.txt
python main.py simulate --track bean --display        # watch the car race in the simulator
python main.py video-overlay --input videos/2026110811243200.mp4   # run on a real FPV video
```

The results go to `outputs/<name>/`: `original.mp4`, `overlay.mp4` and `log.csv`.

Run the tests with `python -m pytest`.

## 🎮 The six modes

| Command | What it does |
|---|---|
| `python main.py video-overlay --input <file.mp4>` | Runs the whole pipeline on a recorded FPV video and writes the overlay video and the CSV. Nothing moves. |
| `python main.py simulate --track oval` | Drives the simulated car for 60 s and prints laps, lap times and off-track events. Add `--display` to watch, or `--noise 1` for a noisy camera with glare. |
| `python main.py benchmark` | Races 8 scenarios (tracks × noise) and writes a metrics table to `outputs/benchmark/`. |
| `python main.py tune --trials 20` | "Trains" the controller: random search over the PID gains in the simulator, then checks the result on held-out tracks. Use the result with `--pid outputs/tuned_pid.json`. |
| `python main.py live` | Drives the **real car**. See the safety checklist below. |
| `python main.py calibrate --input <file.mp4>` (or `--url <rtsp>`) | Race-day colour tuning: HSV and ROI sliders, with the road mask shown next to the overlay. **S** saves `outputs/calibrated_vision.json`; use it with `--vision-config` in `video-overlay` and `live`. |

Tracks: `oval`, `stadium`, `bean`, `random:<any number>`, or your own `track.json`.

## 🚗 Driving the real car (live mode)

1. Power on the car and join its WiFi network (see [reference/my-car-control-master/README.md](reference/my-car-control-master/README.md)).
2. Check the video in VLC: `rtsp://172.16.11.1/live/ch00_1`.
3. **Lift the car off the ground** for the first try:
   ```bash
   python main.py live --max-throttle 0x8A        # 0x80 = stop, 0x8A = the starter code's "gentle forward"
   ```
4. If the wheels steer the wrong way, add `--invert-steering`. Raise `--max-throttle` slowly.
   New lighting or a different mat? Run `python main.py calibrate` first and add
   `--vision-config outputs/calibrated_vision.json`.
5. Press **Q** in the video window (or Ctrl+C) to stop. The car is **always** sent stop + center
   on exit, even after an error.

The UDP protocol (16-byte packet, steering byte 9, throttle byte 10, XOR checksum byte 14,
20 Hz heartbeat) is taken unchanged from the course starter code, in
[src/actuators/actuators.py](src/actuators/actuators.py). Wheel 50 % → steering byte 0x80, 0 % → 0x40, 100 % → 0xC0.

## 🧠 How it works (one picture)

```
 ┌─────────────┐  FramePacket  ┌───────────────┐ DetectionResult ┌───────────────┐ ControlCommand ┌─────────────┐
 │ VideoSource │ ────────────▶ │ LaneDetector  │ ──────────────▶ │  Controller   │ ─────────────▶ │ CarActuator │
 │ file / sim /│               │ OpenCV: navy  │                 │ PID steering  │                │ mock / sim /│
 │ live RTSP   │               │ asphalt mask  │                 │ + speed that  │                │ real UDP    │
 └─────────────┘               │ + scanlines   │                 │ adapts to it  │                └─────────────┘
                               └───────────────┘                 └───────────────┘
                                         └────────── OverlayRenderer + DataLogger (async) ──────────┘
```

* **Vision** ([cv_lane_detector.py](src/vision/cv_lane_detector.py)): keep the bottom ~45 % of the frame and mark
  the dark navy asphalt (HSV measured on the real videos). White dashes and glare spots *between*
  asphalt count as road. Then walk 12 scanlines bottom-up, following the road run, and take its middle.
  If only one road edge is visible, estimate the other one from perspective.
  A straight-line fit gives a near offset and a look-ahead offset in [−1, 1] for steering. The drawn
  yellow line uses a gentle curve fit, so it bends with the road, smoothed over frames so it doesn't jitter.
* **Control** ([pid_controller.py](src/control/pid_controller.py)): PID on a blend of the near and far offsets.
  The steering change per second is limited, the car slows down in curves, crawls when the lane is lost and
  stops if it stays lost.
* **Loop** ([autonomous_loop.py](src/engine/autonomous_loop.py)): ~25 lines. Every part is injected through an
  abstract interface (`src/interfaces/`), so the same loop drives a video, the simulator or the real car.
* **Simulator** ([fpv_simulator.py](src/simulation/fpv_simulator.py)): a kinematic bicycle model. Each frame
  is rendered by projecting every camera pixel onto the flat mat (one `cv2.remap`, ~10 ms). Camera height,
  FOV, colours and road width are calibrated to the real videos.

## 📊 Results at a glance

See [docs/results_summary.md](docs/results_summary.md) for the full tables.

* **Simulator:** 8/8 benchmark scenarios pass, with **7–9 clean laps per minute** (best lap ~6.6 s) and zero
  off-track events, including camera noise and glare.
* **Real videos:** the lane is found in ~93 % of frames, and the rest are mostly frames where the car faces a wall
  or is off the mat. Vision + control take **~3 ms per 1080p frame**, against a 40 ms budget at 25 fps.

## 📁 Project layout

```
main.py                     CLI (video-overlay | simulate | live | benchmark | tune | calibrate)
src/interfaces/             the 4 abstract contracts (VideoSource, LaneDetector, Controller, CarActuator)
src/models/data_models.py   FramePacket, DetectionResult, ControlCommand, RaceMetrics
src/vision/                 OpenCV lane detector + slider calibrator
src/control/                PID steering + adaptive speed
src/io/                     video sources, overlay renderer, async data logger
src/actuators/              Mock / Sim / real RC (UDP) actuators
src/simulation/             tracks + FPV simulator
src/engine/                 control loop + benchmark/tuning
tests/                      60 unit + integration tests (pytest)
docs/                       SRS, simulator review, testing & benchmark, results
videos/                     the real FPV course videos
reference/my-car-control-master/   course starter code (car protocol reference)
```

## 🔧 Adapting it

* **Different track colours?** Run `python main.py calibrate` and move the sliders, or change
  `asphalt_lower/upper` in `LaneDetectorConfig`.
* **Different car?** Write a new `CarActuator` subclass. Nothing else changes.
* **Smarter vision (e.g. a neural net)?** Write a new `LaneDetector` subclass and pass it to `AutonomousLoop`.
