# 🏎️ Autonomous 1:64 FPV RC Car

**A tiny WiFi race car that drives itself.** It has one small camera and no other sensor. A laptop watches the video, finds the
lane, and sends the steering and speed back to the car. Nobody touches the controls.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)
![Tests](https://img.shields.io/badge/tests-761%20passing-brightgreen)
![Benchmark](https://img.shields.io/badge/benchmark-10%2F10%20passing-brightgreen)

**Contents:** [The problem](#-the-problem) · [The car in action](#-the-car-in-action) ·
**[Web Control Center](#-web-control-center)** · [Assignment checklist](#-assignment-checklist) · [Quickstart](#-quickstart) ·
[Drive the real car](#-drive-the-real-car) · [Terminal reference](#-terminal-reference-optional) · [Recordings](#-recordings) ·
[Results](#-results) · [How it works](#-architecture) · [Tests and documents](#-testing--documentation)

---

## 🎯 The problem

**Goal.** Drive as many clean laps as possible in one minute on a tabletop track, with no human in the loop. The pass mark is one
full lap in under 60 seconds without leaving the lane.

**Why it is hard.** The car is a 1:64 toy. Its camera sits a few centimetres above the ground, sees only a short piece of road, and
sends its picture over WiFi with a delay. The car reacts late, it does not steer perfectly straight, and some corners are tighter
than it can turn.

**In scope:** finding the lane on three kinds of track (navy play-mat, white board, pink sheet), steering and speed control, a
simulator to practise in, driving the real car, and recording and scoring every run.

**Out of scope:** avoiding obstacles or other cars, building a map, and training a neural network.

**Our approach: keep it simple.** Classical computer vision and a PID controller, on an ordinary laptop. No graphics card, no
training data and four small Python packages.

## 🎬 The car in action

Three tracks, recorded on 28 December 2026. Left: a phone filming from above. Right: what the car sees at the same moment, with our
overlay on top (yellow = lane center, blue and green = lane borders, green arrow = steering). The videos have no sound.

**Click a preview to play the full video.**

| Track | Throttle | Full laps in 60 s | Best lap | Pace |
|---|---|---|---|---|
| 🩷 Hard pink course | `0x92–0x93` | **3** | 17.0 s | 3.3 laps/min |
| 🩷 Easy pink course | `0x94–0x95` | **4** | 10.8 s | 5.5 laps/min |
| ⬜ White board | `0x94–0x95` | **6** | 8.5 s | 6.7 laps/min |

Laps are counted from the phone video by [a small program](src/engine/lap_counter.py), not by eye. A lap counts once it is complete.

### 1. Hard pink course

[![One lap on the hard pink course](docs/media/track2_hard_pink_preview.webp)](docs/media/track2_hard_pink_side_by_side.mp4)

▶️ [Play the full video](docs/media/track2_hard_pink_side_by_side.mp4) · [recording of this run](outputs/runs/2026-12-28_17-29-04_pink_0x95)

Two 180° hairpins joined by an S-bend, with every corner tighter than the car's turning circle. The car has to enter each corner at the
right spot and hold full lock, so we drive it slower. It completes 3 laps (17.0, 18.4 and 18.4 s), clipping one inner corner on the
first and touching the outer line in places on the other two. On lap 4, after 66 s, it turns in too wide and leaves the lane. The failsafe then stops the motor by itself.

### 2. Easy pink course

[![One lap on the easy pink course](docs/media/track1_easy_pink_preview.webp)](docs/media/track1_easy_pink_side_by_side.mp4)

▶️ [Play the full video](docs/media/track1_easy_pink_side_by_side.mp4) · [recording of this run](outputs/runs/2026-12-28_17-31-54_pink_0x95)

A bean-shaped loop with wider corners. The car completes 4 laps of about 11 s each. The top-right corner is the difficult one: the car
touches the outer line there on laps 1 and 2, and runs wide on lap 5, 53 s in, where the run ends.

### 3. White board

[![One lap on the white board](docs/media/white_track_preview.webp)](docs/media/white_track_side_by_side.mp4)

▶️ [Play the full video](docs/media/white_track_side_by_side.mp4) · [recording of this run](outputs/runs/2026-12-28_18-55-34_light_0x95)

**Our demo in class**, and our best run: 7 laps in a row, 6 of them within the minute, all between 8.5 and 9.2 s. The car stays between the borders for the whole
video, and we stopped it by hand.

The full analysis, lap by lap: **[docs/framework_results.md](docs/framework_results.md)**.

## 💻 Web Control Center

One website for everything: the car, the simulator, your videos and the recordings.

```bash
python main.py dashboard --port 8000 --open
```

It opens http://localhost:8000. Stop it with Ctrl+C.

| Tab | What it does |
|---|---|
| **Real Car** | One panel: choose the track (**Pink**, **White** or **Navy**), set the top and lowest speed, connect. Then switch between **Automatic** and **Manual**, change the speed while driving, and stop with the red button. Our car's steering trim and `hold.json` are already set. *Check without driving* holds the **rehearsal** (drive on the video of an earlier run; nothing is sent to the car) and the **hardware self-test**. |
| **Simulator** | Drive, or let it drive, on six kinds of track. It opens on **our own track**, the 100 × 70 cm board of the white race video, drawn in pink; change any colour while it runs. |
| **Video Overlay** | Upload any video filmed from the car's height and watch the lane being drawn on it, from ¼× to full speed. The video stays on your computer (`outputs/replays/`). |
| **Runs** | Browse the recordings frame by frame, with charts, events, notes and a synced phone video. Tick two to compare them. |

**📶 100 % offline.** Nothing is loaded from the internet, so it is safe to use on the car's Wi-Fi.

**⌨️ Keys:** **W A S D** or arrows drive while held · **M** Automatic / Manual · **+ / −** top speed · **Space** or **Esc** stops, from every tab.

**🛑 Safety**
- The car stands still until you choose Automatic or press a drive key.
- It stops by itself if the page is closed or freezes, if the website crashes, or if the video stops.
- One browser tab or phone has the controls. Others can watch, stop the car or take over.
- The website runs the same `main.py live` as the terminal: same lane detector, controller and limits.

**🎨 Simulator colours** are only for you: the car's camera keeps seeing the navy play-mat. Tick *The car's camera sees these colours too* to test the lane detector on them. It knows navy, white and pink tracks; on a red road, for example, it finds no lane. On our track in white, keep the top speed at `0xE0` or less: at full speed the simulated car leaves the road.

### 📱 From your phone

Everything above also works in the browser of a phone. There is no app to install and no internet is needed.

```bash
python main.py dashboard --phone --open
```

1. Connect the phone to the **same Wi-Fi as the computer**. To drive the real car, that is the car's Wi-Fi.
2. Press **Use a phone** on the computer and scan the QR code, or type the address and the six-digit code by hand.
3. Drive: the picture, Automatic, Stop and the drive buttons fit on one screen.

- **The page does not open?** Allow Python in the Windows Firewall window that appears the first time (private *and* public networks),
  and switch off mobile data on the phone. Some Wi-Fi networks keep devices apart; then use another network or the computer.
- **Who gets in:** only phones that gave the code, which is new each time the website starts. Without `--phone` no other device can connect at all.
- **The computer keeps doing the work.** The phone shows the page and sends the buttons. If it locks or loses the Wi-Fi, the car stops by itself.

<details>
<summary><b>Repeat a race</b>: the exact speeds and terminal commands</summary>

In **Real Car**, choose Pink or White and set the two speeds from the [results table](#-the-car-in-action). The same in the terminal:

```bash
# 1. hard pink   2. easy pink   3. white board
python main.py live --track-theme pink --gui --min-throttle 0x92 --max-throttle 0x93 --steer-center-byte 0x75 --steer-left-byte 0x2A --pid hold.json
python main.py live --track-theme pink --gui --max-throttle 0x95 --steer-center-byte 0x75 --steer-left-byte 0x2A --pid hold.json
python main.py live --track-theme light --gui --max-throttle 0x95 --steer-center-byte 0x75 --steer-left-byte 0x2A --pid hold.json
```

| Setting | Meaning |
|---|---|
| `--min-throttle`, `--max-throttle` | The speed range on straights, as the raw byte sent to the motor (`0x80` = stop). Without `--min-throttle` it is `0x94`. In corners the software adds up to 4 bytes, because turned wheels rub. |
| `--steer-center-byte 0x75` | This car drives straight at `0x75`, not at the usual `0x80`. |
| `--steer-left-byte 0x2A` | Makes full left as strong as full right. |
| `--pid hold.json` | Keeps a confirmed turn going for 0.2 s when the corner drops out of view ([hold.json](hold.json)). |
| `setup_bias = 0` (default) | The car aims at the center line on straights and does not swing out before a corner. |

</details>

## ✅ Assignment checklist

| # | Task | Where |
|---|---|---|
| 1 | Repository, problem and scope | [The problem](#-the-problem) |
| 2 | Requirements (SRS) | [docs/SRS.md](docs/SRS.md) |
| 3 | Short review of simulators | [docs/simulation_review.md](docs/simulation_review.md) |
| 4 | Simulation close to the real video | [Simulation review, sections 2–4](docs/simulation_review.md) · [simulated race](outputs/sim_playmat/overlay.mp4) |
| 5 | Control-loop framework, given a simulation video | [docs/control_loop.md](docs/control_loop.md) · [autonomous_loop.py](src/engine/autonomous_loop.py) |
| 6 | Overlay with lane center, Wheel and Speed | [The car in action](#-the-car-in-action) · [course videos](#real-fpv-videos-video-overlay) |
| 7 | Training and benchmark, in simulation and on real videos | [Training, benchmark and testing, sections 1–3](docs/testing_and_benchmark.md) |
| 8 | Testing strategy and edge cases | [Section 4 of the same document](docs/testing_and_benchmark.md#4-testing-strategy) |
| 9 | Races, all recorded: original, overlay, CSV | [outputs/runs/](outputs/runs) (80 runs) · [framework results, section 6](docs/framework_results.md#6-every-race-is-recorded) |
| 10 | Recorded demo in class | [White board video](docs/media/white_track_side_by_side.mp4) · [all three runs](#-the-car-in-action) · [how to repeat it](docs/framework_results.md#the-recorded-demo) |
| 11 | Conclusions | [Framework results, section 7](docs/framework_results.md#7-conclusions) |
| – | Requirement: a simple smartphone app (web-based) | [From your phone](#-from-your-phone) |

## 🚀 Quickstart

```bash
pip install -r requirements.txt
python main.py dashboard --port 8000 --open     # the website
python -m pytest                                # 761 tests, about 4 min
```

No car is needed: start with the **Simulator** tab, or upload a video in **Video Overlay**.

## 🏁 Drive the real car

1. Turn the car on and join its Wi-Fi in Windows. Start the website and open **Real Car**: it shows when you are connected.
2. **Lift the wheels off the ground** and run the self-test (*Check without driving*). The wheels must go left, right and straight, then roll forward gently.
3. Put the car on the track, pointing along the lane. Choose **Pink**, **White** or **Navy** (the original play-mat): on the wrong colour it cannot find the lane. Our recorded races are on pink and white. On navy the lane finder was checked on the course videos, so start slowly there.
4. Set the speed, press **Connect to the car**, then **Automatic**. If it stalls in corners, raise the lowest speed.
5. **Space** stops the car. **End session** stops it and saves the recording.

<details>
<summary><b>From the terminal, or with another car or track</b></summary>

```bash
python main.py live --dry-run --track-theme light          # check the camera and the lane; sends nothing
python main.py live --test-hardware                        # 5 s self-test, wheels off the ground
python main.py calibrate --track-theme light               # new lighting or another mat; S saves the settings
python main.py live --track-theme light --gui              # drive, with a desktop window
```

- **Always name the track** (`light`, `pink` or `dark`): a wrong `auto` choice lasts the whole run.
- **The self-test** prints every step with its exact bytes. If left points right, add `--invert-steering`. If full lock is weak, widen it with `--steer-left-byte` / `--steer-right-byte`. If straight is not straight, trim with `--steer-center-byte`. If the wheels do not turn, raise `--min-throttle`.
- **After `calibrate`**, add `--vision-config outputs/calibrated_vision.json`.
- **Check the stream** in VLC: `rtsp://172.16.11.1/live/ch00_1`. The car's protocol is described in [the starter-code README](reference/my-car-control-master/README.md).
- **Stop:** **Q** in the video window or **Ctrl+C**. In the `--gui` window **Space** stops the car, and **Q** / **Esc** stop it and quit.
- **On exit** the car always gets stop + center (10 packets over 0.5 s), even after an error, and the recording is saved.
- **Dead-man switch:** with no new command for 0.5 s (frozen stream, stuck loop) the car is stopped. After 5 s without a frame the run ends.

</details>

<details>
<summary><b>Real-car settings in detail</b></summary>

**Real-car settings.** `live` deliberately differs from the simulator, which itself is unchanged:
- **Controller.** A slower, delay-tolerant preset (`live_pid_config` in [pid_controller.py](src/control/pid_controller.py)). It has a soft P term, an I term to cancel the car's pull and a median-of-3 glitch filter. It uses **progressive steering**: small errors stay calm on straights, while a real bend reaches full lock sooner. A **dropout of up to 0.4 s** is ridden out at a crawl with the steering held. After that the car **stops**, and it only drives again after 3 frames in a row see the lane. `--pid file.json` overrides single keys.
- **Speed: braking before the curve, but never stalling in it.** 100 % (`--max-throttle`, `0x98`) on a straight; a sharp curve drops to a quarter of the range above `--min-throttle` (`0x95` with the defaults).
  - It slows as soon as the lane ahead bends (far point off-center, or bending away from the near one), not once the car already steers hard.
  - It drives **continuously** through the curve: `--steer-throttle-boost` (default +4 bytes at full lock) adds throttle against the steering load, so full lock gets `0x99`.
  - After the curve it speeds back up over ~0.7 s.
  - It never coasts at `0x80` in a curve: at full lock the steering load nearly stalls the motor ([why](docs/results_summary.md#6-fourth-real-car-run-outputslive-159-s-cornering-got-worse)).
- **Camera.** The real car's horizon (55.5 %) and ROI (60 %) differ from the course videos. On the mat the lane width is fixed at what this camera shows, instead of being learned from the white run, which is the whole mat. Road pixels must also be at least 75 % as bright as the mat, because the floor next to it is light grey too. A stretched dark blob only counts as a dash if it has mat on both sides **across** it. A `--vision-config` replaces all of this.
- **Steering authority.** If `--test-hardware` shows that "half left" barely turns the wheels, add `--steer-deadzone 0x10`: any steering then starts at least that many bytes from the center.
- **Throttle.** Speed 0 % always sends `0x80` (stop). Any Speed > 0 % maps linearly into `[--min-throttle, --max-throttle]` (defaults `0x94`..`0x98`, from the real runs), so slow curve speeds still overcome motor stiction. Both bytes must be between `0x80` and `0xFF`, with min ≤ max; bytes below `0x80` mean reverse and are refused. If the car stalls in curves, raise `--min-throttle`; if straights are too fast or too slow, change `--max-throttle`. Both can be changed while driving.
- **Stream (low latency).** `--rtsp-backend auto` (default) decodes the stream with the bundled ffmpeg binary (imageio-ffmpeg) and pipes raw BGR frames into Python with every buffer off (`-fflags nobuffer -flags low_delay -probesize 32 -analyzeduration 0 -avioflags direct`); if that fails it falls back to OpenCV, which then decodes with **one** thread (OpenCV's default frame threading held back ~13 frames, about 0.5 s, on a 14-CPU laptop). `--rtsp-backend ffmpeg|opencv` forces one. A reader thread always keeps only the newest frame. `--rtsp-transport udp|tcp` forces a transport; `auto` tries UDP first, then TCP.
- **Control path.** The control thread only does newest frame → detect → control → UDP (about 8.5 ms median, 15 ms p95 on a laptop). Rendering the overlay, recording and the cockpit/OpenCV window run in a background thread; every frame is still recorded (when rendering falls behind, the previous overlay is reused), so `log.csv`, `diagnostics.csv` and both videos stay frame-synced. A changed command is sent at once; an unchanged one is only repeated by the 20 Hz heartbeat.
- **Check the end-to-end video latency** (stopwatch test): run a millisecond stopwatch on a phone, hold it in front of the car's camera next to the laptop screen showing the live window, and take a photo of both. The two times differ by the video latency (camera → WiFi → decoder → screen). Repeat 3–5 times and take the median.
- **Check any controller against real-car delay** in the simulator: `python -m src.engine.real_car_check` (`run_check(..., steering_load=9)` models the steering friction).

The UDP protocol is the course starter code's ([actuators.py](src/actuators/actuators.py)):
- A 16-byte packet: steering in byte 9, throttle in byte 10, XOR checksum in byte 14.
- A 20 Hz heartbeat. Wheel 0 / 50 / 100 % maps to steering byte 0x40 / 0x80 / 0xC0 (`--steer-left-byte` / `--steer-center-byte` / `--steer-right-byte`). Stop + center uses the trimmed center.

</details>

## ⌨️ Terminal reference (optional)

The website covers daily use. Every part also runs from the terminal; `benchmark`, `tune` and `calibrate` only there.

| Mode | Example | What it does |
|---|---|---|
| `dashboard` | `python main.py dashboard --port 8000 --open` | Starts the [Web Control Center](#-web-control-center). |
| `live` | `python main.py live --track-theme light --gui` | Drives the [real car](#-drive-the-real-car). |
| `simulate` | `python main.py simulate --track oval --noise 1 --display` | Races the simulated car for 60 s and prints laps, lap times and off-track events. `--noise 1` adds camera noise and glare. `--display` plays at 1×, `--fast` as fast as the CPU allows, `--gui` lets you drive. |
| `video-overlay` | `python main.py video-overlay --input videos/white_track.mp4` | Runs the full pipeline on a recorded video (nothing moves). Without `--input` it opens the website's **Video Overlay** tab. |
| `benchmark` | `python main.py benchmark` | Races 10 scenarios (tracks × noise) and writes the metrics to `outputs/benchmark/`. |
| `tune` | `python main.py tune --trials 20` | Random search over the PID gains in the simulator, checked on held-out tracks. Saves `outputs/tuned_pid.json` (use with `--pid`). |
| `calibrate` | `python main.py calibrate --input videos/white_track.mp4` | HSV + ROI sliders beside the road mask. **S** saves `outputs/calibrated_vision.json` with its `track_theme` (use with `--vision-config`). Without `--input` it uses the live stream. |

`--gui` (`live`, `simulate`) opens a desktop window with the same controls as the website. There **+ / −** change the top speed by 2 bytes. Reverse is only possible by hand, never in automatic mode.

**Tracks** (`simulate`, `benchmark --tracks`): `board`, `oval`, `stadium`, `bean`, `playmat`, `random:<seed>`, or a `track.json`. `board` is our own white board, [measured from the race video](docs/simulation_review.md#our-own-track). `playmat` copies the real mat. It has an outer loop, a right/left chicane, an inner S of a 180° **left** and a 180° **right** hairpin (22 cm radius), and red/white kerbs. `board` and `playmat` are the only presets with sharp right turns.

**Track theme** (`video-overlay`, `live`, `calibrate`): `--track-theme auto | dark | light | pink`.
- `dark`: navy road, **white** dashed center line (the original play-mat, `videos/2026…mp4`).
- `light`: **white** road, **black** dashed center line and solid black edge lines (`videos/white_track.mp4`).
- `pink`: pink sheet with thin lines and a dashed center line. Always choose it yourself; `auto` only tells dark from light.
- `auto` (default): majority vote over the first 25 frames (1 s) that show a mat, then locked. Off-mat frames (car in a hand, a wall, the floor) do not vote.
- A `--vision-config` JSON keeps the theme it was calibrated with; `--track-theme` overrides it.

## 📂 Recordings

Every drive and every processed video writes `original.mp4`, `overlay.mp4` and `log.csv` (`time,frame,wheel,speed`). A real drive adds `diagnostics.csv` (per frame: lane, bytes, delays, who drove) and `run_meta.json`: the exact command and settings, the code version and a summary.

| Folder | Contents | In git |
|---|---|---|
| `outputs/runs/<date>_<track>_<speed>/` | Every real drive | Yes, with videos |
| `outputs/live/` | A copy of the last real drive | Without videos |
| `outputs/replays/` | The website's simulator drives and uploaded videos | No |
| `outputs/<name>/`, or `--out <folder>` | `simulate` and `video-overlay` from the terminal | `overlay.mp4` of the examples below |

- **Frame-exact:** one video frame per `log.csv` row, at the source's own FPS.
- **Small and web-playable:** H.264, at most 960 px wide, no sound. Without `imageio-ffmpeg`, OpenCV's larger `mp4v` is the fallback.

## 📊 Results

The real car's races are under [The car in action](#-the-car-in-action) and in [framework_results.md](docs/framework_results.md). Below: the simulator and the course videos.

### Simulator benchmark (`python main.py benchmark`, 60 s races)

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

**10/10 pass** with zero off-track events ([benchmark.json](outputs/benchmark/benchmark.json)).
- **Laps:** the left-turning loops get 7–9 clean laps per minute; `playmat` gets 4, because its 22 cm hairpins force the car to slow down.
- **Steering is symmetric:** on `playmat` the car cuts ~1.1 cm toward the inside of both left and right curves (worst 2.3 cm, limit 5.5 cm).
- **Recording:** the clean `playmat` race is in [outputs/sim_playmat/overlay.mp4](outputs/sim_playmat/overlay.mp4) (`python main.py simulate --track playmat`).

### Real FPV videos (`video-overlay`)

```bash
python main.py video-overlay --input videos/2026110811243200.mp4 --out outputs/video_1
python main.py video-overlay --input videos/2026110811251900.mp4 --out outputs/video_2
python main.py video-overlay --input videos/2026110811270800.mp4 --out outputs/video_3
python main.py video-overlay --input videos/white_track.mp4      --out outputs/video_4
```

| Output | Source | Frames | Lane found | On the dashes | Latency mean / p95 |
|---|---|---|---|---|---|
| [video_1](outputs/video_1/overlay.mp4) | `2026110811243200.mp4` (1080p, dark) | 893 | 98.5 % | 88.0 % | 8.6 / 13.3 ms |
| [video_2](outputs/video_2/overlay.mp4) | `2026110811251900.mp4` (1080p, dark) | 712 | 97.9 % | 89.6 % | 7.6 / 12.5 ms |
| [video_3](outputs/video_3/overlay.mp4) | `2026110811270800.mp4` (1080p, dark) | 736 | 98.5 % | 77.9 % | 7.9 / 12.3 ms |
| [video_4](outputs/video_4/overlay.mp4) | `white_track.mp4` (848×478, light) | 818 | 88.9 % | – | 8.5 / 13.1 ms |

- **Videos 1–3:** `auto` picked **dark** (25/25 frames). Most lost frames are where the human driver pointed the car at a wall or off the mat.
- **`white_track`:** `auto` picked **light** (25/25 frames).
  - While driving (frames 0–650), the lane is found in every frame.
  - While the camera is lifted by hand (frames 695–765), 0 % is found: the overlay shows LANE LOST instead of a made-up line.
  - The other lost frames: the camera looking away from its lane (651–694), and a hand in front of the lens (766–800).
- **Output videos:** each `overlay.mp4` has the source FPS and exactly as many frames as its `log.csv` (H.264, 2.8–5.4 MB).

Full report, tuning study and conclusions: [docs/results_summary.md](docs/results_summary.md).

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

- **Commands:** `Wheel` runs 0–100 % (0 = full left, **50 = straight**, 100 = full right). `Speed` runs 0–100 % and never reverses (only reversing by hand logs a negative `speed`).
- **Overlay vs. log:** only the overlay is smoothed, so people can read it: an adaptive EMA on the yellow line, an EMA on the green arrow, and a 5-frame HUD average. `log.csv` and the car get the **exact per-frame** command.

<details>
<summary><b>How each stage works</b></summary>

* **Vision** ([cv_lane_detector.py](src/vision/cv_lane_detector.py)):
  - Masks the navy asphalt in the lower ~45 % of the frame, with HSV ranges measured on the real videos. White dashes and glare between asphalt count as road.
  - Finds the **dashes of the center line**: unsaturated blobs ~2.3× brighter than the frame's own asphalt, with asphalt on both sides, sized like a dash at their depth. Edge lines, glare and mat texture are rejected.
  - Walks 28 scanlines bottom-up. Where a dash crosses a scanline, the center is the dash centroid. In the gaps it uses the middle of the road, shifted onto the dash line. With one road edge visible, the other is estimated from perspective.
  - Where the scanlines stop (sharp bend, road running sideways), it hops from dash to dash in 2D.
  - A straight-line fit gives the near and look-ahead offsets in [−1, 1] for steering. The drawn line is a smooth curve along the arc length, so it can bend sideways.
  - **Light theme:** the road is the white surface and the dashes are dark blobs inside it. The solid black edge lines are too long to be dashes, so they stay road borders. The line is built from the dashes alone. A frame counts as found only with ≥ 2 scanline dashes and ≥ 45 % white in view, which rejects walls and hands.
* **Control** ([pid_controller.py](src/control/pid_controller.py)): PID on a blend of the near and far offsets, with a steering rate limit. Slows down in curves, crawls when the lane is lost, and stops after 0.6 s lost.
* **Simulator** ([fpv_simulator.py](src/simulation/fpv_simulator.py)): a kinematic bicycle model. Each frame is one `cv2.remap` of the flat mat into the camera. Camera height, field of view, colours and road width are calibrated to the real videos.

</details>

### Project layout

```
main.py                            CLI: simulate | video-overlay | benchmark | tune | calibrate | live | dashboard
hold.json                          the PID setting used in the races
requirements.txt                   opencv-python, numpy, imageio-ffmpeg, pytest
src/
├── interfaces/                    VideoSource, LaneDetector, Controller, CarActuator (ABCs)
├── models/data_models.py          FramePacket, DetectionResult, ControlCommand, RaceMetrics
├── vision/
│   ├── cv_lane_detector.py        OpenCV lane detector (dark / light / pink / auto themes)
│   └── calibrator.py              HSV / ROI slider calibration
├── control/pid_controller.py      PID steering + adaptive speed
├── io/                            video sources, overlay renderer, async data logger, H.264 writer
├── actuators/actuators.py         Mock / Sim / RC (UDP) actuators
├── simulation/                    tracks + FPV simulator
├── engine/                        autonomous loop, simulator benchmark, tuning, lap counter, real-run benchmark
├── ui/                            manual / automatic control (cockpit.py) + the --gui desktop window
├── runs/                          run archive: run_meta.json, KPIs / events, Markdown summary
└── dashboard/                     the Web Control Center: server, driving sessions (worker.py), pages (static/)
tests/                             761 tests (pytest)
docs/                              the documents listed below, and media/ with the three demo videos
videos/                            real FPV course videos
outputs/                           runs/ (every real race), benchmark/, laps/, video_1–4/, sim_playmat/, tuned PID
reference/my-car-control-master/   course starter code (car protocol reference)
```

### Extending it

* **Different track colours:** run `calibrate`, or edit the HSV ranges in `LaneDetectorConfig`.
* **Different car:** write a new `CarActuator` subclass. Nothing else changes.
* **Smarter vision (for example a neural net):** write a new `LaneDetector` subclass and pass it to `AutonomousLoop`.

## 📚 Testing & documentation

`python -m pytest` runs 761 tests in about 4 minutes, with no car or GPU. They cover vision, control, logging, the simulator, end-to-end races, live-mode safety, the website and its controls, video upload and [extreme situations](docs/testing_and_benchmark.md#extreme-situations-and-edge-cases): a dead camera, damaged files, heavy noise, nonsense input. All are headless except two short tests of the desktop window, which are skipped where Tk has no display.

| Document | Contents |
|---|---|
| [docs/framework_results.md](docs/framework_results.md) | **Start here:** the races, the recorded demo and the conclusions |
| [docs/SRS.md](docs/SRS.md) | Requirements: what the system must do, and how each point is checked |
| [docs/simulation_review.md](docs/simulation_review.md) | Existing simulators, our own simulator, and how close it is to the real video |
| [docs/control_loop.md](docs/control_loop.md) | From a simulation video to steering commands: the control-loop framework |
| [docs/testing_and_benchmark.md](docs/testing_and_benchmark.md) | Training, benchmark, testing strategy and edge cases |
| [docs/results_summary.md](docs/results_summary.md) | Engineering log: simulator results, course videos, tuning study and the first real runs |
