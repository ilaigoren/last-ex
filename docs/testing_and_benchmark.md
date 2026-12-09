# Testing, benchmarking and tuning

## 1. Tuning ("training") mechanism
The detector is classical computer vision, so there is no dataset and no neural network to train.
What *is* learned is a small set of parameters:

| What | How it is learned | Where |
|---|---|---|
| HSV range of the road, ROI, horizon | Measured once from the real videos (HSV percentiles of the road area, asphalt coverage per image row) | `LaneDetectorConfig`, `docs/simulation_review.md` §3 |
| Road-width perspective factor | **Online**: an exponential moving average over every scanline where both road edges are visible | `CVLaneDetector._center_on_row` |
| Controller gains and speeds (`kp`, `kd`, look-ahead weight, max/min speed) | **Offline random search in the simulator** (`python main.py tune`) | `src/engine/benchmark.py::tune` |

**Tuning procedure** (`python main.py tune --trials 16 --duration 30`):
1. Score the current configuration on the *training* tracks (`oval, bean, random:1`).
2. For each trial, sample gains uniformly from `SEARCH_SPACE`, race all training tracks and compute the score
   `Σ (10·clean_laps − 15·off_track_events − off_track_seconds − 0.2·smoothness)`.
   This rewards clean laps and heavily punishes leaving the track, as the race rules do.
3. Keep the best configuration, then re-race it on *held-out* tracks (`stadium, random:2, random:3`) to check
   that it generalises and is not tuned to a single layout.
4. The result is saved to `outputs/tuned_pid.json`. Use it in any mode with `--pid outputs/tuned_pid.json`.

## 2. Benchmark metrics
`python main.py benchmark` races each scenario for 60 s of simulated time (one official race):

| Metric | Definition | Why it matters |
|---|---|---|
| `laps` | Full laps completed (progress along the center line ÷ track length) | Main objective |
| `clean_laps` | Laps with no off-track event | The race only counts clean laps |
| `best_lap_s` | Fastest lap time | Pass bar: < 60 s |
| `off_track_events` | Times the car's center left the road | Must be 0 to pass |
| `off_track_time_s` | Total time spent off the road | Severity |
| `mean_abs_lateral_error_m` | Mean distance from the road center | Precision |
| `mean_latency_ms`, `p95_latency_ms` | Time from frame in to command out (vision + control) | Real-time budget: 40 ms at 25 fps |
| `smoothness` | Mean absolute change of the steering per frame, on the internal ±100 scale (= 2 × the change in Wheel %) | Servo-friendly, stable driving |
| `lost_frames` | Frames with no lane detected | Vision robustness |
| `passed` | `laps ≥ 1 and best_lap < 60 s and off_track_events == 0` | The course pass bar |

Default scenarios: `oval`, `stadium`, `bean`, `playmat`, `random:1`, `random:2`, `random:3` (clean camera), plus
`oval`, `random:4` and `playmat` with camera noise, brightness jitter and glare. Results go to
`outputs/benchmark/benchmark.json` and `.csv`.

## 3. Test strategy
Run everything with `python -m pytest` (about 1 minute, headless, no car or GPU needed).

| Level | File | What is checked |
|---|---|---|
| Unit: vision | `tests/test_lane_detector.py` | Centered road → offset ≈ 0; the offset sign follows the road; the offset grows with the shift; points are in original-frame pixels; **lost line** (no road, black frame); **glare** on the road; **curves** seen ahead; the drawn center line bends with a curve; it is smoothed over frames (single-frame jumps damped) but the steering offset is not, and the smoothing resets after the lane is lost; vision config JSON save/load; calibration sliders; < 40 ms per 1080p frame |
| Unit: control | `tests/test_pid_controller.py` | Straight → max speed; steers toward the lane; **±100 % clamping**; speed drops in curves; **never reverses** (even with bad config); rate limit; lost lane → hold, then stop; **no derivative kick when the lane comes back**; integral decays while lost; Wheel % scale (50 = straight, 55 = a bit right); low confidence = lost; closed-loop convergence on a toy plant; reset |
| Unit: logging | `tests/test_data_logger.py` | **CSV header and format** `time,frame,wheel,speed` (wheel 0–100, 50 = straight); the HUD numbers refresh every 5 frames and show LANE LOST at once, while log.csv keeps the exact per-frame commands; videos and CSV have the same number of frames; the output video keeps the source FPS; file pipeline **time == frame / fps** |
| Unit: simulator | `tests/test_simulator.py` | Tracks are closed and drivable; `playmat` has sharp **left and right** turns (the older presets only turn left), its curvature flips when mirrored, and only it draws red/white kerbs; JSON round-trip; straight-line physics; + wheel = right turn; zero speed = no motion; **off-track detection** counted once; lap counting; driving backwards does not count laps; render geometry (wall above, navy asphalt below); noise reproducible and bounded |
| Integration | `tests/test_integration_loop.py` | **Sim → Vision → PID → Actuator → Logger** headless: a clean lap < 60 s, robust to noise and glare, **`playmat` left and right curves tracked symmetrically** (0 off-track, |mean error| within 5 mm), synchronised outputs, the car is always stopped on errors; RC packet protocol matches the starter code; byte mapping (Wheel 0/50/100 % → 0x40/0x80/0xC0), inversion and no reverse; `stop()` twice is safe |
| System: real data | `python main.py video-overlay` on `videos/*.mp4` | Valid overlay and CSV on real footage, latency within budget (see `results_summary.md`) |
| Acceptance: race day | `python main.py live` | ≥ 1 clean lap < 60 s with the real car |

### Edge cases explicitly covered
* **Lost line:** no road, black frame, or low confidence → hold steering at crawl speed, stop after 0.6 s.
  When the lane comes back, the derivative restarts from zero, so the steering does not jump.
* **Glare:** bright, unsaturated blobs with asphalt on both sides are treated as road. Tested in unit tests and in the noisy benchmark.
* **Curves:** look-ahead offset plus the near offset; speed is reduced with steering.
* **Wrong run picked near the car** (dash or kerb splitting the road): tracking restarts from the next scanline.
* **Road fills the whole row** (very close to the camera): the row is ignored, because it carries no lateral information.
