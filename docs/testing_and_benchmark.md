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
Run everything with `python -m pytest` (312 tests, about 2 minutes, no car or GPU needed). All are headless except two short cockpit-window smoke tests, which are skipped where Tk has no display.

| Level | File | What is checked |
|---|---|---|
| Unit: vision | `tests/test_lane_detector.py` | Centered road → offset ≈ 0; the offset sign follows the road; the offset grows with the shift; points are in original-frame pixels; **lost line** (no road, black frame); **glare** on the road; **curves** seen ahead; the drawn center line bends with a curve; it is smoothed over frames (single-frame jumps damped) but the steering offset is not, and the smoothing resets after the lane is lost; vision config JSON save/load; calibration sliders; < 40 ms per 1080p frame |
| Unit + real data: track themes | `tests/test_track_theme.py` | **light** theme (white road, black dashes): centered offset ≈ 0, offset sign follows the lane, the line rides on the black dashes and not on the solid edge lines or the black markings outside them; a white surface without dashes, or too little white in view, is **lost**; **all-dark frames are lost** in every theme; **auto** votes over the first frames, locks and never flips, and a majority wins over a few odd frames; **dark-mode regression**: auto on the play-mat returns exactly what dark returns; CLI `--track-theme` for video-overlay/live/calibrate (a calibrated JSON keeps its theme, the flag wins); light calibration sliders edit the white range and the calibrated JSON stores the resolved theme; on `videos/white_track.mp4`: straight and S-curve found, the **hand-held section lost** |
| Unit: control | `tests/test_pid_controller.py` | Straight → max speed; steers toward the lane; **±100 % clamping**; speed drops in curves; **never reverses** (even with bad config); rate limit; lost lane → hold, then stop; **no derivative kick when the lane comes back**; integral decays while lost; Wheel % scale (50 = straight, 55 = a bit right); low confidence = lost; closed-loop convergence on a toy plant; reset |
| Unit: logging | `tests/test_data_logger.py` | **CSV header and format** `time,frame,wheel,speed` (wheel 0–100, 50 = straight); the HUD numbers refresh every 5 frames and show LANE LOST at once, while log.csv keeps the exact per-frame commands; videos and CSV have the same number of frames; the output video keeps the source FPS; file pipeline **time == frame / fps** |
| Unit: simulator | `tests/test_simulator.py` | Tracks are closed and drivable; `playmat` has sharp **left and right** turns (the older presets only turn left), its curvature flips when mirrored, and only it draws red/white kerbs; JSON round-trip; straight-line physics; + wheel = right turn; zero speed = no motion; **off-track detection** counted once; lap counting; driving backwards does not count laps; render geometry (wall above, navy asphalt below); noise reproducible and bounded |
| Integration | `tests/test_integration_loop.py` | **Sim → Vision → PID → Actuator → Logger** headless: a clean lap < 60 s, robust to noise and glare, **`playmat` left and right curves tracked symmetrically** (0 off-track, |mean error| within 5 mm), synchronised outputs, the car is always stopped on errors; RC packet protocol matches the starter code; byte mapping (Wheel 0/50/100 % → 0x40/0x80/0xC0), inversion and no reverse; `stop()` twice is safe |
| Safety + robustness | `tests/test_live_safety.py` | `--min-throttle` / `--max-throttle` / `RCConfig` refuse bytes below 0x80 (reverse), above 0xFF, or min > max, and the throttle byte is clamped even for a config edited later; Speed 0 → `0x80`, Speed > 0 → linear into `[min, max]` (deadzone compensation); `RCActuator.set_throttle_range` updates the range at runtime, thread-safely, rejects bad values without changing anything, and does not feed the dead-man switch; the **dead-man switch** sends stop + center once commands are stale and resumes when they flow again; the live reader returns the **newest** frame and never releases the capture while a read is blocked; the loop stops the car on **Ctrl+C** and runs every cleanup step even if the logger fails; `live` stops the car if start-up fails after connecting; a bad `--vision-config` / `--pid` path never truncates an existing `log.csv`; an end-to-end `live --dry-run` on a video file; degenerate frames (1×1 px) and an ROI at the bottom edge are lost, not a crash; `auto` ignores off-mat frames; ffmpeg runs detached from the console's Ctrl+C and a dead ffmpeg is reaped with its pipes closed |
| Real car (first live run) | `tests/test_live_real_car.py` | steering left/center/right bytes + trim (stop uses the trimmed center) and their CLI validation; the `--test-hardware` sequence (bytes, ~5 s, stops on Ctrl+C, never opens the video); low-latency FFmpeg options that never override a user's own; stream fps measured (not the reported 30), skipped frames and buffer build-up; HUD lines leave the default overlay pixel-identical; the simulator PID defaults keep every real-car extra off; glitch filter, stop-when-lost (no creeping), start-confirm, continuous throttle through a curve, progressive steering, 0.4 s dropout bridging, steering-load throttle boost and steering deadzone (bytes, validation, CLI), pulse throttle as an off-by-default option; the light-theme live camera preset on real frames of the second run (finds the lane and steers the right way on straight / curve / hairpin; rejects start off the mat, mat edge, ceiling, mat border; the old settings took the last two for a lane), the relative-brightness gate, the perpendicular dash test and the fixed lane width, all off by default; the live preset uses the whole throttle range and stays on track with 0.32 s of command delay through the real bytes, where the simulator tuning leaves it; `diagnostics.csv` holds the real bytes and who drove (`mode`) |
| Real car: pre-curve braking + fourth-run fix | `tests/test_live_precurve.py` | the simulator defaults keep it off; slows for the curve ahead while the car is still centered, also for a lane bending away from it; a one-frame curve spike is ignored; the opt-in **entry coast** (off in both presets) fires once from a fast straight into a sharp curve, never from a slow or short straight, re-arms only after a fast stretch, and is cancelled when the lane is lost; speed comes back at most 150 %/s but drops at once; with the live preset and the real bytes, curves drop to the `0x95` floor below the straights' `--max-throttle` within two frames, full lock gets `0x99` (third run), **never `0x80` in a curve the camera sees**, and the car **still steers when it runs wide** (more than twice the round-4 preset's wheel at offset −0.69 / far +0.20); the byte → speed model and the **steering-load** model of `real_car_check`, under which the round-4 preset stalls and the fixed preset does not |
| Live latency | `tests/test_live_latency.py` | `RCActuator` sends a **changed** command at once (inside `send_command`), does not resend an unchanged one every frame (~20 packets/s, not 100 + 20), repeats it at the heartbeat rate (never silent 2 periods), and the **dead-man switch** still stops the car, after which the same command is sent again at once; the **ffmpeg pipe** command turns every buffer off (and keeps `nobuffer` / `-avioflags direct` off where they would drop frames or datagrams), reads raw BGR frames newest-first from a real clip, kills ffmpeg on release, and raises `ConnectionError` for a bad URL or a missing binary; `--rtsp-backend auto` prefers ffmpeg for network streams, falls back to OpenCV, never silently for a forced `ffmpeg`; OpenCV decodes network streams with one thread; the **non-blocking loop**: a 50 ms renderer does not slow the control loop, yet every frame is recorded in order (overlay reused while rendering lags); per-stage timings; the synchronous loop is unchanged; Q in the async window stops; post-processing errors stop the car; `diagnostics.csv` has the stage-timing columns |
| Cockpit (`--gui`) | `tests/test_cockpit.py` | starts in MANUAL with the car stopped; AUTO passes the controller through, MANUAL / E-STOP stop at once; M toggles once per press; AUTO restarts the controller once per entry; **hold-to-drive** W/↑, A/←, D/→ and the on-screen buttons, release = stop / straight at once; OS key auto-repeat ignored (Windows/macOS repeated presses, X11 release+press pairs), focus loss releases all keys; a drive key held through an E-STOP does not drive on; no stale command after the E-STOP returns (threaded); Q / Esc stop and quit; **+/−** nudge max throttle by 2 (once per press), min follows, clamped to `0x80`–`0xFF`; manual driving through the real `RCActuator` (inversion, trim, boost, live range) and its **dead-man switch**; the byte-mapped simulator actuator; real-time pacing; CLI `--gui` (exclusive with `--display` / `--headless`); PPM frames without Pillow; smoke tests of `simulate --gui` and `live --gui --dry-run` (skipped without a display) |
| System: real data | `python main.py video-overlay` on `videos/*.mp4` | Valid overlay and CSV on real footage, latency within budget (see `results_summary.md`) |
| Acceptance: race day | `python main.py live` | ≥ 1 clean lap < 60 s with the real car |

### Edge cases explicitly covered
* **Lost line:** no road, black frame, or low confidence → hold steering at crawl speed, stop after 0.6 s.
  When the lane comes back, the derivative restarts from zero, so the steering does not jump.
* **Glare:** bright, unsaturated blobs with asphalt on both sides are treated as road. Tested in unit tests and in the noisy benchmark.
* **Curves:** look-ahead offset plus the near offset; speed is reduced with steering.
* **Wrong run picked near the car** (dash or kerb splitting the road): tracking restarts from the next scanline.
* **Road fills the whole row** (very close to the camera): the row is ignored, because it carries no lateral information.
* **Inverted mat (light theme):** the white road continues past the black edge lines, so dark pixels are not bridged into the road (only accepted dashes are), blobs cut by the image border are not trusted as dashes, the line is built from scanline dashes only, and a frame without ≥ 2 of them or with < 45 % white in view is lost. This rejects hand-held shots of white walls and the thick curved edge line on the S-curve.
* **Theme auto-detection:** decided once by majority over the first 25 frames (1 s) that show a mat, then locked, so a moment of the camera pointing elsewhere cannot flip it. Frames with < 15 % navy and < 45 % white in the ROI (car in a hand, wall, floor) do not vote.
* **Frozen live stream:** the RC heartbeat sends stop + center once no new command came for 0.5 s; after 5 s without a frame the run ends and the normal stop sequence runs.
* **Wrong throttle byte:** `--max-throttle 90` (decimal = 0x5A, i.e. reverse) is refused with an error instead of driving backwards.
