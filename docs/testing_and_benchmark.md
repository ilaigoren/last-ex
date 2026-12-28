# Training, benchmark and testing

Items 7 and 8 of the assignment: how the parameters are found, how a result is scored, and how we make sure nothing breaks. Both
the training and the benchmark have two halves, one in the simulator and one on real videos.

| | In the simulator | On real videos |
|---|---|---|
| **Training** | Automatic search over the controller settings ([1.1](#11-in-the-simulator-automatic-search)) | Record, replay, fix, test, drive again ([1.2](#12-on-the-real-car-record-replay-fix-drive-again)) |
| **Benchmark** | 10 races of 60 s, scored by the race rules ([2](#2-benchmark-in-the-simulator)) | Every archived run, plus laps counted from phone videos ([3](#3-benchmark-on-real-videos)) |

## 1. Training: how the parameters are found

The lane detector is classical computer vision, so there is no neural network and no labelled dataset. "Training" here means finding
good values for a small set of parameters:

| Parameters | How they are found | Where they are |
|---|---|---|
| Road colours, horizon, region of interest | Measured on the real videos | `LaneDetectorConfig`, [simulation review, section 3](simulation_review.md#3-calibration-to-the-real-course-videos) |
| Lane width in the picture | Learned while driving, from every row where both borders are visible | `CVLaneDetector`, `CorridorTracker` |
| Controller gains and speeds for the simulator | Automatic search | `tune` in [benchmark.py](../src/engine/benchmark.py) |
| Controller settings for the real car | Recorded runs, replayed and fixed one failure at a time | `live_pid_config()` in [pid_controller.py](../src/control/pid_controller.py), track presets in [main.py](../main.py) |

### 1.1 In the simulator: automatic search

`python main.py tune --trials 16 --duration 30`

1. Race the current settings on the *training* tracks (`oval`, `bean`, `random:1`) and compute the score
   `10 · clean laps − 15 · off-track events − seconds off track − 0.2 · steering roughness`.
2. For each trial, draw new random settings, race the same tracks and keep the settings if the score is better.
3. Race the winner on tracks it has *never seen* (`stadium`, `random:2`, `random:3`), to check that it did not just memorise the
   training tracks.
4. Save it to `outputs/tuned_pid.json`.

The search raised the score from 69 to 108 and cut a typical lap from about 10 s to 7 s, with clean laps on all unseen tracks
([details](results_summary.md#effect-of-tuning-python-mainpy-tune---trials-16---duration-30)).

### 1.2 On the real car: record, replay, fix, drive again

The simulator cannot teach everything: the real car reacts late, stalls under steering load and turns less tightly. We therefore
trained the real-car settings on recorded runs. One round looks like this:

1. **Record.** Every live run saves its videos, commands and measurements to `outputs/runs/`.
2. **Diagnose.** In the dashboard, step through the failure frame by frame: did the detector see the lane, and what did the
   controller answer?
3. **Fix and replay.** Change one thing, then run the new code on the *same* recorded video:
   `python main.py video-overlay --input <run>/original.mp4 --live-preset --track-theme pink --out outputs/check`
4. **Check for side effects.** Run the test suite, the simulator benchmark, and the simulator with real-car delay added
   (`python -m src.engine.real_car_check`).
5. **Drive again** and compare the two runs side by side in the dashboard.

Examples of what this found:

| What the recording showed | What we changed |
|---|---|
| The motor stalled at full lock | Extra throttle that grows with the steering |
| The paper's edge was taken for a corner | The detector follows three thin lines instead of the white area |
| The car ran wide in corners tighter than its turning circle | *Corner lock*: full lock until the lane ahead is straight again |
| The hard course was too fast at `0x95` | Range lowered to `0x92–0x93` |

A replay shows what the new code *would have commanded*. It cannot show where the car would have gone, which is why step 5 is
always a real run. The first rounds are written up with numbers in [results_summary.md](results_summary.md#3-first-real-car-run-outputslive-34-s-why-it-left-the-track).

## 2. Benchmark in the simulator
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

## 3. Benchmark on real videos

A real video does not say where the car really was, so it is scored on what the recording can prove.

| Tool | Input | What it measures |
|---|---|---|
| `python -m src.engine.lap_counter` | Top-down phone video | Laps, lap times, laps within 60 s, the driven path |
| `python -m src.engine.real_benchmark` | All runs in `outputs/runs/` | Lane found %, lost-lane and stop events, vision time, total computer delay, throttle bytes really sent, and whether videos and CSV match frame for frame |
| `python main.py video-overlay --input <video>` | Any FPV video | Lane found, processing time, theme detected |

**Results:** the three demo runs reach 6, 4 and 3 full laps in 60 s ([framework results](framework_results.md)). The archive has 80 runs
with 116,175 frames, and every one of them is in sync ([real_runs.csv](../outputs/benchmark/real_runs.csv)). On the four course videos the lane is found in 88.9–98.5 % of the
frames ([results summary](results_summary.md#2-real-fpv-videos-python-mainpy-video-overlay---input-videosfilemp4---out-outputsvideo_n)).

## 4. Testing strategy

`python -m pytest` runs **761 tests** in about 4 minutes. No car, graphics card or internet is needed.

We test at five levels. The lower ones are fast and point to the exact fault; the higher ones show that the whole system works.

| Level | Question it answers | How |
|---|---|---|
| 1. Unit | Does each part do its job? | Synthetic images and hand-made detections |
| 2. Integration | Do the parts work together? | Complete races in the simulator, checked for laps and off-track events |
| 3. Regression | Do old failures stay fixed? | Frames and situations from real failed runs, kept in `tests/data/` |
| 4. Real data | Does it work on real footage? | Course videos, recorded runs, the two benchmarks above |
| 5. On the car | Does it work on the track? | `live --dry-run` (sends nothing) → `live --test-hardware` (wheels lifted) → a real run |

Four rules must hold in every test, whatever the input is: **never crash, never invent a lane, never reverse, and stop when the lane stays
lost.**

### Extreme situations and edge cases

| Situation | What must happen | Test |
|---|---|---|
| **Camera** | | |
| Lens covered, blinded by a lamp, pure static | "Lost", no invented lane | `test_edge_cases.py::test_no_lane_is_invented_on_extreme_images` |
| Coloured sheet without any lines | "Lost" | same |
| 2×2 pixels, a single row, portrait, 4K | No crash | same |
| Resolution changes during the stream | Lane still found | `test_edge_cases.py::test_the_resolution_may_change…` |
| Glare on the road | Lane still found | `test_lane_detector.py::test_glare_on_the_road…` |
| Walls, ceiling, a hand, the car carried by hand | "Lost" | `test_track_theme.py`, `test_pink_track.py`, `test_live_real_car.py` |
| The sheet's own edge looks like a line | Not taken for a corner | `test_corridor_tracker.py` |
| Twice the benchmark's camera noise | Still completes a lap | `test_edge_cases.py::test_a_lap_is_still_completed…` |
| 3 to 5 times the noise, the limit of our vision | Stops instead of leaving the track | `test_edge_cases.py::test_a_camera_too_noisy_to_read…` |
| **Control** | | |
| Offsets that are not numbers, infinite or huge | Safe command within 0–100 % | `test_edge_cases.py::test_impossible_detections…` |
| Two frames with the same time, clock jumping back, 10 s freeze | Safe command | `test_edge_cases.py::test_odd_frame_times…` |
| 3000 random inputs, then no lane | Never reverses, always stops | `test_edge_cases.py::test_random_input_never_reverses…` |
| Lane flickers on and off every frame | The wheel stays calm | `test_edge_cases.py::test_a_lane_that_flickers…` |
| One-frame glitch, lane coming back | No sudden steering kick | `test_pid_controller.py`, `test_live_real_car.py` |
| Hairpins, S-bends, two left turns in a row, entering too far inside or outside | Full lock at the right time, clean release | `test_pink_*.py`, `test_light_live.py` |
| **Connection and safety** | | |
| Camera or WiFi dies during a race | Car stops, recording is kept | `test_edge_cases.py::test_a_camera_that_dies_mid_race…` |
| Stream freezes | Dead-man switch stops the car after 0.5 s | `test_live_safety.py`, `test_live_latency.py` |
| Camera black for 2 s, then back | Stops, then drives on | `test_edge_cases.py::test_a_blackout_in_the_simulator…` |
| Ctrl+C, or any error at any point | Stop + center is always sent | `test_live_safety.py`, `test_integration_loop.py` |
| Throttle value that would mean reverse | Refused with an explanation | `test_live_safety.py` |
| Emergency stop, lost window focus, keys held down | Car stops, no command left over | `test_cockpit.py`, `test_manual_reverse.py` |
| **Files and uploads** | | |
| Empty file, text file or random bytes named `.mp4` | Error message, no crash | `test_edge_cases.py`, `test_replay_upload.py` |
| Video cut off in the middle | Readable frames are processed, CSV stays in sync | `test_edge_cases.py::test_a_video_cut_off…` |
| One single frame, 5 or 120 fps, portrait, tiny picture, Hebrew file name | Replayed frame for frame | `test_edge_cases.py::test_unusual_videos…` |
| Damaged upload while another one is waiting | Only the damaged one fails | `test_replay_upload.py::test_a_damaged_video_fails_alone…` |
| Upload cancelled, server restarted during a job | Nothing left behind, shown as interrupted | `test_replay_upload.py` |
| Upload names or ids that point to other folders, requests from other web sites | Refused | `test_replay_upload.py`, `test_dashboard_server.py` |
| Driving from the website: the page freezes or closes, or the web server dies | Keys released, Automatic stopped, stop + center sent, recording saved | `test_web_sessions.py` |
| A device without the code, wrong codes one after another, a foreign web site | Nothing is shown and nothing can be driven; guessing is slowed down | `test_phone_access.py` |
| **Simulator and scoring** | | |
| Car placed far off the track | Stops, does not wander | `test_edge_cases.py::test_a_car_that_starts_far_off…` |
| Driving backwards, standing on the finish line | Not counted as laps | `test_simulator.py`, `test_real_benchmark.py` |
| Run whose video and CSV differ by one frame | Reported | `test_real_benchmark.py` |

### What each test file covers

| Area | Files |
|---|---|
| Lane detection | `test_lane_detector.py`, `test_track_theme.py`, `test_corridor_tracker.py`, `test_light_live.py`, `test_pink_track.py`, `test_pink_lane_on_sheet.py` |
| Steering and speed | `test_pid_controller.py`, `test_live_precurve.py`, `test_pink_corner_lock.py`, `test_pink_cross_release.py`, `test_pink_hairpin_entry.py`, `test_pink_hairpin_hold.py`, `test_pink_keep_lane.py`, `test_pink_lock_exit.py`, `test_pink_min_lock.py`, `test_pink_outside_hold.py`, `test_pink_second_left.py`, `test_pink_setup.py`, `test_pink_turn_slow.py` |
| Real car and safety | `test_live_real_car.py`, `test_live_safety.py`, `test_live_latency.py`, `test_cockpit.py`, `test_manual_reverse.py` |
| Simulator and complete races | `test_simulator.py`, `test_integration_loop.py`, `test_edge_cases.py` |
| Videos, CSV and overlay | `test_data_logger.py`, `test_video_writer.py`, `test_border_stabilizer.py` |
| Run archive, website, upload, scoring | `test_run_archive.py`, `test_dashboard_server.py`, `test_web_sessions.py`, `test_phone_access.py`, `test_palette.py`, `test_replay_upload.py`, `test_real_benchmark.py` |

A few tests check that a frame is processed in time. They can fail while the computer is busy with something else; run them again
on their own. Two tests open the cockpit window and are skipped on a computer without a display.

### What the tests cannot show

- Whether the car follows the lane on a *new* track or in new light. That needs a real run, after `--test-hardware` and, if the
  colours differ, `calibrate`.
- A car that is blocked but can still see the lane. The framework does not detect this
  ([framework results, section 7](framework_results.md#7-conclusions)).
