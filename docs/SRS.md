# Software Requirements Specification: Autonomous FPV RC Car

## 1. Purpose and scope
The software drives a small WiFi FPV RC car (1:64 scale, roof-mounted camera) around a play-mat
race track **without any human in the loop**. It closes a real-time loop:
camera frame → lane detection → steering/throttle → car. The objective is to maximise the number of
clean laps in one minute. The minimum acceptance bar is **one full lap in under 60 s without leaving the track**.

The same software must also run on recorded FPV videos (offline evaluation) and in a built-in simulator
(development, testing and benchmarking without the car).

**In scope:** lane detection on the three kinds of track we were given (navy play-mat, white board, pink sheet), steering and speed
control, a simulator, driving the real car over WiFi, recording and scoring every run, and replaying a user's own video.

**Out of scope:** obstacle avoidance, other cars on track, mapping/localisation, training of deep models, and reversing by the
autopilot.

## 2. Definitions
| Term | Meaning |
|---|---|
| FPV | First-Person View: the video from the car's own camera |
| Wheel % | Steering command as shown in the HUD and CSV: 0 (full left) … 50 (straight) … 100 (full right). Internally the code uses the signed value 2·(Wheel % − 50), i.e. −100 … +100 |
| Speed % | Throttle command, 0 (stop) … 100 (full forward). Negative values are not allowed |
| Clean lap | A full lap during which the car's center never left the road |
| Off-track event | The car's center moves from inside the road to outside it |
| Theme | The colours of a track: `dark` (navy road), `light` (white board), `pink` (pink sheet) |
| Corner lock | Holding full lock from the moment a corner is confirmed until the lane ahead is straight again |
| Run | One recorded drive of the real car, with its own folder in `outputs/runs/` |
| ROI | Region of interest: the lower part of the image where the road is |

## 3. Stakeholders and users
* **Students (including non-CS students):** install, run and modify the code. They need a simple setup and readable code.
* **Course staff:** evaluate on race day and from recorded videos + CSV logs.

## 4. Functional requirements
| ID | Requirement | Verified by |
|---|---|---|
| FR-1 | Read frames from a video file, the simulator, or the car's live RTSP stream through one `VideoSource` interface. | `test_data_logger.py::test_file_pipeline_is_frame_synchronised`, `test_integration_loop.py` |
| FR-2 | Detect the lane center in each frame and report a near offset, a look-ahead offset and a confidence. | `test_lane_detector.py` |
| FR-3 | Report "lane lost" when no road is visible, rather than guessing. | `test_lost_line_on_frame_without_road`, `test_black_frame_is_not_a_road` |
| FR-4 | Compute Wheel % with a PID controller, clamped to full lock (0–100 %), with a rate limit. No derivative kick when the lane is re-acquired. | `test_pid_controller.py`, `test_no_derivative_kick_when_the_lane_comes_back` |
| FR-5 | Compute Speed % in [0, 100], slower in curves, and **never reverse**. | `test_never_reverses`, `test_speed_drops_in_curves_but_stays_in_range` |
| FR-6 | On a lost lane, keep the last steering at low speed, then stop after a timeout. | `test_lost_lane_holds_steering_then_stops` |
| FR-7 | Send commands to the real car using the starter-code UDP protocol (16 bytes, XOR checksum, 20 Hz heartbeat). | `test_rc_packet_protocol_matches_starter_code`, `test_rc_mapping_ranges_and_no_reverse` |
| FR-8 | Always stop the car (stop + center) when the loop ends, including on errors, Ctrl+C and a failed start-up; send stop + center when commands go stale for 0.5 s (frozen stream). Refuse throttle settings that would drive in reverse. | `test_loop_always_stops_the_car_even_on_errors`, `test_loop_stops_the_car_on_ctrl_c`, `test_cmd_live_stops_the_car_if_setup_fails_after_connecting`, `test_heartbeat_sends_stop_when_commands_stop_arriving`, `test_cli_max_throttle_rejects_reverse_and_garbage`, `test_cli_min_throttle_rejects_reverse_and_garbage`, `test_rc_config_rejects_min_throttle_above_max_throttle`, `test_set_throttle_range_does_not_feed_the_dead_man_switch` |
| FR-9 | Draw an overlay: the yellow detected center line (curved with the road) plus the "Wheel: XX%" and "Speed: YY%" HUD. | `video-overlay` runs on the real videos (`docs/results_summary.md`) |
| FR-10 | Record the original video, the overlay video and `log.csv` with header `time,frame,wheel,speed` (wheel 0–100, 50 = straight), one row per frame, synchronised with the videos. | `test_data_logger.py` |
| FR-11 | Simulate the car (kinematic model), the FPV camera, lap counting, lap times and off-track events on configurable tracks (presets, random seeds, JSON files). | `test_simulator.py` |
| FR-12 | Benchmark: run N scenarios headless and report laps, clean laps, best lap, off-track events/time, lateral error, latency and smoothness. | `main.py benchmark`, `test_integration_loop.py` |
| FR-13 | Tuning: search the controller parameters automatically in simulation and save them to JSON for reuse. | `main.py tune` |
| FR-14 | Provide one CLI with the modes `video-overlay`, `simulate`, `live`, `benchmark`, `tune`, `calibrate` and `dashboard`. | `README.md`, `test_live_safety.py`, `test_replay_upload.py` |
| FR-15 | Race-day calibration: tune the road HSV range and ROI with sliders on a video or the live stream, save it to JSON, and load it with `--vision-config`. | `test_vision_config_save_and_load`, `test_calibration_sliders_round_trip` |
| FR-16 | Track colour themes: `dark` (navy road, white dashes), `light` (white road, black dashes), `pink` (pink sheet, thin lines) and `auto` (dark or light: majority vote over the first frames that show a mat, then locked), selected with `--track-theme`; a calibrated JSON keeps its theme unless the flag overrides it. | `test_track_theme.py`, `test_pink_track.py`, `test_auto_ignores_off_mat_frames_before_the_car_is_on_the_track` |
| FR-17 | Live mode slows down for the curve ahead (far point off-center or bending away from the near one) before the car steers hard, then drives continuously through the curve; the simulator defaults keep this off. | `test_live_precurve.py` |
| FR-18 | Cockpit (`--gui` on `simulate` and `live`, tkinter only): starts in MANUAL with the car stopped; AUTO / MANUAL / E-STOP; hold-to-drive keys and buttons with OS key auto-repeat handled; max / min throttle changed while driving (`0x80`–`0xFF`, min ≤ max); manual commands use the same actuator, byte clamp, inversion, trim, dead-man switch and recording; closing it always stops the car first. | `test_cockpit.py` |
| FR-19 | On the white and pink tracks, whose corners can be tighter than the car's turning circle: hold full lock from a confirmed corner until the lane ahead is straight again, in both directions, through hairpins and S-bends. | `test_light_live.py`, `test_pink_corner_lock.py` and the other `test_pink_*.py` |
| FR-20 | Archive every live run in its own folder: both videos, `log.csv`, `diagnostics.csv` and `run_meta.json` (command, settings, code version, summary). | `test_run_archive.py` |
| FR-21 | Dashboard: a local web page to browse, compare and annotate runs, with video, charts and phone video in sync. | `test_dashboard_server.py` |
| FR-22 | Video replay: the user uploads a video of their own with a button and gets the overlay, the CSV and the measurements; a file that is not a usable video is refused with a reason. | `test_replay_upload.py` |
| FR-23 | Score real driving: count laps from a top-down video, and report detection, latency, throttle and frame synchronisation for every archived run. | `test_real_benchmark.py` |
| FR-24 | One website for everything, usable without internet: drive the real car (automatic, manual, stop, speed), drive the simulator with selectable colours, watch the overlay being drawn on an uploaded video, and review the runs. The driving code is the one `live` uses. | `test_web_sessions.py`, `test_palette.py` |
| FR-25 | Driving from the website fails safe: a page that closes or stops answering stops the car, and so does the end of the web server. | `test_web_sessions.py` |
| FR-26 | Smartphone web app: the same website opens in a phone's browser on the same Wi-Fi, without installing anything and without internet, and can drive, stop, upload a video and review runs. It is off unless started with `--phone`. A phone is let in by a QR code or a six-digit code that is new at every start; five wrong codes cause a 30 s pause. | `test_phone_access.py`; every page checked in a browser at 390 px width |

## 5. Non-functional requirements
| ID | Requirement | Target | Status |
|---|---|---|---|
| NFR-1 Real-time | Vision + control latency per frame | < 40 ms (one frame at 25 fps) | ~6–9 ms mean / 9–13 ms p95 on 1080p real video, ~2.5–3 ms in simulation |
| NFR-2 Freshness | Live mode always processes the newest frame (no growing buffer) | latest-frame reader thread | implemented |
| NFR-3 Non-blocking I/O | Video encoding must not stall the control loop; in live mode neither may overlay rendering, recording or the GUI | background writer thread; live: post-processing thread (control path = newest frame → detect → control → UDP) | implemented, `test_live_latency.py` |
| NFR-4 Safety | Car stops on exit, error, lost lane (after timeout) and stream loss (dead-man switch after 0.5 s without a new command); the autopilot never reverses (reverse only by hand in the cockpit's MANUAL mode, mirrored below 0x80, never below 0x60, cancelled by AUTO / E-STOP / focus loss); stopping twice is harmless | — | FR-6, FR-8, `test_rc_stop_can_be_called_twice`, `test_manual_reverse.py` |
| NFR-5 Simplicity (KISS) | Install with `pip install -r requirements.txt` (OpenCV, NumPy, imageio-ffmpeg, pytest); no GPU, no ML training data | ≤ 4 dependencies | 4 (imageio-ffmpeg optional) |
| NFR-6 Modularity (OOP) | Every stage sits behind an abstract interface and is injected into the loop | 4 ABCs | implemented |
| NFR-7 Testability | Headless automated tests cover every module, including extreme situations | pytest | 761 tests (2 cockpit-window smoke tests need a display); see the [edge-case table](testing_and_benchmark.md#extreme-situations-and-edge-cases) |
| NFR-8 Portability | Windows / macOS / Linux, Python ≥ 3.9 | — | developed on Windows, Python 3.13 |
| NFR-9 Reproducibility | Simulator runs and noise are deterministic for a given seed | — | `test_noise_is_reproducible_and_bounded` |
| NFR-10 Live latency | Low end-to-end video latency on the real car: low-delay decoder, PC frame-in → packet-out under one frame, a changed command sent at once | ~0.2 s video pipeline | ffmpeg pipe / 1-thread OpenCV: ~100 ms glass-to-loop on a local stream (OpenCV default: 615 ms); PC share 8.5 ms median, 15 ms p95 |

## 6. External interfaces
* **Car video:** RTSP `rtsp://172.16.11.1/live/ch00_1` (1920×1080, ~25 fps).
* **Car control:** UDP `172.16.11.1:23458`. Packet `ca 47 d5 00 00 00 00 00 66 SS TT 80 00 00 CC 99`,
  where `SS` = steering (0x40 = Wheel 0 % … 0x80 = 50 % … 0xC0 = 100 %), `TT` = throttle (0x80 = stop, higher = forward),
  `CC` = SS ^ TT ^ byte 11.
* **Files:** `.mp4` input; `.mp4` output as H.264 ≤ 960 px wide via `imageio-ffmpeg` (OpenCV `mp4v` fallback), `log.csv`, `benchmark.json/.csv`, `tuned_pid.json`.
* **Website:** HTTP on port 8000, for this computer only by default. With `--phone`, also for other devices on the same Wi-Fi, once they
  have given the code. The connection is not encrypted, so use a Wi-Fi network you trust.

## 7. Constraints and assumptions
* The track is a dark road with white markings (the course videos, `dark` theme), a white board with black lines
  (`light` theme) or a pink sheet with thin lines (`pink` theme). Other colours need new HSV thresholds (`calibrate`).
* The camera faces forward with a roughly level horizon.
* The car's exact steering direction and speed per throttle byte must be checked on the real car
  (`--invert-steering`, `--min-throttle` for the motor deadzone, `--max-throttle`).

## 8. Acceptance criteria
| # | Criterion | Status |
|---|---|---|
| 1 | `python -m pytest` passes | ✅ 761 tests |
| 2 | `python main.py benchmark`: every scenario completes ≥ 1 lap in < 60 s with 0 off-track events | ✅ 10 / 10 |
| 3 | `python main.py video-overlay` on each real video: `original.mp4`, `overlay.mp4` and `log.csv` with the same number of frames, mean latency below 40 ms | ✅ all four, 8–9 ms |
| 4 | Real car: ≥ 1 full lap in < 60 s without leaving the track | ✅ White board: 6 laps in 60 s, between the borders for the whole video. ✅ Easy pink: 4 laps in 60 s; laps 3 and 4 clean, laps 1 and 2 touched the outer line at one corner, and the car ran wide there on lap 5. ⚠️ Hard pink: 3 laps in 60 s, but none free of line contact: lap 1 clipped an inner corner, laps 2 and 3 touched the outer line in places, and the car left the lane on lap 4, after 66 s ([framework results](framework_results.md)) |
| 5 | Every real run is recorded with matching videos and CSV | ✅ 80 / 80 runs |
