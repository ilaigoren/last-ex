# Results summary

Measured on a Windows 11 laptop (CPU only, Python 3.13, OpenCV 5.1) with the default configuration
(`LaneDetectorConfig()` and the tuned `PIDConfig()`). Reproduce with the commands shown for each section. The benchmark numbers match
`outputs/benchmark/benchmark.json`, `benchmark.csv` and `run.txt` from the same run.

## 1. Simulator benchmark: 60 s races (`python main.py benchmark`)

| Scenario | Laps | Clean | Best lap | Off-track | Mean \|lateral\| | Latency mean / p95 | Smoothness | Pass |
|---|---|---|---|---|---|---|---|---|
| oval | 9 | 9 | 6.6 s | 0 | 0.4 cm | 1.2 / 1.7 ms | 3.85 | ✅ |
| stadium | 8 | 8 | 7.1 s | 0 | 0.5 cm | 0.9 / 1.1 ms | 3.77 | ✅ |
| bean | 7 | 7 | 7.7 s | 0 | 0.4 cm | 0.9 / 1.1 ms | 2.58 | ✅ |
| random:1 | 7 | 7 | 7.8 s | 0 | 0.3 cm | 0.9 / 1.1 ms | 2.28 | ✅ |
| random:2 | 9 | 9 | 6.6 s | 0 | 0.4 cm | 0.9 / 1.1 ms | 2.87 | ✅ |
| random:3 | 8 | 8 | 7.1 s | 0 | 0.3 cm | 0.9 / 1.1 ms | 2.62 | ✅ |
| oval + noise/glare | 9 | 9 | 6.6 s | 0 | 0.4 cm | 0.9 / 1.0 ms | 10.21 | ✅ |
| random:4 + noise/glare | 7 | 7 | 7.5 s | 0 | 0.4 cm | 0.9 / 1.2 ms | 10.06 | ✅ |

**8/8 scenarios pass**, with 7–9 clean laps per minute and zero off-track events. The road is 11 cm wide,
so the 0.3–0.5 cm mean error is under 10 % of the half-width. Camera noise doesn't cost laps, but the steering
gets about 3× less smooth.

### Effect of tuning (`python main.py tune --trials 16 --duration 30`)
| Configuration | Training score | Typical lap | Held-out tracks |
|---|---|---|---|
| Hand-set baseline (kp 110, kd 6, max speed 60 %) | 69.4 | ~10 s | all clean |
| Tuned (kp 135, kd 14, far weight 0.45, max speed 85 %) | 108.3 | ~7 s | stadium, random:2, random:3: 4/4 clean laps each in 30 s |

The tuner finds that **speed is the main lever**: the detector and PID stay accurate at ~0.68 m/s, so more speed
means more laps. The derivative gain is what keeps faster driving stable.

## 2. Real FPV videos (`python main.py video-overlay --input videos/<file>.mp4`)

| Video | Frames | FPS | Lane found | Latency mean / p95 | Processing speed (incl. 2× 1080p encoding) | Outputs |
|---|---|---|---|---|---|---|
| `2026110811243200.mp4` → `outputs/video_1` | 893 | 25.02 | 93.3 % | 2.9 / 4.0 ms | 36.3 fps | original.mp4, overlay.mp4, log.csv |
| `2026110811251900.mp4` → `outputs/video_2` | 712 | 24.96 | 93.1 % | 2.8 / 3.9 ms | 36.3 fps | ✓ |
| `2026110811270800.mp4` → `outputs/video_3` | 736* | 24.81 | 93.5 % | 2.8 / 4.0 ms | 36.4 fps | ✓ |

\* The file header says 739 frames, but only 736 can be decoded (container quirk). All 736 are processed and logged.

Checks:
* Both output videos keep the source resolution (1920×1080) and FPS, and have the **same frame count as the CSV**.
* `log.csv` has the header `time,frame,wheel,speed`. `time = frame / fps` (synchronised with the video), Wheel stays within 0…100 (50 = straight) and Speed within 0…100.
* Latency is about **14× below** the 40 ms frame budget at 25 fps (~3 ms mean, ~4 ms p95).
* The yellow line bends with the road (a quadratic fit for drawing only; steering still uses the stable straight-line fit)
  and is smoothed over frames: an EMA with α = 0.35 on the curve's polynomial coefficients (so the whole curve
  moves rigidly and stays locked to the road), and a single-frame jump of more than 12 % of the width gets only
  a quarter of that weight (a jump that persists is followed normally). When the lane drops
  out, the last line stays on screen for up to 3 frames (the frame is still reported as lost to the PID), and the
  smoothing resets after > 3 lost frames. Display only: `offset` / `lookahead_offset` are not smoothed.
  Frame-to-frame movement of the drawn line on video 1 (1920 px wide, mean |Δx| over the drawn points):

  | Drawn line | Mean | p95 | Max |
  |---|---|---|---|
  | Raw fit | 105 px | 330 px | 1176 px |
  | EMA α = 0.35 | 54 px | 155 px | 684 px |
  | EMA α = 0.22 + outlier damping | 38 px | 108 px | 479 px |
  | EMA α = 0.18 + outlier damping + 1.2 %/frame per-point step cap | 16 px | 23 px | 23 px |
  | EMA α = 0.35 on coefficients + outlier damping (current) | 50 px | 153 px | 676 px |

  The per-point step cap gave the smallest numbers but made the line lag and snake in turns (the points could
  not keep up with the road and moved independently), so it was removed: the current line moves more per frame
  because it follows the road.

* The green steering arrow shows an EMA (α = 0.20) of the commanded wheel, so it glides instead of twitching.

* The HUD numbers show the average of the last 5 commands and refresh every 5 frames (5×/s), so they can be
  read without pausing. "LANE LOST" still appears on the exact frame. Display only: the steering offsets and the
  commands sent to the car and written to `log.csv` are exactly per-frame.
* The ~7 % "lane lost" frames are mostly ones where the human driver pointed the car at a wall or off the mat.
  A few still show road at a sharp angle or across an intersection. In those frames the controller holds its
  last steering at crawl speed, as designed.
* These videos were driven by a human, so the logged commands show what *our* controller would have done. They cannot be scored as laps.

## 3. Race day (real car), to be filled in

`python main.py live --max-throttle 0x__ [--invert-steering] [--pid outputs/tuned_pid.json]`

| Attempt | max-throttle | Laps in 60 s | Clean laps | Best lap | Off-track | Notes |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |

Recordings: `outputs/live/original.mp4`, `overlay.mp4`, `log.csv`.

## 4. Conclusions
* A **classical CV pipeline** (HSV asphalt mask + scanline tracing + perspective width model) is accurate
  and fast enough for this task. It needs no training data and no GPU, and runs in ~3 ms per 1080p frame.
* **Calibrating on real footage mattered.** The first simulator guessed a road ~3× too wide relative to the
  camera height. Measuring the real road-width/height ratio (~2.2) fixed the detector's edge estimates
  and raised the real-video detection rate from ~85 % to ~93 %.
* **Dependency injection** let one 25-line loop drive a recorded video, the simulator and the real car. Every
  stage can be tested on its own.
* **Remaining risks for race day:** fisheye distortion, motion blur at higher speed, WiFi latency, and the
  unknown throttle-byte → speed curve. Mitigations: start with a gentle `--max-throttle` and raise it step by
  step; `--invert-steering` if needed; the lost-lane stop and the stop-on-exit safety are always active.
