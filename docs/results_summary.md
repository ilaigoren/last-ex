# Results summary

Measured on a Windows 11 laptop (CPU only, Python 3.13, OpenCV 5.1) with the default configuration
(`LaneDetectorConfig()` and the tuned `PIDConfig()`). Reproduce with the commands shown for each section. The benchmark numbers match
`outputs/benchmark/benchmark.json`, `benchmark.csv` and `run.txt` from the same run.

## 1. Simulator benchmark: 60 s races (`python main.py benchmark`)

| Scenario | Laps | Clean | Best lap | Off-track | Mean \|lateral\| | Latency mean / p95 | Smoothness | Pass |
|---|---|---|---|---|---|---|---|---|
| oval | 9 | 9 | 6.6 s | 0 | 0.3 cm | 2.5 / 3.3 ms | 4.25 | ✅ |
| stadium | 8 | 8 | 7.2 s | 0 | 0.4 cm | 2.5 / 3.3 ms | 3.63 | ✅ |
| bean | 7 | 7 | 7.7 s | 0 | 0.3 cm | 2.8 / 3.6 ms | 3.73 | ✅ |
| **playmat** (left + right hairpins) | 4 | 4 | 12.0 s | 0 | 0.8 cm | 2.8 / 3.6 ms | 6.06 | ✅ |
| random:1 | 7 | 7 | 7.8 s | 0 | 0.2 cm | 2.8 / 3.6 ms | 3.64 | ✅ |
| random:2 | 8 | 8 | 6.6 s | 0 | 0.4 cm | 2.7 / 3.6 ms | 3.62 | ✅ |
| random:3 | 8 | 8 | 7.1 s | 0 | 0.3 cm | 2.6 / 3.6 ms | 3.47 | ✅ |
| oval + noise/glare | 9 | 9 | 6.6 s | 0 | 0.3 cm | 2.8 / 4.0 ms | 7.20 | ✅ |
| random:4 + noise/glare | 7 | 7 | 7.4 s | 0 | 0.2 cm | 2.7 / 3.9 ms | 6.68 | ✅ |
| **playmat + noise/glare** | 4 | 4 | 12.0 s | 0 | 0.8 cm | 2.8 / 4.2 ms | 8.54 | ✅ |

**10/10 scenarios pass** with zero off-track events. The left-turning loops get 7–9 clean laps per minute. The road is 11 cm wide,
so their 0.2–0.4 cm mean error is under 10 % of the half-width. Camera noise doesn't cost laps, but the steering
gets about 2× less smooth. (Latency varies with machine load. This run measured 2.5–2.8 ms mean, while an earlier,
busier run measured ~7 ms. Every value is far below the 40 ms frame budget.)

### Left vs. right turns (`playmat`)
`oval`, `stadium` and `bean` contain no right curve tighter than 1 m radius, so they never test
steering to the right. `playmat` copies the real mat. Driven counter-clockwise, it has four 90° left
corners, a right/left chicane, and an inner S: a 180° left hairpin straight into a 180° right hairpin, both
with a 22 cm radius. The car drives 4 clean 12.0 s laps, with or without noise. The hairpins hold it to
~0.6 m/s, so it gets fewer laps than on the loops. Lateral error was logged per curve direction
(curvature radius < 50 cm; + = left of center) over the full 60 s race:

| Track | Left curves: mean / worst | Right curves: mean / worst | Off-track |
|---|---|---|---|
| playmat | +1.08 / 1.85 cm | −1.12 / 1.85 cm | 0 |
| playmat + noise/glare | +1.01 / 2.11 cm | −1.08 / 2.25 cm | 0 |
| playmat mirrored (lefts ↔ rights) | +1.16 / 2.05 cm | −0.98 / 1.86 cm | 0 |
| playmat mirrored + noise/glare | +0.90 / 2.04 cm | −0.90 / 1.97 cm | 0 |

On both sides the car cuts toward the inside of the curve by about the same ~1 cm. Mirroring the track
mirrors the numbers, so the detector and controller have no left/right bias, and no fix was needed.
`tests/test_integration_loop.py::test_playmat_left_and_right_turns_are_driven_symmetrically` keeps this
checked: |mean left| and |mean right| must stay within 5 mm of each other.

### Effect of tuning (`python main.py tune --trials 16 --duration 30`)
| Configuration | Training score | Typical lap | Held-out tracks |
|---|---|---|---|
| Hand-set baseline (kp 110, kd 6, max speed 60 %) | 69.4 | ~10 s | all clean |
| Tuned (kp 135, kd 14, far weight 0.45, max speed 85 %) | 108.3 | ~7 s | stadium, random:2, random:3: 4/4 clean laps each in 30 s |

The tuner finds that **speed is the main lever**: the detector and PID stay accurate at ~0.68 m/s, so more speed
means more laps. The derivative gain is what keeps faster driving stable.

## 2. Real FPV videos (`python main.py video-overlay --input videos/<file>.mp4 --out outputs/video_N`)

| Video | Frames | FPS (source = overlay) | Lane found | On the dashes | Latency mean / p95 | Processing speed (incl. encoding both videos, H.264 ≤ 960 px) | Outputs |
|---|---|---|---|---|---|---|---|
| `2026110811243200.mp4` → `outputs/video_1` | 893 | 25.02 | 98.5 % | 88.0 % | 8.6 / 13.3 ms | 60.4 fps | original.mp4, overlay.mp4, log.csv |
| `2026110811251900.mp4` → `outputs/video_2` | 712 | 24.96 | 97.9 % | 89.6 % | 7.6 / 12.5 ms | 53.2 fps | ✓ |
| `2026110811270800.mp4` → `outputs/video_3` | 736* | 24.81 | 98.5 % | 77.9 % | 7.9 / 12.3 ms | 55.6 fps | ✓ |
| `white_track.mp4` → `outputs/video_4` (848×478, light theme) | 818 | 25.04 | 83.6 % | 83.6 % | 3.5 / 4.9 ms | 111.3 fps | ✓ |

"On the dashes" = frames whose trace is anchored on at least two center-line dashes (white on videos 1–3, black on
video 4). In the light theme a frame only counts as found when this holds, so both columns are equal.

\* The file header says 739 frames, but only 736 can be decoded (container quirk). All 736 are processed and logged.

Checks:
* Both output videos keep the source FPS **exactly** and have the **same frame count as the CSV**: one encoded frame per
  row, with `-fps_mode passthrough` so ffmpeg never drops or duplicates one. They are H.264 (CRF 28, `yuv420p`, faststart),
  capped at 960 px wide (1920×1080 → 960×540; 848×478 and 640×360 unchanged).
  * **Size:** about 10–14× smaller than the old full-resolution `mp4v` files, and they play in browsers and GitHub's web UI.
  * **Choosing the CRF:** measured on the 1080p hand-held videos, CRF 26 gave 5.5–6.7 MB per file and CRF 28 gave 4.4–5.4 MB.
    The HUD text stays sharp at 28.
* `log.csv` has the header `time,frame,wheel,speed`. `time = frame / fps` (synchronised with the video), Wheel stays within 0…100 (50 = straight) and Speed within 0…100.
* Latency is about **3–5× below** the 40 ms frame budget at 25 fps (~8 ms mean, ~13 ms p95).
* The yellow line rides on the **white dashed center line**: on each scanline the center is the dash centroid,
  gaps between dashes use the asphalt middle shifted onto the dash line, and past the scanlines the line hops from
  dash to dash in 2D (sharp bends, roads running sideways). It is drawn as a smooth curve along the arc length and
  smoothed with an adaptive EMA (α = 0.3 when steady, up to 0.6 when the line really moves; a single-frame jump of
  more than 15 % of the width gets a quarter of the steady weight). The line is held for up to 3 lost frames and
  the smoothing resets after > 3. Display only: `offset` / `lookahead_offset` are not smoothed.
  Drawn-line motion on videos 1+2 (mean distance between consecutive lines, 1920 px wide), and how often the
  near end reverses direction (twitching):

  | Drawn line | Mean move | p95 | Near-end reversals |
  |---|---|---|---|
  | Old (asphalt middle, EMA on coefficients) | 38 px | 118 px | 22.6 % |
  | New, raw (no smoothing) | 92 px | 324 px | 45.9 % |
  | New, adaptive EMA 0.3 → 0.6 (current) | 54 px | 179 px | 23.5 % |

  The new line moves more because it follows the dashes through turns; it twitches no more than the old one.

* The green steering arrow shows an EMA (α = 0.20) of the commanded wheel, so it glides instead of twitching.

* The HUD numbers show the average of the last 5 commands and refresh every 5 frames (5×/s), so they can be
  read without pausing. "LANE LOST" still appears on the exact frame. Display only: the steering offsets and the
  commands sent to the car and written to `log.csv` are exactly per-frame.
* The ~2 % "lane lost" frames are mostly ones where the human driver pointed the car at a wall or off the mat.
  A few still show road at a sharp angle or across an intersection. In those frames the controller holds its
  last steering at crawl speed, as designed.
* These videos were driven by a human, so the logged commands show what *our* controller would have done. They cannot be scored as laps.

### Inverted track: `white_track.mp4` (`--track-theme auto|dark|light`)
This video, uploaded by the lecturer, uses an inverted mat: a white road surface, a black dashed center line and solid black
edge lines, on a dark floor, with other black track lines beyond the edges. On the frame's lower part, navy asphalt covers
47–86 % on the original videos and white < 11 %. On this one, white covers a median 68 % and navy 5 %.
`auto` votes over the first 25 frames that show a mat and then locks, so it chose **dark** (25/25) on videos 1–3 and **light** (25/25) here.
(Frames with < 15 % navy and < 45 % white do not vote; on these four videos every early frame shows ≥ 45 % navy or ≥ 74 % white, so all of them voted.)

| Section (frames) | What happens | Lane found |
|---|---|---|
| 0–215 | straight | 98.6 % |
| 216–380 | S-curve (the road runs sideways across the image) | 94.5 % |
| 381–650 | straights and gentle curves | 99.3 % |
| 651–694 | car turned away, looking across another part of the mat | 38.6 % |
| 695–765 | **car lifted by hand** (walls, ceiling, boxes) | **0.0 %** |
| 766–800 | a hand in front of the lens while the car is put back | 37.1 % |
| 801–817 | back on the mat | 100 % |

* **Hand-held section:** `overlay.mp4` shows LANE LOST with no line. In `log.csv` the controller holds its last steering at crawl
  speed, then stops: speed is 0 from frame 708 to 769.
  * **Why it is lost, not a made-up line:** white walls look like road, and dark box text looks like dashes. A light frame needs ≥ 45 % white in
  the ROI. Every driving frame has ≥ 55 %, while hand-held shots have ~30 %. Before this check, 95 % of the hand-held
  frames drew a line.
* **S-curve:** the line rides on the black dashes, also where the road runs sideways. Three light-only rules keep it off the
  thick curved edge line:
  * a dark blob cut by the image border is not trusted as a dash;
  * the line is built from scanline dashes only;
  * a frame where the scanlines lock onto fewer than 2 dashes is reported lost.
  
  This turns 5 frames (232–236) from a wrong line into a brief LANE LOST (0.2 s, steering held).
* **Known limit:** a hand right in front of the lens with the mat visible behind it (766–800) is sometimes still read as the
  lane. Its overexposed skin has the mat's low saturation (median S 22–27), so colour cannot separate it.
* **Dark mode is unchanged:** all three original `log.csv` files are byte-identical (SHA-256) to before, with `auto` and with
  `--track-theme dark`. Benchmark race metrics are identical too.

## 3. First real-car run (outputs/live, 34 s): why it left the track

* **Lane found in only 33 % of frames** (282 / 854). The rest: 249 lost frames creeping at 15 %, then 323 stopped frames.
* **The same failure, three times:**
  1. On the straight, the wheel hovered at 50–58 %, with single-frame detection glitches kicking it to 64–79 %. The D term alone added ±50 % for one glitch.
  2. The car drifted right.
  3. The controller ramped down to full left (0 %) over about 0.8 s, until the car suddenly swung left and overshot.
  4. The lane was lost, and the car kept **full lock while creeping** off the mat.
* **Steering polarity is correct.** 0x40 turns left: the image shifts right about 0.7 s later.
* **Delay ≈ 0.7 s.** The cross-correlation between the steering command and the image yaw rate peaks at a 0.7 s lag (r = 0.29).
* **Pull and non-linear steering.** At "straight" the car yaws right (≈ −73 px/s), and moderate commands barely turn it; only near full lock does it turn hard.
* **Camera and stream.** The live camera's horizon is at 55.5 % (the course videos: 48 %), and the floor around the mat is light, not dark. The stream reports 30 fps but delivers 25, so the old recording played 1.2× too fast.
* **In a simulator wrapper with this delay** (`python -m src.engine.real_car_check`), the simulator tuning goes off-track from 0.32 s of delay. The live preset (pulse throttle, stop-when-lost, glitch filter, I term) has 0 off-track events up to 0.32 s on 4 tracks.

## 4. Race day (real car), to be filled in

`python main.py live --min-throttle 0x__ --max-throttle 0x__ [--invert-steering] [--pid outputs/tuned_pid.json]`

| Attempt | min / max throttle | Laps in 60 s | Clean laps | Best lap | Off-track | Notes |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |

Recordings: `outputs/live/original.mp4`, `overlay.mp4`, `log.csv`.

## 5. Conclusions
* A **classical CV pipeline** (HSV asphalt mask + scanline tracing + perspective width model) is accurate
  and fast enough for this task. It needs no training data and no GPU, and runs in ~8 ms per 1080p frame.
* **Calibrating on real footage mattered.** The first simulator guessed a road ~3× too wide relative to the
  camera height. Measuring the real road-width/height ratio (~2.2) fixed the detector's edge estimates
  and raised the real-video detection rate from ~85 % to ~93 %.
* **Supporting a second mat colour scheme took only a new mask step.** The light theme builds the same road and dash masks
  from a white surface and black dashes, so the scanline tracer, dash chain, perspective model and PID are shared.
  The light theme needs stricter evidence (dashes and white coverage), because a white surface alone is ambiguous.
* **Dependency injection** let one short loop drive a recorded video, the simulator and the real car. Every
  stage can be tested on its own.
* **Remaining risks for race day:** fisheye distortion, motion blur at higher speed, WiFi latency, and the
  unknown throttle-byte → speed curve. Mitigations: `--min-throttle` (default 0x90) maps every Speed > 0 % above the motor's
  deadzone so curves do not stall, and `--max-throttle` (default 0xA8) caps the top speed; both are tuned step by step
  (hex bytes 0x80–0xFF with min ≤ max; lower values, which mean reverse, are refused); `--invert-steering` if needed;
  the lost-lane stop, the stop-on-exit and the 0.5 s dead-man switch (frozen stream) are always active.
