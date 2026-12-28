# Results summary: simulator, offline videos and the first real runs

This is the detailed engineering log. The final race results of the real car are in [framework_results.md](framework_results.md).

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
| `white_track.mp4` → `outputs/video_4` (848×478, light theme) | 818 | 25.04 | 88.9 % | – | 8.5 / 13.1 ms | – | ✓ |

"On the dashes" = frames whose trace is anchored on at least two center-line dashes (white on videos 1–3, black on
video 4). Video 4 was measured again with the final detector, which follows the two borders as well as the dashes, so this column no
longer applies to it.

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
| 0–215 | straight | 100 % |
| 216–380 | S-curve (the road runs sideways across the image) | 100 % |
| 381–650 | straights and gentle curves | 100 % |
| 651–694 | car turned away, looking across another part of the mat | 95.5 % |
| 695–765 | **car lifted by hand** (walls, ceiling, boxes) | **0.0 %** |
| 766–800 | a hand in front of the lens while the car is put back | 48.6 % |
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
* **In a simulator wrapper with this delay** (`python -m src.engine.real_car_check`), the simulator tuning goes off-track from 0.32 s of delay. The first live preset (pulse throttle, stop-when-lost, glitch filter, I term) had 0 off-track events up to 0.32 s on 4 tracks; section 4 explains why it was replaced.

## 4. Second real-car run (outputs/live, 93 s): straights fine, curves lost or stuck

Stream healthy: 24.9 fps, frame age median 1 ms, buffer lag median 38 ms. The problems were vision and throttle.
* **Lane found in 56 % of frames.** Reasons (replay of the same detector): fewer than 2 dash rows (526 frames), exactly 2
  (367), white below 45 % of the ROI (102). Two root causes:
  * the lane width was **learned from the white run**, which on a mat is the whole mat plus a light floor: 2.2 → 5.6 during the
    run, so dash sizes, margins and hops were set for a lane twice as wide. The left hairpin at the end was found in 1 % of its
    frames and the car stood still for 13 s;
  * the floor next to the mat is **light grey** and passes the absolute "white" range, so pieces of the mat border looked like
    dashes on road. The old settings also "saw" a lane on the ceiling and on the mat border.
* **Throttle pulsed and stalled.** 0x80 was sent in 1627 of 2310 frames, 621 of them with the lane found. 198 on/off switches.
  In the 13 s long right curve (100 % found, steering ~0xA9) the throttle was on 44 % of the time at 0x94, and the image barely
  moved (1.9 px/frame on, vs 4–6 on straights).
* **Curve losses** happened as the car understeered to the outer mat edge at 74–98 % wheel and then stopped.

**Fixes** (live only; the simulator, the benchmark and `video_1`–`4` are byte-identical):
* `LIVE_CAMERA`: fixed lane width 2.4 (measured from the edge lines), road pixels ≥ 75 % of the ROI's mat brightness, and stretched
  blobs need mat on both sides across them;
* `live_pid_config`: continuous throttle (no pulses), progressive steering, 0.4 s dropout bridging at a crawl;
* `--steer-throttle-boost` (default +4 bytes at full lock) and `--steer-deadzone` (default 0).

**Offline replay of that run** (`outputs/live/original.mp4`, same frames and timing, open loop):

| | before | after |
|---|---|---|
| lane found, all frames | 56.9 % | 65.9 % |
| lane found, curve frames (\|wheel − 50\| ≥ 20 in the run) | 44.9 % | 61.9 % |
| left hairpin (last 12 s) found | 1 % | 100 % |
| frames at 0x80 while on the track | 830 | 33 |
| stop-starts while on the track | 108 | 8 |
| curve frames with throttle on | 34.9 % | 98.1 % |
| long right curve: throttle | 0x94, 44 % duty, 60 switches | 0x93–0x96 continuous, 0 switches |

With the simulator wrapped in 0.2–0.36 s of delay, pull and deadband, the new preset covers ~2× the distance of the pulse preset.
It has 0 off-track events, except on the playmat at 0.36 s (3) and on the stadium (1).

## 5. Third real-car run (outputs/live, 84 s): tracks better, but no slower in curves

2104 frames, with the section 4 fixes and `--min-throttle 0x94`. Stream healthy: 25 fps, frame age median 1 ms, buffer lag
median 38 ms. Lane found in 52 % of frames; the car was lifted and put back by hand several times.
* **The car never slowed for a curve.** The controller lowered Speed from 18 % to 8.5 % in curves, but in `[0x94, 0xA8]`
  that is still `0x96`–`0x98`, and the +4 steering boost made full lock `0x99`–`0x9A`. So curves got **more** throttle
  than straights (`0x98`).
* **No earlier warning in the image.** In the 6 curve approaches the far point and the near point jumped on the same frame
  (0–0.08 s apart). A higher ROI (`roi_top` 0.58 / 0.57 instead of 0.60) saw no curve earlier and found fewer frames
  (49 % / 47 % instead of 51 %), so the ROI stays at 0.60.
* **The curve signal is clean.** max(\|far\|, \|far − near\|) is below 0.19 on 75 % of straight frames and above 0.68 on
  75 % of curve frames.

**Fixes** (live only; the simulator is unchanged: `video_1`–`4` `log.csv` byte-identical, benchmark identical apart from latency):
* Speed spans the **whole throttle range**: 100 % = `--max-throttle` on a straight, ~0 % = `--min-throttle` in a sharp
  curve. New defaults `0x94`..`0x98` and steering boost +2.
* **Slow for the curve ahead**: the curve signal (median of 3 frames) lowers the speed from 0.25 and fully at 0.6.
* **Entry coast**: from at least 0.3 s at ≥ 70 % speed into a sharp curve, 0.2 s at `0x80` once, then continuous
  throttle through the curve. It re-arms only after another fast stretch.
* Back to full speed at most 150 %/s. Steering re-tuned for the real bytes (kp 52, ki 29, kd 25, far weight 0.63).
* `--gui` cockpit: drive by hand, switch AUTO on and off, change the throttle range while driving.

**Offline replay of that run** (`outputs/live/original.mp4`, same detections and timing, open loop). The `before` replay
sends the same bytes as the car got in 99.7 % of frames:

| | before | after |
|---|---|---|
| throttle in curves (\|wheel − 50\| ≥ 35), median | 0x99 | 0x96 |
| throttle on straights, median | 0x98 | 0x97 |
| mean throttle byte, first 0.2 s of the 6 curves (coasts included) | 152.0 (`0x98`) | 148.2 |
| mean throttle byte, 0.2–0.6 s into the curves (coasts included) | 151.7 | 148.2 |
| throttle drop after a sharp curve appears | none (stays `0x97`–`0x99`) | 0–40 ms (`0x98` → `0x94`, or the coast) |
| entry coasts (`0x80` with the lane seen) | 0 | 2, both on entering a curve (0.12 s, 0.2 s) |

The two gentle curves (far signal ≤ 0.5 for one frame) keep `0x97`–`0x98`. Lane detection is unchanged: same detector,
same ROI, same frames found.

**Simulator with the real bytes** (`real_car_check`, throttle byte → speed with the motor deadzone; 12 cases on
oval, playmat, bean and stadium with 0–0.36 s of delay, 25 s each):

| preset | distance | off-track events |
|---|---|---|
| third run (Speed 8.5–20 % in `[0x94, 0xA8]`, boost +4) | 82 m | 81 |
| new (`[0x94, 0x98]`, boost +2) | 87 m | 10 (6 of them at 0.36 s delay, 3 on the playmat with no delay) |

## 6. Fourth real-car run (outputs/live, 159 s): cornering got worse

3963 frames with the round-4 preset (`[0x94, 0x98]`, boost +2, 0.2 s entry coast, far weight 0.63) and `--gui`
(AUTO 1982 frames, MANUAL 1949, E-STOP 32). Stream healthy: 24.9 fps, frame age median 1.2 ms. The GUI did not slow
the loop: the frame-interval pattern (33/33/33/33/67 ms, the camera's 30 → 25 fps) is the same in AUTO and MANUAL and
identical to the third run.

**What went wrong (diagnostics.csv + replays):**
* **Weak steering when the car ran wide.** At 72.9 s the car was off-center by −0.69 while the far point said +0.20.
  With far weight 0.63 the error shrank to −0.1 and the wheel went back to 52 %; the lane was lost 0.25 s later and the
  car stopped. Over the AUTO frames, the median wheel toward the lane at \|error\| ≥ 0.5 was 11.9 % (third run: 34 %);
  full lock was reached on 0 % of frames (third run: 2.2 %).
* **Too little throttle under steering load.** The third run's video shows the load: near full lock, `0x99` moved the
  car about a third as fast as `0x98` on a straight. The round-4 preset sent `0x94`–`0x96` at full lock and coasted at
  `0x80` into curves, so the car crawled or stalled exactly where it had to turn. At `0x8E` (set by hand later) the car
  barely moved, the steering produced no yaw and the I term saturated (−0.13 mean offset on straight frames, 52 % of
  them below −0.12; third run: −0.02).
* Not the cause: lane detection (the same detector found the same frames; the light theme finds 36 % of this run,
  most of the misses are frames off the mat) and the GUI loop timing.

**Fix** (live only; simulator unchanged: `video_1`–`4` `log.csv` byte-identical, benchmark 10/10, identical apart from
latency): kp 58 and near/far weights 0.5/0.5 (the third run's steering strength, the fourth run's damping), no
entry coast, sharp-curve throttle floor at 25 % (`0x95`), steering boost back to +4 (full lock `0x99`).

**Simulator with the steering load** (`real_car_check(..., steering_load=9)`: at full lock the motor needs 9 more
bytes; 16 cases on oval, playmat, bean and stadium at 0.16–0.36 s of delay, 25 s each):

| preset | distance | off-track | stalled (driving frames) |
|---|---|---|---|
| third run (`[0x94, 0xA8]` 8.5–20 %, boost +4) | 107.2 m | 19 | 0 % |
| round 4 (last commit) | 97.7 m | 4 | 5.9 % |
| **fix** | **112.0 m** | **3** | **0 %** |

All three have 0 off-track events at ≤ 0.2 s of delay. Boost +6 went 1.6 % farther but left the track much more
often when the real load is lower than modelled (68 vs 29 events at load 5), so +4 stays.

**Offline replay of the fourth run** (`main.py live --url outputs/live/original.mp4 --track-theme light --dry-run`,
open loop, same frames):

| | third-run preset | round 4 | fix |
|---|---|---|---|
| wheel toward the lane at \|error\| ≥ 0.4, median | 15.5 % | 13.1 % | 14.2 % |
| throttle at full lock, median | `0x9A` | `0x96` | `0x98` |
| throttle range with the lane seen | `0x96`–`0x9A` | `0x94`–`0x98` | `0x95`–`0x99` |
| `0x80` with the lane seen (after starting) | 26 | 43 (coasts) | 26 |
| mean throttle change per frame | 0.21 | 0.23 | 0.26 bytes |

At the 72.9 s failure (72.86–73.13 s) the fix steers about 20 % harder than round 4 (wheel 27.9 vs 31.8 % at 72.93 s,
48.6 vs 52.5 % at 73.0 s) and sends `0x95`–`0x99` instead of `0x94`–`0x96`. An open-loop replay cannot show where the
car would have gone instead.

**Latency** (a local H.264 stream with time-coded frames, 1280×720, 25 fps, libx264 zerolatency → decoder → loop;
includes the sender's encoding):

| decoder | glass-to-loop, median (p90) |
|---|---|
| OpenCV, default (frame threading, 14 threads) | 615 ms (618) |
| OpenCV, 1 decoder thread (new fallback) | 102 ms (106) |
| ffmpeg pipe (new default), over RTP | 100 ms (104) |

The PC's own share (frame arrived → UDP packet out) replayed at real speed: 8.5 ms median, 15 ms p95 (vision 7.1 /
13.4 ms, control 0.03 ms, UDP 0.04 ms, frame waiting for the loop 1.3 ms). Rendering, recording and the GUI (1.9 ms
median, up to 7–10 ms) now run off the control thread. A changed command leaves at once; unchanged commands are only
repeated by the 20 Hz heartbeat (≤ 20 packets/s instead of ~45).

## 7. Final races (28 December 2026)

`python main.py live --gui --steer-center-byte 0x75 --steer-left-byte 0x2A --pid hold.json` plus:

| Track | Theme and throttle | Full laps in 60 s | Best lap | Notes |
|---|---|---|---|---|
| White board | `--track-theme light --max-throttle 0x95` | 6 | 8.5 s | In the lane for the whole video |
| Easy pink course | `--track-theme pink --max-throttle 0x95` | 4 | 10.8 s | Ran wide on lap 5 |
| Hard pink course | `--track-theme pink --min-throttle 0x92 --max-throttle 0x93` | 3 | 17.0 s | Left the lane on lap 4, after 66 s |

Videos, analysis and the full list of recordings: [framework_results.md](framework_results.md).

## 8. Conclusions from the simulator and the offline videos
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
* **The risks we expected for race day** were fisheye distortion, motion blur, WiFi delay and the unknown relation between throttle
  byte and speed. Delay and the car's turning circle turned out to matter most; see the
  [final conclusions](framework_results.md#7-conclusions).
