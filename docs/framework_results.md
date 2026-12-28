# Framework results: races, recorded demo and conclusions

This report covers items 9, 10 and 11 of the assignment: the races, the recorded demo, and what we conclude from them.
Every number comes from a file in this repository, and [section 8](#8-reproduce-every-number) lists the command that
produces it.

## 1. Results in one table

The real car, driving itself, on 28 December 2026:

| Track | Full laps in 60 s | Pace | Best lap | Lane found | Throttle range | Did it stay in the lane? |
|---|---|---|---|---|---|---|
| **White board** | **6** (the 7th ends at 62 s) | 6.7 laps/min | 8.5 s | 99.6 % | `0x94–0x95` | Yes, for the whole video |
| **Easy pink course** | **4** | 5.5 laps/min | 10.8 s | 99.1 % | `0x94–0x95` | Touched the outer line at one corner, and ran wide there on lap 5 |
| **Hard pink course** | **3** | 3.3 laps/min | 17.0 s | 97.7 % | `0x92–0x93` | Clipped one inner corner on lap 1, and left the lane on lap 4, after 66 s |

The course asks for one full lap in under 60 s. The slowest full lap on any of the three tracks took 18.4 s.

*Pace* is 60 s divided by the average lap time. *Lane found* is the share of self-driven frames in the video in which the
detector saw the lane.

## 2. The three demo runs

Each video shows the same moment twice: a phone filming from above on the left, and what the car sees on the right, with our
overlay (yellow = lane center, blue and green = lane borders, green arrow = steering). The videos have no sound. Click a
preview to play the full video.

All three runs used the same steering settings: `--steer-center-byte 0x75 --steer-left-byte 0x2A --pid hold.json`, with
`setup_bias = 0`. The first two match the bytes to this particular car, whose wheels point straight at `0x75` instead of
`0x80`. `hold.json` keeps a confirmed turn going for 0.2 s when the corner drops out of view. `setup_bias = 0` means the car
aims at the center line on straights and does not swing out before a corner.

### 2.1 White board

[![One lap on the white board](media/white_track_preview.webp)](media/white_track_side_by_side.mp4)

```bash
python main.py live --track-theme light --gui --max-throttle 0x95 --steer-center-byte 0x75 --steer-left-byte 0x2A --pid hold.json
```

| Lap | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Time (s) | 8.86 | 8.54 | 9.07 | 8.91 | 9.17 | 9.14 | 8.67 |

This is the run we demonstrated **in class**, and our best one. The lap times differ by only 0.6 s, so the car repeats nearly the same line every time. The curves of this
board are long arcs rather than tight corners, which leaves the car room to turn. It stayed between the borders for the whole
video, and we stopped the run by hand.

Recording: [outputs/runs/2026-12-28_18-55-34_light_0x95](../outputs/runs/2026-12-28_18-55-34_light_0x95)

### 2.2 Easy pink course

[![One lap on the easy pink course](media/track1_easy_pink_preview.webp)](media/track1_easy_pink_side_by_side.mp4)

```bash
python main.py live --track-theme pink --gui --max-throttle 0x95 --steer-center-byte 0x75 --steer-left-byte 0x2A --pid hold.json
```

| Lap | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Time (s) | 11.05 | 10.75 | 10.98 | 11.18 | not finished |

The weak spot is the top-right corner. The car touched the outer line there on laps 1 and 2 (10 s and 20 s into the video) and
took it cleanly on laps 3 and 4. On lap 5 it ran wide at the same corner, 53 s in, and came to rest against a cabinet that
stands right beside the sheet. We picked it up by hand.

The car was still trying to steer back when it was stuck, because it could still see the lane. A stuck car is a case the
framework does not detect (see [section 7](#7-conclusions)).

Recording: [outputs/runs/2026-12-28_17-31-54_pink_0x95](../outputs/runs/2026-12-28_17-31-54_pink_0x95)

### 2.3 Hard pink course

[![One lap on the hard pink course](media/track2_hard_pink_preview.webp)](media/track2_hard_pink_side_by_side.mp4)

```bash
python main.py live --track-theme pink --gui --min-throttle 0x92 --max-throttle 0x93 --steer-center-byte 0x75 --steer-left-byte 0x2A --pid hold.json
```

| Lap | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Time (s) | 16.96 | 18.39 | 18.39 | not finished |

This course has two 180° hairpins joined by an S-bend, and every corner is tighter than the car's smallest turning circle. The
car therefore has to enter each corner at the right spot and hold full lock. Full lock takes up 54 % of the run.

- **Lap 1** is the fastest because the car cut across the tip of the lower inner island, about 6 s in.
- **Laps 2 and 3** followed the lane, with the wheels touching the outer line in places.
- **Lap 4** ended at the S-bend after 66 s, past the one-minute mark. The car turned in too wide, crossed the border beside the
  stop sign and lost sight of the lane. The failsafe then stopped the motor by itself.

We drove this course slower on purpose. At `0x95` the car ran wide in the hairpins; at `0x92–0x93` it had time to turn.

Recording: [outputs/runs/2026-12-28_17-29-04_pink_0x95](../outputs/runs/2026-12-28_17-29-04_pink_0x95). The folder name says
`0x95` because the run was started with that value and slowed down with the cockpit's slider before the car set off. The logged bytes show
the range really used, and the command above starts with it directly.

## 3. The lines the car drove

![Path of the car on the three tracks](media/driven_paths.jpg)

*The car's path in the three videos, from blue (start) to red (end). Left: hard pink, middle: easy pink, right: white. Small
spikes are tracking noise.*

- **Straights:** the car stays on or right beside the dashed center line on all three tracks.
- **Corners:** the lines spread out. The spread is largest at the hairpins of the hard course and at the top-right corner of
  the easy one, which are the two places where a run ended.
- **The two failures** are visible as the red lines leaving the lane.

## 4. Throttle: what we set and what the car received

The two throttle flags set the range for driving straight. In corners the software adds up to 4 bytes, because turned wheels
rub and the motor would stall. On the pink tracks it takes 3 of those bytes off again, so the car slows down for tight corners.

| Track | Range we set | Sent on straights | Most common byte | Highest byte |
|---|---|---|---|---|
| Hard pink | `0x92–0x93` | `0x92–0x93` | `0x93` (77 % of the time) | `0x96` |
| Easy pink | `0x94–0x95` | `0x94–0x95` | `0x95` (69 %) | `0x98` |
| White | `0x94–0x95` | `0x94–0x95` | `0x98` (56 %, full-lock corners) | `0x98` |

`0x80` means stop. One byte makes a real difference at this end of the range: the car barely moves below about `0x90`.

## 5. Real-time performance

At 25 frames per second there are 40 ms to handle each frame.

| Run | Finding the lane, median / 95th percentile | Frame received to command sent, 95th percentile |
|---|---|---|
| White | 3.8 / 6.2 ms | 7.7 ms |
| Easy pink | 3.7 / 5.4 ms | 7.3 ms |
| Hard pink | 3.8 / 5.9 ms | 7.7 ms |

The computer uses less than a fifth of the time it has. The rest of the delay between seeing and acting comes from the camera,
the WiFi link and the car itself, and it is the main thing the controller has to cope with.

## 6. Every race is recorded

The assignment asks for the original video, the overlay video and a CSV of commands at the original frame rate. Every run of
the real car writes them automatically to its own folder in [outputs/runs/](../outputs/runs):

| File | Contents |
|---|---|
| `original.mp4` | The video as received from the car |
| `overlay.mp4` | The same frames with the lane center, borders, Wheel %, Speed % and exact bytes |
| `log.csv` | `time,frame,wheel,speed`, one row per video frame |
| `diagnostics.csv` | What the detector saw, the bytes sent and all timings, per frame |
| `run_meta.json` | The exact command, settings, code version and a summary |
| `phone_1.mp4` | A top-down phone video, for the 13 runs we filmed |

**The archive holds 80 runs and 116,175 frames.** In all 80, both videos and the CSV have exactly the same number of frames, so
row *n* of the CSV always belongs to frame *n* of both videos. The full list, one row per run, is in
[real_runs.csv](../outputs/benchmark/real_runs.csv).

| Day | Runs | Self-driving time | Lane found (median run) | What we worked on |
|---|---|---|---|---|
| 15 Dec | 15 | 19 min | 86.3 % | First laps on the pink sheet; full-lock corner logic |
| 23 Dec | 15 | 16 min | 88.1 % | Leaving a corner cleanly; steering balance |
| 27 Dec | 7 | 5 min | 98.7 % | Lane position before corners; throttle comparison |
| 28 Dec | 43 | 26 min | 86.7 % | Hairpins, the white board, final throttle, demo runs |

The archive includes the failed runs. A run also counts as "lane not found" while somebody carries the car back to the start,
so these percentages are lower than in the demo videos.

### The recorded demo

**The demo in class** is the [white board run](#21-white-board) of 28 December 2026: 7 laps in a row without leaving the lane, 6 of them
within one minute ([video](media/white_track_side_by_side.mp4)). The two pink runs in [section 2](#2-the-three-demo-runs) show the harder
courses. To repeat any of them live, use the
[Web Control Center](../README.md#-web-control-center):

1. Turn on the car and join its WiFi. Start the website with `python main.py dashboard --open`.
2. In **Real Car**, open *Check without driving*, lift the wheels and run the self-test to check steering and motor.
3. Put the car on the track, pointing along the lane. Choose the track colour and set the top and lowest speed to the throttle
   range in [section 1](#1-results-in-one-table).
4. Press **Connect to the car**. The car stands still. Press **Automatic**: from here nobody touches the controls. **Space** is
   the emergency stop.
   This also works from a phone: start the website with `--phone` and scan the code under **Use a phone**
   ([how](../README.md#-from-your-phone)).
5. Press **End session**, then open the recording in **Runs** to replay it next to its measurements.

**From the terminal instead:** run `python main.py live --test-hardware`, then the command for the track from
[section 2](#2-the-three-demo-runs). A window opens with the car stopped; click **AUTO**.

## 7. Conclusions

**The framework.** One short loop reads a camera frame, finds the lane with classical computer vision, computes steering and speed with a
PID controller, and sends them to the car over WiFi. The same loop drives a recorded video, our simulator and the real car,
because each of those is a plug-in part. It needs no training data and no graphics card.

**What worked**

- The car drives itself on all three tracks and beats the one-lap requirement on each, by a factor of three or more.
- On the white board it held the lane for seven laps in a row.
- Finding the lane is not the bottleneck: it works in 98–99.6 % of the frames of the demo runs, in under 7 ms.
- Recording everything paid off. Nearly every improvement began with a recorded failure that we replayed frame by frame, fixed,
  and turned into a test.

**What limits it**

- **Turning circle.** On the hard course the car cannot follow the center line through the corners even at full lock. A small
  error on entry becomes a missed corner.
- **Delay.** The car reacts a few tenths of a second after it sees something, so it must decide to turn before it is in the corner.
  That is why slower was better on the hard course.
- **Repeatability.** The two pink runs ended with the car outside the lane, after 53 s and 66 s. On these tracks the car is
  fast enough, but not yet reliable enough for an unlimited number of laps.
- **A stuck car is not noticed.** The failsafe stops the car when the lane disappears or the video freezes. It does not react
  when the car is blocked but can still see the lane.

**What we would do next**

1. Stop the car when the picture has not changed for a second while the motor is on.
2. Slow down further before the hairpins only, and drive the straights at the higher throttle.
3. Film every run from above, so that laps and lane-keeping are measured for the whole archive.

## 8. Reproduce every number

```bash
python -m src.engine.lap_counter       # laps, lap times and driven paths from the three videos (1-2 min)
python -m src.engine.real_benchmark    # one row per archived run, and the frame-count check (about 1 min)
python main.py benchmark               # the simulator races
python main.py dashboard --open        # browse all runs
```

The lap counter uses only the phone picture, never the car's own data. It lines up every frame with the first one, finds the
yellow car, and counts a lap each time the car passes the middle of the long outer straight after having been on the other side
of the track.

The demo videos are our original side-by-side recordings, converted to H.264 so that browsers can play them. Size, frame rate and
number of frames are unchanged.

More detail: [simulator races and offline videos](results_summary.md) · [testing and tuning](testing_and_benchmark.md) ·
[control loop](control_loop.md) · [requirements](SRS.md)
