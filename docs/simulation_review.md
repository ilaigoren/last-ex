# Simulation review: FPV RC-car simulators and our choice

Items 3 and 4 of the assignment. We needed a simulator that shows what a camera on a 5 cm high toy car sees, runs on any student's
laptop, and lets our own code drive.

## 1. Related simulators (short review)

| Simulator | What it is | Strengths | Why we did not use it here |
|---|---|---|---|
| **[Donkey Car simulator](https://github.com/tawnkramer/gym-donkeycar)** (`gym-donkeycar`) | Unity-based simulator for DIY 1:16 RC cars, with a Gym-style Python API that streams camera frames | Very close to our use case (small camera car, lane following); popular for behaviour cloning and RL | Needs a separate Unity binary (download, GPU, sockets), and its tracks and camera do not look like our play-mat |
| **[AWS DeepRacer](https://aws.amazon.com/deepracer/)** | 1:18 car with a ROS/Gazebo simulator, trained with RL in the AWS cloud | End-to-end RL pipeline, large community | Cloud account and cost; the RL training loop is too heavy for a KISS course project |
| **[Duckietown](https://github.com/duckietown/gym-duckietown)** (`gym-duckietown`) | Python/OpenGL simulator of small robots following lanes on a mat-like city | Lane following on a "toy" road, domain randomisation | Different geometry and colours (yellow/white tape on black). Adapting it would cost more than writing our own |
| **[CARLA](https://carla.org)** | Unreal Engine full-size urban driving simulator | Photorealistic, sensors, traffic | Full-size cars, a heavy GPU requirement, very far from a 5 cm-high toy camera |
| **[AirSim](https://github.com/microsoft/AirSim)** | Unreal-based car/drone simulator by Microsoft | Realistic physics and camera | No longer actively developed by Microsoft; heavy install |
| **[F1TENTH gym](https://github.com/f1tenth/f1tenth_gym)** | Lightweight 2D simulator for 1:10 racing cars | Fast, simple physics, good for control research | Simulates a LiDAR rather than a camera, so it cannot test vision |

How they compare on what this project needs:

| | Camera view from the car | Toy-size mat | No graphics card or cloud | Easy to change the track |
|---|---|---|---|---|
| Donkey Car | ✅ | partly | ❌ | ❌ |
| AWS DeepRacer | ✅ | partly | ❌ | partly |
| Duckietown | ✅ | partly | partly | ✅ |
| CARLA, AirSim | ✅ | ❌ | ❌ | ❌ |
| F1TENTH gym | ❌ (LiDAR) | ❌ | ✅ | ✅ |
| **Ours** | ✅ | ✅ | ✅ | ✅ |

**Takeaway:** the related simulators are either heavy (game engines, GPUs, cloud) or simulate the
wrong sensor or world. For a "need-to-work", KISS project we only need a camera view of a *flat* mat
plus simple car physics. That fits in about 200 lines of NumPy/OpenCV.

## 2. Our simulator ([src/simulation/fpv_simulator.py](../src/simulation/fpv_simulator.py))

* **Physics:** kinematic bicycle model (wheelbase 5 cm, ±30° steering) with first-order lag on speed and
  steering, which stands in for motor inertia and servo delay. `Speed 100 % = 0.8 m/s`.
* **Camera rendering by ground projection:** each pixel below the horizon is a ray that hits the flat mat.
  The hit points (in car coordinates) are computed **once**. Each frame we rotate/translate them to the
  car pose and sample a top-down picture of the track with a single `cv2.remap`. This gives a correct
  perspective with no 3D engine, at ~10 ms per 640×360 frame.
* **Race bookkeeping:** progress along the center line (laps cannot be faked by driving backwards),
  lap times, clean laps, and off-track events/time.
* **Tracks:** `board` ([our own track](#our-own-track)), `oval`, `stadium`, `bean`, `playmat` (the real mat's layout, with left and right 22 cm hairpins
  and red/white kerbs), `random:<seed>` (smooth random loops whose tightest curve is still drivable), or any JSON polyline.
* **Robustness options:** sensor noise, brightness jitter and glare blobs (`--noise 1`).

## 3. Calibration to the real course videos

All numbers below were measured programmatically on `videos/*.mp4` (OpenCV scripts, every 10th frame):

| Property | Real videos | Simulator / detector setting |
|---|---|---|
| Resolution / aspect | 1920×1080, 16:9 | 640×360, 16:9 (the detector rescales everything to 320 px wide) |
| Frame rate | 24.8–25.0 fps | 25 fps |
| Road colour (HSV, OpenCV scale) | H 104–123, S 40–140, V 33–105 (5th–95th percentile) | Road drawn at HSV (113, 80, 58) with fabric-like speckle; detector range H 95–135, S 25–190, V 10–120 |
| Markings | White (S < 60, V > 170): dashed center line + edge lines | White dashed center line (3 cm dashes) and edge lines |
| Surroundings | Sand-yellow and green mat areas, red/white kerbs, wooden floor, cream walls | Sand background with green blobs, wood-coloured floor beyond the mat, cream wall; red/white kerbs on `playmat`'s sharp curves |
| Where the road starts | Asphalt appears ~53 % down the frame and covers > 70 % of the bottom rows | Horizon at 48 %, detector ROI from 55 % down |
| Road width vs. camera height | Width at depth *d* px below the horizon ≈ 2.2·*d*, so road width / camera height ≈ 2.2 | Road 11 cm, camera 5 cm (the 1:64 car in [fpv_car_toy.jpg](../reference/my-car-control-master/assets/fpv_car_toy.jpg)) |
| Lens | Wide-angle (strong perspective, slight fisheye) | 110° horizontal FOV pinhole (no fisheye distortion) |

The detector learns the road-width factor online, so small mismatches correct themselves.

### Side by side

![Two frames of the real camera next to matching views of our simulator](media/sim_vs_real.jpg)

*Left: the real car's camera (top: `2026110811243200.mp4`, frame 396; bottom: `2026110811270800.mp4`, frame 120). Right: our
simulator on `playmat`, with the car placed so that the detected center line runs the same way.*

- **What matches:** the horizon, the perspective, the navy road, the white dashes and the red/white kerbs. This is what the lane
  detector works with.
- **What does not:** the real mat has neighbouring roads, blur, uneven light and a slightly curved picture
  ([section 4](#4-known-gaps-sim-to-real)).

### Our own track

![Our real white board from above, next to the simulator's board track](media/board_real_vs_sim.jpg)

*Left: the 100 × 70 cm board, stitched from 71 frames of the phone video with the car removed (its left edge is just outside the
video). Right: `python main.py simulate --track board`.*

- **Measured:** every bend is an arc with a 13.4 cm radius, the border lines are 16.2 cm apart, one lap is 2.69 m. The car drives it
  counter-clockwise, as in the race.
- **Result:** in a 60 s race it drives 12 clean laps, with a clean camera and with `--noise 1`. On the website it is clean in all
  seven colours.
- **Limit:** if the car's camera is also shown the white board, the car is clean up to a top speed of `0xE0` but leaves the road at
  full speed. There the simulated car does 0.8 m/s; the real car's best lap (8.5 s) is about 0.3 m/s.

## 4. Known gaps (sim-to-real)
* No fisheye distortion, motion blur, video compression artefacts or WiFi latency spikes.
* A flat, perfectly lit mat. The real mat has folds, glare and many side roads and intersections.
* Car dynamics are kinematic (no wheel slip) and the throttle-byte → speed mapping is a guess.

These are why the real videos are part of the verification (see [results_summary.md](results_summary.md)) and why
live mode has a tunable throttle range (`--min-throttle` / `--max-throttle`).

After the first real runs we measured the missing effects (reaction delay, steering that pulls to one side, a motor that stalls
under load) and added them around the simulator: `python -m src.engine.real_car_check` races a controller with them switched on.
The two pink courses are not simulated. On `board` the layout is ours, but the simulated car turns tighter than the real one, whose
turning circle can be wider than the corners. So the real car was tuned on
recordings of the real car ([how](testing_and_benchmark.md#12-on-the-real-car-record-replay-fix-drive-again)).

How the control loop drives this simulator: [control_loop.md](control_loop.md).
