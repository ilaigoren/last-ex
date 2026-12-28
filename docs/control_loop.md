# The control loop

How the framework turns a video into driving commands, first in the simulator and then on the real car (item 5 of the assignment).

## 1. The loop

```mermaid
flowchart LR
    S["Video source<br/>simulator · file · car"] -->|frame| D["Lane detector"]
    D -->|"near offset, far offset,<br/>turn ahead, confidence"| C["Controller"]
    C -->|"Wheel 0–100 %<br/>Speed 0–100 %"| A["Actuator<br/>simulated car · real car"]
    A -.->|"the car moves,<br/>so the next frame changes"| S
```

The dotted arrow is what makes it a *control loop*: each command changes what the camera sees next, and the next command
corrects whatever went wrong. The whole loop is [one short class](../src/engine/autonomous_loop.py):

```python
while (packet := source.read_frame()) is not None:
    detection = detector.detect(packet.image)              # where is the lane?
    command   = controller.compute_controls(detection, dt) # how to steer, how fast?
    actuator.send_command(command)                         # simulated or real car
    logger.log(packet, command, overlay)                   # original + overlay + CSV
```

The loop always ends by stopping the car, also after an error or Ctrl+C.

## 2. What each step does

**Detect.** The detector looks at the road part of the picture and reports how far the lane center is from the middle of the
image, close to the car (*near*) and further ahead (*far*). Both run from −1 (left edge) to +1 (right edge). If it is not sure,
it says "lost" and does not guess.

**Steer.** The controller mixes both offsets into one error and applies a PID formula:

```
error = near_weight · near + far_weight · far
wheel = kp · error  +  ki · (sum of past errors)  +  kd · (change of the error)
```

| Term | What it does for the car |
|---|---|
| `kp` | Steers toward the lane; more error, more steering |
| `ki` | Removes a constant pull to one side (used on the real car only) |
| `kd` | Damps the movement, so the car does not swing from side to side |
| far offset | Starts the turn before the car is in the curve |

The wheel is limited to full lock and to a maximum speed of change. Wheel 50 % is straight, 0 % full left, 100 % full right.

**Set the speed.** Full speed on a straight, slower the harder the car steers. There is no reverse: a negative speed cannot be
expressed.

**When the lane is lost.** Keep the last steering at crawling speed, because the lane usually left the picture on the side the
car was turning to. If it is still lost after 0.6 s (0.4 s on the real car), stop.

## 3. Driving in the simulation

```bash
python main.py simulate --track playmat --display      # watch it drive
python main.py benchmark                               # 10 races of 60 s
```

The [simulator](simulation_review.md) draws what the car's camera would see, 25 times a second. The loop treats it like any other
video, and the actuator moves the simulated car. Result: all 10 races are finished with 0 off-track events, at 4 to 9 laps per
minute depending on the track ([results](results_summary.md#1-simulator-benchmark-60-s-races-python-mainpy-benchmark)).

**The input really is only the video.** We recorded a simulated race and then ran the framework on that recording, with no
simulator behind it:

| Simulation video | Frames | Average difference in Wheel | Correlation with the live race |
|---|---|---|---|
| `playmat` (left and right hairpins) | 650 | 0.4 % | 0.998 |
| `oval` | 650 | 0.4 % | 0.989 |

The commands are the same apart from tiny changes caused by video compression. To repeat it:

```bash
python main.py simulate --track playmat --duration 26 --fast --out outputs/sim_check
python main.py video-overlay --input outputs/sim_check/original.mp4 --track-theme dark --out outputs/sim_check_replay
```

## 4. From the simulated to the real car

The loop and its interfaces stay the same. The real car needs extra care, because it is less ideal than the simulated one:

| The real car… | …so the controller |
|---|---|
| reacts a few tenths of a second late | uses softer gains and slows down for the curve *ahead* |
| cannot turn as tightly as the corners of the board tracks | holds full lock once a corner is confirmed, until the lane ahead is straight again (*corner lock*) |
| does not steer straight at `0x80` | is trimmed with `--steer-center-byte 0x75 --steer-left-byte 0x2A` |
| stalls when the wheels are turned | adds up to 4 throttle bytes with the steering |
| sometimes loses one video frame | ignores single-frame jumps and bridges gaps of up to 0.4 s |
| can lose its WiFi link | is stopped by a dead-man switch after 0.5 s without a new command |

Each track colour has its own preset, chosen with `--track-theme`. The settings are in `live_pid_config()` in
[pid_controller.py](../src/control/pid_controller.py) and in the presets of [main.py](../main.py), each with the
measurement that led to it. How they were found is described in
[testing and tuning](testing_and_benchmark.md#1-training-how-the-parameters-are-found).
