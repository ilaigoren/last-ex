"""A lightweight FPV RC-car simulator.

* Physics: kinematic "bicycle" model (good enough for a small, slow RC car).
* Camera: a pinhole camera a few cm above the mat, slightly tilted down,
  wide field of view - matched to the real course footage (16:9, ~25 fps,
  road starting ~half-way down the frame).
* Rendering: every image pixel below the horizon is a ray that hits the flat
  ground. We precompute where each ray lands (in car coordinates) once, then
  every frame we just rotate/translate those points into the world and look
  the colour up in a top-down picture of the track with ``cv2.remap``.
  That makes rendering a few milliseconds per frame - no 3D engine needed.
* Race bookkeeping: progress along the track, laps, lap times, off-track events.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from src.models.data_models import ControlCommand
from src.simulation.track import FLOOR_BGR, Track


@dataclass
class CameraConfig:
    width: int = 640           # same 16:9 aspect as the real 1920x1080 camera
    height: int = 360
    fps: float = 25.0          # the real videos run at ~25 fps
    hfov_deg: float = 110.0    # wide-angle FPV lens
    height_m: float = 0.05     # lens height above the mat (roof camera of the 1:64 car)
    pitch_deg: float = 2.0     # tilt down (puts the horizon slightly above mid-frame)
    forward_m: float = 0.03    # camera position ahead of the rear axle
    max_range_m: float = 6.0   # ground farther than this is drawn as background


@dataclass
class CarConfig:
    wheelbase_m: float = 0.05
    max_steer_deg: float = 30.0
    max_speed_mps: float = 0.8      # speed at "Speed: 100%"
    speed_time_constant_s: float = 0.25
    steer_time_constant_s: float = 0.06  # servo lag


@dataclass
class NoiseConfig:
    pixel_sigma: float = 0.0        # gaussian sensor noise (grey levels)
    brightness_jitter: float = 0.0  # +- fraction of brightness change per frame
    glare_probability: float = 0.0  # chance per frame of a bright glare blob
    seed: int = 0


@dataclass
class CarState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0      # radians, counter-clockwise from +x
    speed: float = 0.0    # m/s
    steer: float = 0.0    # radians, + = right


@dataclass
class RaceStats:
    time_s: float = 0.0
    progress_m: float = 0.0
    laps: int = 0
    clean_laps: int = 0
    lap_times_s: List[float] = field(default_factory=list)
    off_track_events: int = 0
    off_track_time_s: float = 0.0
    abs_lateral_sum: float = 0.0
    steps: int = 0


class FPVSimulator:
    """Car + track + camera. Call ``apply_command``, ``step`` and ``render``."""

    def __init__(self, track: Track, camera: Optional[CameraConfig] = None,
                 car: Optional[CarConfig] = None, noise: Optional[NoiseConfig] = None,
                 offtrack_margin_m: float = 0.0) -> None:
        self.track = track
        self.camera = camera or CameraConfig()
        self.car = car or CarConfig()
        self.noise = noise or NoiseConfig()
        self.offtrack_margin_m = offtrack_margin_m
        self._rng = np.random.default_rng(self.noise.seed)
        self._texture, self._ppm, self._origin = track.texture()
        self._build_camera_rays()
        self.reset()

    # ------------------------------------------------------------------ setup
    def _build_camera_rays(self) -> None:
        cam = self.camera
        w, h = cam.width, cam.height
        f = (w / 2.0) / math.tan(math.radians(cam.hfov_deg) / 2.0)
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        xc = (u - w / 2.0 + 0.5) / f          # right
        yc = (v - h / 2.0 + 0.5) / f          # down
        p = math.radians(cam.pitch_deg)
        down = yc * math.cos(p) + math.sin(p)
        fwd = math.cos(p) - yc * math.sin(p)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(down > 1e-6, cam.height_m / down, np.inf)
        forward = fwd * t
        right = xc * t
        self._ground = np.isfinite(t) & (forward < cam.max_range_m)
        self._fwd = np.where(self._ground, forward, 0).astype(np.float32)
        self._right = np.where(self._ground, right, 0).astype(np.float32)
        self.horizon_row = float(h / 2.0 - f * math.tan(p))
        # background above the horizon: cream wall with a wooden skirting
        bg = np.zeros((h, w, 3), np.uint8)
        rows = np.clip(np.arange(h) / max(self.horizon_row, 1.0), 0, 1)
        wall = np.array([200, 215, 225], float)
        bg[:] = (wall[None, :] * (0.85 + 0.15 * rows[:, None]))[:, None, :].astype(np.uint8)
        self._background = bg

    def reset(self) -> None:
        x, y, yaw = self.track.start_pose()
        self.state = CarState(x=x, y=y, yaw=yaw)
        self.stats = RaceStats()
        self._command = ControlCommand.stop()
        self._idx, self._lateral = self.track.nearest(x, y)
        self._off_track = False
        self._lap_clean = True
        self._lap_start = 0.0

    # ---------------------------------------------------------------- control
    def apply_command(self, command: ControlCommand) -> None:
        self._command = command

    @property
    def lateral_error(self) -> float:
        return self._lateral

    @property
    def is_off_track(self) -> bool:
        return self._off_track

    def step(self, dt: float) -> None:
        """Advance the physics and the race bookkeeping by ``dt`` seconds."""
        s, car, cmd = self.state, self.car, self._command
        target_steer = math.radians(car.max_steer_deg) * cmd.wheel / 100.0
        target_speed = car.max_speed_mps * cmd.speed / 100.0
        s.steer += (target_steer - s.steer) * min(1.0, dt / car.steer_time_constant_s)
        s.speed += (target_speed - s.speed) * min(1.0, dt / car.speed_time_constant_s)
        s.yaw -= s.speed / car.wheelbase_m * math.tan(s.steer) * dt  # + steer = turn right
        s.x += s.speed * math.cos(s.yaw) * dt
        s.y += s.speed * math.sin(s.yaw) * dt
        self._update_race(dt)

    def _update_race(self, dt: float) -> None:
        st, track = self.stats, self.track
        st.time_s += dt
        st.steps += 1
        old_s = track.s[self._idx]
        self._idx, self._lateral = track.nearest(self.state.x, self.state.y)
        ds = track.s[self._idx] - old_s
        if ds > track.length / 2:
            ds -= track.length
        elif ds < -track.length / 2:
            ds += track.length
        st.progress_m += ds
        st.abs_lateral_sum += abs(self._lateral)

        off = abs(self._lateral) > track.half_width + self.offtrack_margin_m
        if off and not self._off_track:
            st.off_track_events += 1
            self._lap_clean = False
        if off:
            st.off_track_time_s += dt
        self._off_track = off

        if st.progress_m >= (st.laps + 1) * track.length:
            st.laps += 1
            st.lap_times_s.append(st.time_s - self._lap_start)
            st.clean_laps += int(self._lap_clean)
            self._lap_start = st.time_s
            self._lap_clean = not off

    # -------------------------------------------------------------- rendering
    def render(self) -> np.ndarray:
        """FPV camera image (BGR) from the current car pose."""
        cam, s = self.camera, self.state
        cx = s.x + cam.forward_m * math.cos(s.yaw)
        cy = s.y + cam.forward_m * math.sin(s.yaw)
        c, sn = math.cos(s.yaw), math.sin(s.yaw)
        # car frame -> world: forward = (c, sn), right = (sn, -c)
        wx = cx + self._fwd * c + self._right * sn
        wy = cy + self._fwd * sn - self._right * c
        x_min, y_max = self._origin
        map_x = ((wx - x_min) * self._ppm).astype(np.float32)
        map_y = ((y_max - wy) * self._ppm).astype(np.float32)
        ground = cv2.remap(self._texture, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=FLOOR_BGR)
        frame = np.where(self._ground[..., None], ground, self._background)
        return self._add_noise(frame)

    def _add_noise(self, frame: np.ndarray) -> np.ndarray:
        n = self.noise
        if n.pixel_sigma <= 0 and n.brightness_jitter <= 0 and n.glare_probability <= 0:
            return frame
        img = frame.astype(np.float32)
        if n.brightness_jitter > 0:
            img *= 1.0 + self._rng.uniform(-n.brightness_jitter, n.brightness_jitter)
        if n.pixel_sigma > 0:
            img += self._rng.normal(0, n.pixel_sigma, img.shape).astype(np.float32)
        if n.glare_probability > 0 and self._rng.random() < n.glare_probability:
            h, w = img.shape[:2]
            glare = np.zeros((h, w), np.float32)
            center = (int(self._rng.uniform(0.2, 0.8) * w), int(self._rng.uniform(0.6, 0.95) * h))
            cv2.ellipse(glare, center, (w // 10, h // 16), 0, 0, 360, 1.0, -1)
            glare = cv2.GaussianBlur(glare, (0, 0), w / 40)
            img += glare[..., None] * 160
        return np.clip(img, 0, 255).astype(np.uint8)
