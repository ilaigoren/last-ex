"""The simulator in other colours: palettes, and a simulator that can wear one.

The lane detector knows three real tracks (navy mat, white board, pink sheet). Paint the simulated
road red and it sees no road at all, so a palette is by default only a *skin*: the car's camera keeps
seeing the navy play-mat and the picture shown to people is painted in the chosen colours, from the
same pose. The autopilot then drives exactly as before whatever the colours are. With
``camera_sees`` the car's camera gets the painted picture too, to try the detector on it.

``ColorSimulator`` without a palette renders the same bytes as ``FPVSimulator``.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.io.overlay_renderer import OverlayRenderer
from src.models.data_models import ControlCommand, DetectionResult
from src.simulation.fpv_simulator import FPVSimulator
from src.simulation.track import FLOOR_BGR, Track, TrackColors

WALL_BGR = (200, 215, 225)  # FPVSimulator's wall
PARTS = ("road", "line", "ground", "patch", "kerb", "floor", "wall")
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
BGR = Tuple[int, int, int]


def _hex(bgr: Sequence[int]) -> str:
    return "#{2:02x}{1:02x}{0:02x}".format(*bgr)


def _bgr(text: str) -> BGR:
    return int(text[5:7], 16), int(text[3:5], 16), int(text[1:3], 16)


@dataclass(frozen=True)
class Palette:
    """Seven colours as ``#rrggbb``, and the detector theme that suits them best."""

    road: str
    line: str
    ground: str
    patch: str
    kerb: str
    floor: str
    wall: str
    theme: str = "dark"

    @classmethod
    def from_dict(cls, data: dict) -> "Palette":
        """ValueError on a missing part, a value that is not ``#rrggbb`` or an unknown theme."""
        if not isinstance(data, dict):
            raise ValueError("a palette is an object with the colours " + ", ".join(PARTS))
        for part in PARTS:
            if not isinstance(data.get(part), str) or not _HEX.match(data[part]):
                raise ValueError(f"palette colour '{part}' must look like #1a2b3c")
        theme = data.get("theme", "dark")
        if theme not in ("dark", "light", "pink"):
            raise ValueError("palette theme must be dark, light or pink")
        return cls(**{part: data[part].lower() for part in PARTS}, theme=theme)

    def as_dict(self) -> dict:
        return {**{part: getattr(self, part) for part in PARTS}, "theme": self.theme}

    def track_colors(self) -> TrackColors:
        return TrackColors(*(_bgr(getattr(self, part)) for part in ("road", "line", "ground", "patch", "kerb")))


def mat_palette() -> Palette:
    """The play-mat's own colours."""
    c = TrackColors.mat()
    return Palette(_hex(c.road), _hex(c.line), _hex(c.ground), _hex(c.patch), _hex(c.kerb), _hex(FLOOR_BGR),
                   _hex(WALL_BGR))


# The website starts with "pink". Its colours are the real track's: one pink sheet with
# black border and center lines, and no kerbs (a kerb in the ground's colour is not drawn).
DEFAULT_PALETTE = "pink"
PALETTES: Dict[str, Tuple[str, Palette]] = {
    "pink": ("Pink track", Palette("#e57fa9", "#1c1a1f", "#e57fa9", "#e57fa9", "#e57fa9", "#8d918f", "#d9dad6", "pink")),
    "mat": ("Play-mat", mat_palette()),
    "white": ("White board", Palette("#e9e9e5", "#191919", "#7f807c", "#72736f", "#3a3a3a", "#b9b2a4", "#dcdcd8", "light")),
    "night": ("Night city", Palette("#17182b", "#ffd84a", "#0d2a3a", "#12465a", "#ff4f6d", "#0a0d18", "#1b1f3a")),
    "desert": ("Desert", Palette("#5b4a42", "#fff3d6", "#d99a5b", "#b9713d", "#a83a2a", "#c98a52", "#f3cfa2")),
    "winter": ("Winter", Palette("#4a5a6e", "#ffffff", "#e4edf4", "#b5d0de", "#2f7fb8", "#c3cfd8", "#cfe0ec")),
    "arcade": ("Arcade", Palette("#3b1d6e", "#5cf2d6", "#f2509b", "#ffb238", "#ffe14d", "#24104a", "#6a3fc0")),
}


class Look(NamedTuple):
    """A palette, painted: what the camera rays are looked up in."""

    texture: np.ndarray
    background: np.ndarray
    floor: BGR


class ColorSimulator(FPVSimulator):
    """``FPVSimulator`` with a skin. After each ``render()``, ``view`` is the picture for people."""

    def __init__(self, track: Track, **kwargs) -> None:
        super().__init__(track, **kwargs)
        self._mat = Look(self._texture, self._background, FLOOR_BGR)
        self._skin: Optional[Look] = None
        self._camera_sees = False
        self._paint_lock = threading.Lock()
        self.view: Optional[np.ndarray] = None

    def paint(self, palette: Optional[Palette], camera_sees: bool = False) -> None:
        """Change the colours; safe while another thread drives (takes ~0.4 s, then swaps at once)."""
        with self._paint_lock:
            skin = None
            if palette is not None and palette.as_dict() != mat_palette().as_dict():
                skin = Look(self.track.texture(self._ppm, palette.track_colors())[0], self._wall(_bgr(palette.wall)),
                            _bgr(palette.floor))
            self._skin, self._camera_sees = skin, bool(camera_sees and skin is not None)

    def _wall(self, color: BGR) -> np.ndarray:
        rows = np.clip(np.arange(self.camera.height) / max(self.horizon_row, 1.0), 0, 1)
        out = np.zeros_like(self._background)
        out[:] = (np.array(color, float)[None, :] * (0.85 + 0.15 * rows[:, None]))[:, None, :].astype(np.uint8)
        return out

    def render(self) -> np.ndarray:
        skin, camera_sees = self._skin, self._camera_sees
        cam, s = self.camera, self.state
        c, sn = math.cos(s.yaw), math.sin(s.yaw)
        wx = s.x + cam.forward_m * c + self._fwd * c + self._right * sn
        wy = s.y + cam.forward_m * sn + self._fwd * sn - self._right * c
        x_min, y_max = self._origin
        map_x = ((wx - x_min) * self._ppm).astype(np.float32)
        map_y = ((y_max - wy) * self._ppm).astype(np.float32)

        def shoot(look: Look) -> np.ndarray:
            ground = cv2.remap(look.texture, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=look.floor)
            return self._add_noise(np.where(self._ground[..., None], ground, look.background))

        before = self._rng.bit_generator.state
        frame = shoot(skin if skin is not None and camera_sees else self._mat)
        if skin is None or camera_sees:
            self.view = frame
        else:  # the same noise and glare on the skinned picture
            self._rng.bit_generator.state = before
            self.view = shoot(skin)
        return frame


class SkinRenderer(OverlayRenderer):
    """Draws the overlay on the simulator's ``view`` instead of on the picture the car saw."""

    def __init__(self, sim: ColorSimulator) -> None:
        super().__init__()
        self.sim = sim

    def render(self, frame: np.ndarray, detection: DetectionResult, command: ControlCommand,
               extra_lines: Optional[Sequence[str]] = None) -> np.ndarray:
        return super().render(frame if self.sim.view is None else self.sim.view, detection, command, extra_lines)
