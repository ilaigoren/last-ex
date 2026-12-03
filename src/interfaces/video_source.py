"""Abstract video source: anything that can hand us camera frames."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from src.models.data_models import FramePacket


class VideoSource(ABC):
    """A stream of frames: a video file, the simulator or the car's live camera."""

    @abstractmethod
    def read_frame(self) -> Optional[FramePacket]:
        """Return the next frame, or ``None`` when the stream has ended."""

    @abstractmethod
    def get_fps(self) -> float:
        """Nominal frames per second of the stream."""

    @abstractmethod
    def is_active(self) -> bool:
        """True while more frames can be read."""

    @abstractmethod
    def release(self) -> None:
        """Free the underlying resources (files, sockets, threads)."""

    # Allow ``with SomeSource(...) as src:``
    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
