"""Abstract lane detector: image in, lane geometry out."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.models.data_models import DetectionResult


class LaneDetector(ABC):
    """Finds where the lane is in one camera frame."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Analyse a BGR frame and describe the lane center."""

    def reset(self) -> None:
        """Forget any state carried between frames (optional)."""
