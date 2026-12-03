"""Abstract controller: lane geometry in, steering/throttle out."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.models.data_models import ControlCommand, DetectionResult


class Controller(ABC):
    """Turns a DetectionResult into a ControlCommand."""

    @abstractmethod
    def compute_controls(self, detection: DetectionResult, dt: float) -> ControlCommand:
        """``dt`` is the time in seconds since the previous call."""

    def reset(self) -> None:
        """Clear internal state such as integrators (optional)."""
