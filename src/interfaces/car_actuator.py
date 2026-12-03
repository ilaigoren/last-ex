"""Abstract actuator: something that physically (or virtually) moves the car."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.models.data_models import ControlCommand


class CarActuator(ABC):
    """Receives ControlCommands and applies them to a car."""

    @abstractmethod
    def send_command(self, command: ControlCommand) -> None:
        """Apply steering/throttle. Must be fast (called every frame)."""

    @abstractmethod
    def stop(self) -> None:
        """Bring the car to a safe stop with centered steering."""
