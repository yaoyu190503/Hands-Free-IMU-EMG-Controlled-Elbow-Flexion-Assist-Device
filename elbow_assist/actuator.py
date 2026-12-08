"""Bounded reel simulation. Positive displacement means cable take-up."""

from enum import Enum, auto

from .config import SimulationConfig


class Command(Enum):
    INHIBIT = auto()
    HOLD_LENGTH = auto()
    REEL_IN = auto()
    PAY_OUT = auto()


class SimulatedReel:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.reel_in_mm = config.start_reel_in_mm

    def advance(self, command: Command, elapsed_ms: int) -> bool:
        if command in (Command.INHIBIT, Command.HOLD_LENGTH):
            return True
        speed = (self.config.assist_mm_per_s if command is Command.REEL_IN
                 else -self.config.lower_mm_per_s)
        target = self.reel_in_mm + speed * elapsed_ms / 1000
        if not 0 < target < self.config.travel_mm:
            return False
        self.reel_in_mm = target
        return True
