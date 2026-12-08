"""Relative foot pitch and directional gating for validated IMU samples."""

from enum import Enum, auto
from math import expm1

from .config import SimulationConfig


class FootMode(Enum):
    NEUTRAL = auto()
    TOE_UP = auto()
    HEEL_UP = auto()
    UNCONFIRMED = auto()


class FootPitch:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.zero_deg = 0.0
        self.filtered_deg = 0.0
        self.last_sample_ms = 0

    def calibrate(self, pitch_deg: float, at_ms: int) -> None:
        self.zero_deg = pitch_deg
        self.filtered_deg = 0.0
        self.last_sample_ms = at_ms

    def update(self, pitch_deg: float, at_ms: int,
               moving: FootMode = FootMode.NEUTRAL) -> FootMode:
        relative = (pitch_deg - self.zero_deg + 180) % 360 - 180
        elapsed = at_ms - self.last_sample_ms
        if elapsed > 0:
            weight = -expm1(-elapsed / self.config.pitch_filter_tau_ms)
            self.filtered_deg += weight * (relative - self.filtered_deg)
            self.last_sample_ms = at_ms

        # Require a full raw gesture with filtered support to enter; use raw pitch to stop.
        assist_entry = self.config.assist_pitch_deg
        assist_release = assist_entry - self.config.pitch_hysteresis_deg
        if moving is FootMode.TOE_UP and relative >= assist_release:
            return FootMode.TOE_UP
        if relative >= assist_entry and self.filtered_deg >= assist_release:
            return FootMode.TOE_UP

        lower_entry = self.config.lower_pitch_deg
        lower_release = lower_entry + self.config.pitch_hysteresis_deg
        if moving is FootMode.HEEL_UP and relative <= lower_release:
            return FootMode.HEEL_UP
        if relative <= lower_entry and self.filtered_deg <= lower_release:
            return FootMode.HEEL_UP

        if max(abs(relative), abs(self.filtered_deg)) <= self.config.neutral_deadband_deg:
            return FootMode.NEUTRAL
        return FootMode.UNCONFIRMED
