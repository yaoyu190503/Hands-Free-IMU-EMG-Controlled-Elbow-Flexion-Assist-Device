"""Tuning values for synthetic inputs and the simulated reel."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SimulationConfig:
    assist_pitch_deg: float = 15.0
    lower_pitch_deg: float = -15.0
    pitch_hysteresis_deg: float = 3.0
    neutral_deadband_deg: float = 5.0
    pitch_filter_tau_ms: float = 60.0
    confirm_ms: int = 250
    max_sample_age_ms: int = 100
    max_tick_gap_ms: int = 100
    emg_relaxed_max: float = 0.20
    emg_active_min: float = 0.40
    travel_mm: float = 100.0
    start_reel_in_mm: float = 50.0
    assist_mm_per_s: float = 20.0
    lower_mm_per_s: float = 8.0
    max_tension_n: float = 20.0

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in vars(self).values()):
            raise ValueError("Simulation parameters must be finite")
        if not (
            0 < self.neutral_deadband_deg
            < min(self.assist_pitch_deg, -self.lower_pitch_deg) - self.pitch_hysteresis_deg
            and self.pitch_hysteresis_deg > 0
            and max(self.assist_pitch_deg, -self.lower_pitch_deg) < 180
        ):
            raise ValueError("Invalid pitch thresholds, hysteresis or deadband")
        if not 0 <= self.emg_relaxed_max < self.emg_active_min <= 1:
            raise ValueError("EMG thresholds must be ordered within [0, 1]")
        if min(self.pitch_filter_tau_ms, self.confirm_ms,
               self.max_sample_age_ms, self.max_tick_gap_ms) <= 0:
            raise ValueError("Filter and timing parameters must be positive")
        if not (0 < self.start_reel_in_mm < self.travel_mm
                and 0 < self.lower_mm_per_s < self.assist_mm_per_s
                and self.max_tension_n > 0):
            raise ValueError("Invalid simulated travel, speeds or tension limit")
