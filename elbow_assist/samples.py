"""Input contract shared by simulated streams, safety checks and the controller."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Sample:
    value: float | None
    at_ms: int
    healthy: bool = True


@dataclass(frozen=True)
class Frame:
    now_ms: int
    pitch_deg: Sample
    emg_envelope: Sample
    tension_n: Sample
    arm_pressed: bool = False
    reset_pressed: bool = False
    emergency_stop: bool = False
    travel_limit_hit: bool = False
