"""Fault checks for one simulated input frame."""

from enum import Enum, auto
from math import isfinite

from .config import SimulationConfig
from .samples import Frame, Sample


class Fault(Enum):
    EMERGENCY_STOP = auto()
    CONTROL_TIMING = auto()
    IMU_SIGNAL = auto()
    EMG_SIGNAL = auto()
    TENSION_SIGNAL = auto()
    TENSION_LIMIT = auto()
    TRAVEL_LIMIT = auto()


def _valid(sample: Sample, now_ms: int, max_age_ms: int,
           minimum: float, maximum: float) -> bool:
    return (sample.healthy and sample.value is not None
            and isfinite(sample.value) and minimum <= sample.value <= maximum
            and 0 <= now_ms - sample.at_ms <= max_age_ms)


def check(frame: Frame, config: SimulationConfig,
          last_frame: Frame | None) -> Fault | None:
    if frame.emergency_stop:
        return Fault.EMERGENCY_STOP
    if frame.now_ms < 0 or (
        last_frame is not None
        and not 0 < frame.now_ms - last_frame.now_ms <= config.max_tick_gap_ms
    ):
        return Fault.CONTROL_TIMING
    if frame.travel_limit_hit:
        return Fault.TRAVEL_LIMIT

    age = config.max_sample_age_ms
    for sample, minimum, maximum, previous, fault in (
        (frame.pitch_deg, -180, 180, last_frame.pitch_deg if last_frame else None,
         Fault.IMU_SIGNAL),
        (frame.emg_envelope, 0, 1, last_frame.emg_envelope if last_frame else None,
         Fault.EMG_SIGNAL),
        (frame.tension_n, 0, float("inf"), last_frame.tension_n if last_frame else None,
         Fault.TENSION_SIGNAL),
    ):
        if not _valid(sample, frame.now_ms, age, minimum, maximum):
            return fault
        if previous is not None and _valid(previous, frame.now_ms, age, minimum, maximum):
            if sample.at_ms < previous.at_ms or (
                sample.at_ms == previous.at_ms and sample.value != previous.value
            ):
                return fault

    if frame.tension_n.value >= config.max_tension_n:
        return Fault.TENSION_LIMIT
    return None
