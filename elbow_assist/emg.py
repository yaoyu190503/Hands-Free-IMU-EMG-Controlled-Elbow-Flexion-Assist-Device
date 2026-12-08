"""Classification of a normalized envelope after safety validates its sample."""

from enum import Enum, auto

from .config import SimulationConfig


class MuscleState(Enum):
    ACTIVE = auto()
    RELAXED = auto()
    UNCERTAIN = auto()


def classify(envelope: float, config: SimulationConfig) -> MuscleState:
    if envelope >= config.emg_active_min:
        return MuscleState.ACTIVE
    if envelope <= config.emg_relaxed_max:
        return MuscleState.RELAXED
    return MuscleState.UNCERTAIN
