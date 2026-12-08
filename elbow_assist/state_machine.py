"""Mode transitions and continuous confirmation before starting motion."""

from enum import Enum, auto

from .emg import MuscleState
from .imu import FootMode


class State(Enum):
    IDLE = auto()
    READY = auto()
    ASSIST = auto()
    HOLD = auto()
    LOWER = auto()
    SAFETY_STOP = auto()


class StateMachine:
    def __init__(self, confirm_ms: int) -> None:
        self.state = State.IDLE
        self.confirm_ms = confirm_ms
        self._pending = State.HOLD
        self._pending_since_ms = 0

    def transition(self, state: State) -> None:
        self.state = state
        self._pending = State.HOLD

    def update(self, now_ms: int, foot: FootMode, muscle: MuscleState) -> State:
        if self.state in (State.IDLE, State.SAFETY_STOP):
            return self.state

        requested = State.HOLD
        if foot is FootMode.TOE_UP and muscle is MuscleState.ACTIVE:
            requested = State.ASSIST
        elif foot is FootMode.HEEL_UP and muscle is MuscleState.RELAXED:
            requested = State.LOWER

        if requested is self.state and requested is not State.HOLD:
            return self.state
        if requested is State.HOLD:
            self.transition(State.HOLD)
        elif requested is not self._pending:
            self.state = State.HOLD
            self._pending = requested
            self._pending_since_ms = now_ms
        elif now_ms - self._pending_since_ms >= self.confirm_ms:
            self.transition(requested)
        return self.state
