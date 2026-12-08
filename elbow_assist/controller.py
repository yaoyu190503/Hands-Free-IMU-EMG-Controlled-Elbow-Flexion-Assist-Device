"""Connect the simulation inputs, fault checks, FSM and reel model."""

from dataclasses import dataclass

from . import emg, safety
from .actuator import Command, SimulatedReel
from .config import SimulationConfig
from .imu import FootMode, FootPitch
from .safety import Fault
from .samples import Frame
from .state_machine import State, StateMachine


@dataclass(frozen=True)
class Step:
    state: State
    command: Command
    reel_in_mm: float
    fault: Fault | None


class SimulationController:
    def __init__(self, config: SimulationConfig = SimulationConfig()) -> None:
        self.config = config
        self.pitch = FootPitch(config)
        self.fsm = StateMachine(config.confirm_ms)
        self.reel = SimulatedReel(config)
        self._last_frame: Frame | None = None
        self._fault: Fault | None = None

    def tick(self, frame: Frame) -> Step:
        previous = self._last_frame
        arm_edge = frame.arm_pressed and (previous is None or not previous.arm_pressed)
        reset_edge = frame.reset_pressed and (previous is None or not previous.reset_pressed)
        fault = safety.check(frame, self.config, previous)
        self._last_frame = frame
        state = self.fsm.state
        command = Command.INHIBIT

        if state is State.SAFETY_STOP:
            if reset_edge and not frame.arm_pressed and fault is None:
                self._fault = None
                self.fsm.transition(State.IDLE)
        elif fault is not None and (
            state is not State.IDLE or arm_edge or frame.emergency_stop
        ):
            self._stop(fault)
        elif state is State.IDLE:
            if arm_edge and not frame.reset_pressed and fault is None:
                self.pitch.calibrate(frame.pitch_deg.value, frame.pitch_deg.at_ms)
                self.fsm.transition(State.READY)
        elif arm_edge:
            self.fsm.transition(State.IDLE)
        else:
            moving = {State.ASSIST: FootMode.TOE_UP, State.LOWER: FootMode.HEEL_UP}
            foot = self.pitch.update(frame.pitch_deg.value, frame.pitch_deg.at_ms,
                                     moving.get(state, FootMode.NEUTRAL))
            muscle = emg.classify(frame.emg_envelope.value, self.config)
            next_state = self.fsm.update(frame.now_ms, foot, muscle)
            command = {
                State.ASSIST: Command.REEL_IN,
                State.LOWER: Command.PAY_OUT,
            }.get(next_state, Command.HOLD_LENGTH)
            # Only integrate elapsed time after two consecutive ticks in motion.
            if next_state is state:
                if not self.reel.advance(command, frame.now_ms - previous.now_ms):
                    self._stop(Fault.TRAVEL_LIMIT)
                    command = Command.INHIBIT

        if self.fsm.state is State.READY:
            command = Command.HOLD_LENGTH
        return Step(self.fsm.state, command, self.reel.reel_in_mm, self._fault)

    def _stop(self, fault: Fault) -> None:
        self._fault = fault
        self.fsm.transition(State.SAFETY_STOP)
