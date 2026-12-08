import csv
import io
import unittest
from dataclasses import replace

from elbow_assist.actuator import Command, SimulatedReel
from elbow_assist.config import SimulationConfig
from elbow_assist.controller import Step
from elbow_assist.emg import MuscleState, classify
from elbow_assist.imu import FootMode, FootPitch
from elbow_assist.logger import CsvTrace
from elbow_assist.safety import Fault, check
from elbow_assist.samples import Frame, Sample
from elbow_assist.state_machine import State, StateMachine


def frame(now=0):
    return Frame(now, Sample(0.0, now), Sample(0.1, now), Sample(4.0, now))


class ConfigTests(unittest.TestCase):
    def test_invalid_parameters(self):
        for overrides in (
            {"assist_pitch_deg": 0.0}, {"pitch_hysteresis_deg": 11.0},
            {"emg_relaxed_max": 0.5}, {"confirm_ms": 0}, {"travel_mm": 40.0},
            {"lower_mm_per_s": 21.0}, {"max_tension_n": float("nan")},
        ):
            with self.subTest(**overrides), self.assertRaises(ValueError):
                SimulationConfig(**overrides)


class ImuTests(unittest.TestCase):
    def setUp(self):
        self.imu = FootPitch(SimulationConfig())
        self.imu.calibrate(20, 0)

    def test_zero_and_filter_at_acquisition_time(self):
        self.assertIs(self.imu.update(22, 10), FootMode.NEUTRAL)
        self.assertIs(self.imu.update(45, 20), FootMode.UNCONFIRMED)
        self.assertIs(self.imu.update(45, 20), FootMode.UNCONFIRMED)
        self.assertIs(self.imu.update(45, 200), FootMode.TOE_UP)

    def test_release_thresholds_and_quick_stop(self):
        cases = ((FootMode.TOE_UP, 45, 32, 31), (FootMode.HEEL_UP, -5, 8, 9))
        for mode, entry, edge, release in cases:
            with self.subTest(mode=mode):
                self.imu.calibrate(20, 0)
                self.assertIs(self.imu.update(entry, 200), mode)
                self.assertIs(self.imu.update(edge, 210, mode), mode)
                self.assertIs(self.imu.update(release, 220, mode), FootMode.UNCONFIRMED)
                self.assertIs(self.imu.update(20, 230, mode), FootMode.UNCONFIRMED)

    def test_pitch_wrap_is_relative_to_calibrated_zero(self):
        self.imu.calibrate(175, 0)
        self.assertIs(self.imu.update(-160, 200), FootMode.TOE_UP)

    def test_exact_entry_threshold_is_reachable_after_filter_settles(self):
        for pitch, expected in ((35, FootMode.TOE_UP), (5, FootMode.HEEL_UP)):
            self.imu.calibrate(20, 0)
            self.assertIs(self.imu.update(pitch, 200), expected)


class EmgTests(unittest.TestCase):
    def test_confidence_band_and_inclusive_thresholds(self):
        config = SimulationConfig()
        for value, expected in ((0.0, MuscleState.RELAXED),
                                (0.20, MuscleState.RELAXED),
                                (0.30, MuscleState.UNCERTAIN),
                                (0.40, MuscleState.ACTIVE), (1.0, MuscleState.ACTIVE)):
            with self.subTest(value=value):
                self.assertIs(classify(value, config), expected)


class FsmTests(unittest.TestCase):
    def test_control_table_and_confirmation_boundary(self):
        for foot in FootMode:
            for muscle in MuscleState:
                with self.subTest(foot=foot, muscle=muscle):
                    fsm = StateMachine(250)
                    fsm.transition(State.READY)
                    expected = {
                        (FootMode.TOE_UP, MuscleState.ACTIVE): State.ASSIST,
                        (FootMode.HEEL_UP, MuscleState.RELAXED): State.LOWER,
                    }.get((foot, muscle), State.HOLD)
                    self.assertIs(fsm.update(0, foot, muscle), State.HOLD)
                    self.assertIs(fsm.update(249, foot, muscle), State.HOLD)
                    self.assertIs(fsm.update(250, foot, muscle), expected)

    def test_interruption_restarts_timer_and_reversal_passes_through_hold(self):
        fsm = StateMachine(250)
        fsm.transition(State.READY)
        fsm.update(0, FootMode.TOE_UP, MuscleState.ACTIVE)
        fsm.update(200, FootMode.TOE_UP, MuscleState.RELAXED)
        self.assertIs(fsm.update(250, FootMode.TOE_UP, MuscleState.ACTIVE), State.HOLD)
        self.assertIs(fsm.update(499, FootMode.TOE_UP, MuscleState.ACTIVE), State.HOLD)
        self.assertIs(fsm.update(500, FootMode.TOE_UP, MuscleState.ACTIVE), State.ASSIST)
        self.assertIs(fsm.update(510, FootMode.HEEL_UP, MuscleState.RELAXED), State.HOLD)
        self.assertIs(fsm.update(760, FootMode.HEEL_UP, MuscleState.RELAXED), State.LOWER)
        self.assertIs(fsm.update(761, FootMode.HEEL_UP, MuscleState.ACTIVE), State.HOLD)

    def test_idle_and_latched_states_ignore_motion_input(self):
        for state in (State.IDLE, State.SAFETY_STOP):
            with self.subTest(state=state):
                fsm = StateMachine(250)
                fsm.transition(state)
                self.assertIs(fsm.update(0, FootMode.TOE_UP, MuscleState.ACTIVE), state)
                self.assertIs(fsm.update(1000, FootMode.TOE_UP, MuscleState.ACTIVE), state)


class SafetyTests(unittest.TestCase):
    def test_channel_validity_and_independent_age(self):
        config = SimulationConfig()
        current = frame(200)
        cases = (
            ("pitch_deg", Sample(0, 99), Fault.IMU_SIGNAL),
            ("pitch_deg", Sample(181, 200), Fault.IMU_SIGNAL),
            ("emg_envelope", Sample(0, 200, False), Fault.EMG_SIGNAL),
            ("emg_envelope", Sample(None, 200), Fault.EMG_SIGNAL),
            ("emg_envelope", Sample(float("nan"), 200), Fault.EMG_SIGNAL),
            ("emg_envelope", Sample(-0.1, 200), Fault.EMG_SIGNAL),
            ("emg_envelope", Sample(0.1, 201), Fault.EMG_SIGNAL),
            ("tension_n", Sample(float("inf"), 200), Fault.TENSION_SIGNAL),
            ("tension_n", Sample(4, 99), Fault.TENSION_SIGNAL),
        )
        for channel, sample, expected in cases:
            with self.subTest(channel=channel, sample=sample):
                self.assertIs(check(replace(current, **{channel: sample}), config, None),
                              expected)
        self.assertIsNone(check(replace(current, pitch_deg=Sample(0, 100)), config, None))

    def test_sample_timestamps_and_control_timing(self):
        config = SimulationConfig()
        old = frame(50)
        current = frame(100)
        self.assertIsNone(check(replace(current, pitch_deg=old.pitch_deg), config, old))
        for sample in (Sample(0.0, 49), Sample(1.0, 50)):
            self.assertIs(check(replace(current, pitch_deg=sample), config, old),
                          Fault.IMU_SIGNAL)
        for now in (49, 50, 151):
            self.assertIs(check(frame(now), config, old), Fault.CONTROL_TIMING)
        self.assertIsNone(check(frame(150), config, old))

    def test_independent_estop_wins_and_limits_are_inclusive(self):
        config = SimulationConfig()
        current = frame()
        self.assertIs(check(replace(current, emergency_stop=True, travel_limit_hit=True),
                            config, current), Fault.EMERGENCY_STOP)
        self.assertIs(check(replace(current, travel_limit_hit=True), config, None),
                      Fault.TRAVEL_LIMIT)
        self.assertIs(check(replace(current, tension_n=Sample(20.0, 0)), config, None),
                      Fault.TENSION_LIMIT)


class ActuatorTests(unittest.TestCase):
    def test_displacement_rates_and_inhibit(self):
        reel = SimulatedReel(SimulationConfig())
        self.assertTrue(reel.advance(Command.REEL_IN, 100))
        self.assertAlmostEqual(reel.reel_in_mm, 52)
        self.assertTrue(reel.advance(Command.PAY_OUT, 100))
        self.assertAlmostEqual(reel.reel_in_mm, 51.2)
        for command in (Command.HOLD_LENGTH, Command.INHIBIT):
            self.assertTrue(reel.advance(command, 100))
            self.assertAlmostEqual(reel.reel_in_mm, 51.2)

    def test_both_bounds_veto_the_entire_step(self):
        for position, command, elapsed in ((99, Command.REEL_IN, 50),
                                           (1, Command.PAY_OUT, 125)):
            with self.subTest(position=position):
                reel = SimulatedReel(SimulationConfig(start_reel_in_mm=position))
                self.assertFalse(reel.advance(command, elapsed))
                self.assertEqual(reel.reel_in_mm, position)


class LoggerTests(unittest.TestCase):
    def test_fault_trace_preserves_missing_reading_and_validity(self):
        stream = io.StringIO()
        trace = CsvTrace(stream)
        current = replace(frame(50), emg_envelope=Sample(None, 25, False))
        trace.write(current, Step(State.SAFETY_STOP, Command.INHIBIT, 50.0, Fault.EMG_SIGNAL))
        row, = csv.DictReader(io.StringIO(stream.getvalue()))
        self.assertEqual((row["emg_envelope"], row["emg_at_ms"], row["emg_healthy"]),
                         ("", "25", "False"))
        self.assertEqual((row["state"], row["command"], row["reel_in_mm"], row["fault"]),
                         ("SAFETY_STOP", "INHIBIT", "50.0", "EMG_SIGNAL"))
