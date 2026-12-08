import csv
import io
import unittest
from dataclasses import replace

from elbow_assist.actuator import Command
from elbow_assist.config import SimulationConfig
from elbow_assist.controller import SimulationController
from elbow_assist.main import run_demo
from elbow_assist.safety import Fault
from elbow_assist.samples import Frame, Sample
from elbow_assist.state_machine import State


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = SimulationController()
        self.now = -50

    def tick(self, pitch=10.0, envelope=0.1, tension=4.0, **switches):
        self.now += 50
        return self.controller.tick(Frame(
            self.now, Sample(pitch, self.now), Sample(envelope, self.now),
            Sample(tension, self.now), **switches,
        ))

    def start_motion(self, direction):
        self.assertIs(self.tick(arm_pressed=True).state, State.READY)
        pitch, envelope = (35.0, 0.65) if direction is State.ASSIST else (-15.0, 0.1)
        for _ in range(9):
            step = self.tick(pitch=pitch, envelope=envelope)
        self.assertIs(step.state, direction)
        return step

    def test_full_motion_cycle_holds_and_lowers_slower(self):
        assist = self.start_motion(State.ASSIST)
        self.assertGreater(assist.reel_in_mm, 50)
        self.assertIs(assist.command, Command.REEL_IN)
        hold = self.tick()
        self.assertIs(hold.state, State.HOLD)
        self.assertIs(hold.command, Command.HOLD_LENGTH)
        self.assertEqual(hold.reel_in_mm, assist.reel_in_mm)
        for _ in range(9):
            self.tick(pitch=-15)
        before = self.tick(pitch=-15)
        lower = self.tick(pitch=-15)
        self.assertIs(lower.state, State.LOWER)
        self.assertIs(lower.command, Command.PAY_OUT)
        self.assertAlmostEqual(before.reel_in_mm - lower.reel_in_mm, 0.4)
        hold = self.tick(pitch=-15, envelope=0.65)
        self.assertIs(hold.state, State.HOLD)
        self.assertEqual(hold.reel_in_mm, lower.reel_in_mm)

    def test_emg_uncertainty_stops_assist_and_requires_reconfirmation(self):
        before = self.start_motion(State.ASSIST)
        hold = self.tick(pitch=35, envelope=0.3)
        self.assertIs(hold.state, State.HOLD)
        self.assertEqual(hold.reel_in_mm, before.reel_in_mm)
        # A pitch inside the assist hysteresis band can sustain but cannot re-enter assist.
        for _ in range(6):
            self.assertIs(self.tick(pitch=23, envelope=0.65).state, State.HOLD)
        for _ in range(5):
            self.assertIs(self.tick(pitch=35, envelope=0.65).state, State.HOLD)
        self.assertIs(self.tick(pitch=35, envelope=0.65).state, State.ASSIST)

    def test_disconnect_overrides_lower_and_requires_new_reset_and_arm_edges(self):
        lower = self.start_motion(State.LOWER)
        stop = self.tick(pitch=-15, envelope=None, reset_pressed=True)
        self.assertIs(stop.state, State.SAFETY_STOP)
        self.assertIs(stop.fault, Fault.EMG_SIGNAL)
        self.assertIs(stop.command, Command.INHIBIT)
        self.assertEqual(stop.reel_in_mm, lower.reel_in_mm)
        self.assertEqual(self.tick(pitch=-15, reset_pressed=True), stop)
        self.assertEqual(self.tick(pitch=-15, arm_pressed=True), stop)
        self.assertEqual(self.tick(pitch=-15, arm_pressed=True, reset_pressed=True), stop)
        self.assertEqual(self.tick(pitch=-15), stop)
        self.assertIs(self.tick(reset_pressed=True).state, State.IDLE)
        self.assertIs(self.tick().state, State.IDLE)
        self.assertIs(self.tick(arm_pressed=True).state, State.READY)
        self.assertIs(self.tick().state, State.HOLD)

    def test_arm_button_edges_stop_and_recalibrate(self):
        before = self.start_motion(State.ASSIST)
        idle = self.tick(pitch=35, envelope=0.65, arm_pressed=True)
        self.assertIs(idle.state, State.IDLE)
        self.assertIs(idle.command, Command.INHIBIT)
        self.assertEqual(idle.reel_in_mm, before.reel_in_mm)
        self.assertEqual(self.tick(arm_pressed=True), idle)
        self.tick(pitch=-8)
        self.assertIs(self.tick(pitch=-8, arm_pressed=True).state, State.READY)
        self.assertIs(self.tick(pitch=-8, envelope=0.65).state, State.HOLD)

    def test_safety_faults_win_over_disarm_and_preserve_position(self):
        for inputs, expected in (
            ({"emergency_stop": True}, Fault.EMERGENCY_STOP),
            ({"travel_limit_hit": True}, Fault.TRAVEL_LIMIT),
            ({"tension": 20.0}, Fault.TENSION_LIMIT),
        ):
            with self.subTest(fault=expected):
                self.setUp()
                before = self.start_motion(State.ASSIST)
                step = self.tick(pitch=35, envelope=0.65, arm_pressed=True, **inputs)
                self.assertIs(step.state, State.SAFETY_STOP)
                self.assertIs(step.fault, expected)
                self.assertIs(step.command, Command.INHIBIT)
                self.assertEqual(step.reel_in_mm, before.reel_in_mm)

    def test_stale_imu_and_late_control_tick_latch(self):
        self.start_motion(State.LOWER)
        now = self.now + 50
        step = self.controller.tick(Frame(now, Sample(-15, now - 101), Sample(0.1, now),
                                          Sample(4, now)))
        self.assertIs(step.fault, Fault.IMU_SIGNAL)
        self.setUp()
        before = self.start_motion(State.ASSIST)
        self.now += 100
        step = self.tick(pitch=35, envelope=0.65)
        self.assertIs(step.fault, Fault.CONTROL_TIMING)
        self.assertEqual(step.reel_in_mm, before.reel_in_mm)

    def test_near_boundary_latches_both_directions(self):
        for position, pitch, envelope in ((99.5, 35, 0.65), (0.25, -15, 0.1)):
            with self.subTest(position=position):
                self.setUp()
                self.controller = SimulationController(
                    replace(SimulationConfig(), start_reel_in_mm=position)
                )
                self.tick(arm_pressed=True)
                for _ in range(9):
                    step = self.tick(pitch=pitch, envelope=envelope)
                self.assertIs(step.state, State.SAFETY_STOP)
                self.assertIs(step.fault, Fault.TRAVEL_LIMIT)
                self.assertIs(step.command, Command.INHIBIT)
                self.assertEqual(step.reel_in_mm, position)

    def test_bad_signal_blocks_arming_and_estop_latches_even_in_idle(self):
        self.assertIs(self.tick(envelope=None).state, State.IDLE)
        self.assertIs(self.tick(envelope=None, arm_pressed=True).fault, Fault.EMG_SIGNAL)
        self.setUp()
        self.assertIs(self.tick(emergency_stop=True).fault, Fault.EMERGENCY_STOP)
        self.assertIs(self.tick(emergency_stop=True, reset_pressed=True).state, State.SAFETY_STOP)
        self.assertIs(self.tick(reset_pressed=True).state, State.SAFETY_STOP)

    def test_demo_csv_exercises_all_states(self):
        stream = io.StringIO()
        run_demo(stream)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual({row["state"] for row in rows}, {state.name for state in State})
        fault, = (row for row in rows if row["emg_healthy"] == "False")
        self.assertEqual((fault["state"], fault["command"], fault["fault"]),
                         ("SAFETY_STOP", "INHIBIT", "EMG_SIGNAL"))
