import math
import unittest

from elbow_assist.imu_monitor import HOLD_S, Monitor
from elbow_assist.imu_pose import Calibration, Gesture, Reading, held_pose, parse_reading


def pose(degrees, axis=1):
    radians = math.radians(degrees) / 2
    values = [math.cos(radians), 0.0, 0.0, 0.0]
    values[axis] = math.sin(radians)
    return tuple(values)


class PoseTests(unittest.TestCase):
    def test_numeric_rows_are_validated_and_normalized(self):
        for line in (b"BNO08x Found!", b"1,NaN,0,0,1", b"2,0,0,0,0", b"-1,1,0,0,0"):
            self.assertIsNone(parse_reading(line))
        reading = parse_reading(b"15,0.98,0,0,0\r")
        self.assertEqual(reading, Reading(15, pose(0)))

    def test_calibration_uses_directions_relative_to_flat(self):
        flat = pose(0)
        calibration = Calibration(flat, Gesture.from_pose(pose(30), flat),
                                  Gesture.from_pose(pose(-25), flat))
        self.assertEqual(calibration.classify(pose(5))[0], "NEUTRAL")
        self.assertEqual(calibration.classify(pose(24))[0], "TOE_UP")
        self.assertEqual(calibration.classify(pose(-24))[0], "HEEL_UP")
        self.assertEqual(calibration.classify(pose(24, axis=2))[0], "UNCONFIRMED")
        self.assertEqual(calibration.classify(tuple(-v for v in pose(24)))[0], "TOE_UP")
        with self.assertRaisesRegex(ValueError, "opposing"):
            Calibration(flat, Gesture.from_pose(pose(30), flat), Gesture.from_pose(pose(35), flat))

    def test_shared_axis_rejects_off_axis_pose_after_biased_calibration(self):
        def tilted(heading):
            heading = math.radians(heading)
            half = math.radians(25) / 2
            return (math.cos(half), math.sin(half) * math.cos(heading),
                    math.sin(half) * math.sin(heading), 0.0)

        flat = pose(0)
        calibration = Calibration(flat, Gesture.from_pose(tilted(22), flat),
                                  Gesture.from_pose(tilted(158), flat))
        self.assertEqual(calibration.classify(tilted(-30))[0], "TOE_UP")
        self.assertEqual(calibration.classify(tilted(210))[0], "HEEL_UP")
        self.assertEqual(calibration.classify(tilted(45))[0], "UNCONFIRMED")
        self.assertEqual(calibration.classify(pose(9))[0], "UNCONFIRMED")

    def test_calibration_rejects_moving_samples(self):
        with self.assertRaisesRegex(ValueError, "moved"):
            held_pose([pose(0), pose(25)] * 14)


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.monitor = Monitor()
        self.now = 2.0
        self.tick = 100

    def send(self, degrees, seconds=0.04):
        self.now += seconds
        self.tick += 1
        self.monitor.see(Reading(self.tick, pose(degrees)), self.now)
        return self.monitor.status(self.now)

    def hold(self, degrees):
        self.send(degrees)
        self.monitor.start_hold(self.now)
        for _ in range(math.ceil(HOLD_S / 0.04)):
            status = self.send(degrees)
        return status

    def calibrate(self):
        for degrees in (0, 25, 0, -25, 0):
            self.hold(degrees)

    def test_returns_to_same_flat_during_calibration(self):
        self.hold(0)
        self.hold(25)
        self.assertIn("17.0 deg from the initial reference", self.hold(17))
        self.assertEqual(self.monitor.step, 2)
        self.assertIsNone(self.monitor.calibration)
        self.hold(0)
        self.hold(-25)
        self.assertTrue(self.hold(0).startswith("NEUTRAL"))

    def test_shows_both_gestures_and_expires_calibration(self):
        self.calibrate()
        self.assertTrue(self.send(25).startswith("UNCONFIRMED"))
        self.assertTrue(self.send(25, 0.26).startswith("TOE_UP"))
        self.assertTrue(self.send(0).startswith("NEUTRAL"))
        self.assertTrue(self.send(-25).startswith("UNCONFIRMED"))
        self.assertTrue(self.send(-25, 0.26).startswith("HEEL_UP"))
        self.assertTrue(self.monitor.status(self.now + 0.6).startswith("NO_IMU_DATA"))
        self.assertIsNone(self.monitor.calibration)

    def test_restarts_calibration_after_tick_regression_or_sample_gap(self):
        for gap in (False, True):
            with self.subTest(gap=gap):
                self.calibrate()
                tick = self.tick + 1 if gap else 1
                now = self.now + (0.6 if gap else 0.05)
                self.monitor.see(Reading(tick, pose(25)), now)
                self.assertIsNone(self.monitor.calibration)
                self.assertTrue(self.monitor.status(now).startswith("CALIBRATION 1/5"))
                self.now = now
                self.tick = tick
