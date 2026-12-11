import math
import unittest

from elbow_assist.imu_monitor import Monitor
from elbow_assist.imu_pose import Calibration, Gesture, Reading
from elbow_assist.imu_servo_bench import current_pose


def pitch(degrees):
    half = math.radians(degrees) / 2
    return math.cos(half), math.sin(half), 0.0, 0.0


class BenchPoseTests(unittest.TestCase):
    def test_motion_requires_fresh_confirmed_pose_and_flat_is_immediate(self):
        monitor = Monitor()
        flat = pitch(0)
        monitor.calibration = Calibration(flat, Gesture.from_pose(pitch(25), flat),
                                          Gesture.from_pose(pitch(-25), flat))
        for tick, (stamp, angle, expected) in enumerate((
            (1.00, 25, "U"), (1.10, 25, "U"), (1.26, 25, "T"),
            (1.28, 0, "N"), (1.30, -25, "U"), (1.47, -25, "U"), (1.56, -25, "H"),
        )):
            monitor.see(Reading(tick, pitch(angle)), stamp)
            self.assertEqual(current_pose(monitor, stamp), expected)
        self.assertIsNone(current_pose(monitor, 1.76))
        monitor.reset("Device rebooted")
        self.assertIsNone(current_pose(monitor, 1.77))
