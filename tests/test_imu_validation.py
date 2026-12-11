import csv
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from elbow_assist.imu_pose import Calibration, Gesture, Reading, parse_reading
from elbow_assist.imu_validation import BenchLog, GuidedTrials, LABELS



class GuidedTrialsTests(unittest.TestCase):
    def score(self, trial, labels):
        trial.start(2.0)
        for i, label in enumerate(labels):
            trial.observe(2.8 + i * 0.01, label, 2.0)
        return trial.finish()

    def test_seeded_order_balances_classes_and_passes_with_correct_labels(self):
        trials = GuidedTrials(7)
        self.assertEqual(trials.targets, GuidedTrials(7).targets)
        self.assertEqual(Counter(trials.targets), dict.fromkeys(LABELS, 10))
        for target in trials.targets:
            self.assertEqual(self.score(trials, [target] * 30).predicted, target)
        self.assertFalse(trials.target)
        self.assertTrue(trials.summary()[1])

    def test_ignores_initial_motion_and_requires_enough_stable_samples(self):
        trials = GuidedTrials(7)
        target = trials.target
        trials.start(1.0)
        trials.observe(1.12, target, 11)
        for i in range(19):
            trials.observe(1.8 + i * 0.01, target, 3)
        result = trials.finish()
        self.assertEqual(result.predicted, "UNCONFIRMED")
        self.assertEqual(result.first_match_ms, 120)
        self.assertEqual(result.scored_samples, 19)
        self.assertEqual(result.median_angle_deg, 3)

    def test_disqualifies_wrong_motion_even_when_majority_is_correct(self):
        for expected, wrong in (("TOE_UP", "HEEL_UP"), ("NEUTRAL", "TOE_UP")):
            with self.subTest(expected=expected):
                trials = GuidedTrials(7)
                for target in trials.targets:
                    labels = [target] * 29 + [wrong if target == expected else target]
                    result = self.score(trials, labels)
                    self.assertEqual(result.predicted, target)
                    self.assertEqual(result.opposite_direction, target == "TOE_UP" and target == expected)
                    self.assertEqual(result.neutral_motion, target == "NEUTRAL" and target == expected)
                self.assertFalse(trials.summary()[1])

    def test_tied_prediction_is_unconfirmed(self):
        trials = GuidedTrials(7)
        result = self.score(trials, ["TOE_UP", "NEUTRAL"] * 15)
        self.assertEqual(result.predicted, "UNCONFIRMED")


class BenchLogTests(unittest.TestCase):
    def test_fault_aborts_frozen_session_but_keeps_logs(self):
        flat = parse_reading(b"1,1,0,0,0").quaternion
        toe = parse_reading(b"2,0.976,0.216,0,0").quaternion
        heel = parse_reading(b"3,0.976,-0.216,0,0").quaternion
        calibration = Calibration(flat, Gesture.from_pose(toe, flat), Gesture.from_pose(heel, flat))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "session"
            with BenchLog(root, 7) as log:
                log.sync(0.0, 0, None, "Startup")
                log.sync(1.0, 0, calibration, "Startup")
                log.start_trial(2.0)
                expected = log.trials.target
                log.sample(2.8, Reading(100, flat), expected, 0)
                log.sync(2.9, 1, None, "USB serial disconnected")
                log.update_trials(4.0)
                self.assertIn("interrupted", log.stop_reason)
            with (root / "samples.csv").open(newline="", encoding="utf-8") as stream:
                row, = csv.DictReader(stream)
            with (root / "events.csv").open(newline="", encoding="utf-8") as stream:
                events = list(csv.DictReader(stream))
            self.assertEqual(row["expected"], expected)
            self.assertIn("calibration", {item["event"] for item in events})
            self.assertEqual(events[-1]["detail"], "USB serial disconnected")
            self.assertIn("0/30", (root / "summary.md").read_text(encoding="utf-8"))

    def test_freeform_recording_uses_no_trial_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "session"
            with BenchLog(root, None) as log:
                log.sample(0.2, Reading(3, (1.0, 0.0, 0.0, 0.0)), "CALIBRATION", None)
                log.sync(0.2, 0, None, "Startup")
                log.sync(0.5, 1, None, "USB serial disconnected")
            with (root / "samples.csv").open(newline="", encoding="utf-8") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual((row["expected"], row["predicted"]), ("", "CALIBRATION"))
            self.assertFalse((root / "trials.csv").exists())
            self.assertIn("USB serial disconnected", (root / "events.csv").read_text(encoding="utf-8"))
