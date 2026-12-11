"""Log standalone IMU bench sessions and score labeled, held poses."""

import csv
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import random
from statistics import median

from .imu_pose import Calibration, Reading

LABELS = ("NEUTRAL", "TOE_UP", "HEEL_UP")
STABLE_AFTER_S = 0.75
TRIAL_DURATION_S = 1.5
MIN_SCORED_SAMPLES = 20


@dataclass(frozen=True)
class TrialResult:
    number: int
    expected: str
    predicted: str
    scored_samples: int
    opposite_direction: bool
    neutral_motion: bool
    first_match_ms: int | None
    median_angle_deg: float | None


class GuidedTrials:
    def __init__(self, seed: int) -> None:
        self.targets = list(LABELS) * 10
        random.Random(seed).shuffle(self.targets)
        self.results = []
        self.started_at = None
        self.scored = Counter()
        self.angles = []
        self.first_match_ms = None

    @property
    def target(self) -> str:
        return self.targets[len(self.results)] if len(self.results) < len(self.targets) else ""

    def start(self, now: float) -> None:
        self.started_at = now
        self.scored.clear()
        self.angles.clear()
        self.first_match_ms = None

    def observe(self, now: float, prediction: str, angle: float | None) -> None:
        if self.started_at is None:
            return
        elapsed = now - self.started_at
        if elapsed < TRIAL_DURATION_S and prediction == self.target and self.first_match_ms is None:
            self.first_match_ms = round(elapsed * 1000)
        if STABLE_AFTER_S <= elapsed < TRIAL_DURATION_S:
            self.scored[prediction] += 1
            if angle is not None:
                self.angles.append(angle)

    def finish(self) -> TrialResult:
        counts = self.scored
        total = counts.total()
        expected = self.target
        prediction, count = counts.most_common(1)[0] if counts else ("UNCONFIRMED", 0)
        if total < MIN_SCORED_SAMPLES or count * 2 <= total:
            prediction = "UNCONFIRMED"
        result = TrialResult(
            len(self.results) + 1, expected, prediction, total,
            expected in LABELS[1:] and any(counts[label] for label in LABELS[1:] if label != expected),
            expected == "NEUTRAL" and any(counts[label] for label in LABELS[1:]),
            self.first_match_ms, round(median(self.angles), 3) if self.angles else None,
        )
        self.results.append(result)
        self.started_at = None
        return result

    def summary(self) -> tuple[list[str], bool]:
        results = self.results
        correct = Counter(r.expected for r in results if r.expected == r.predicted)
        counts = Counter((r.expected, r.predicted) for r in results)
        opposite = sum(r.opposite_direction for r in results)
        neutral = sum(r.neutral_motion for r in results)
        passed = (
            len(results) == len(self.targets) and all(correct[label] >= 9 for label in LABELS)
            and opposite == 0 and neutral == 0
        )
        lines = [
            f"已评分 {len(results)}/{len(self.targets)} 轮标注试验。",
            "",
            "| 实际摆位 | NEUTRAL | TOE_UP | HEEL_UP | UNCONFIRMED | 正确 / 总数 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label in LABELS:
            values = [counts[label, prediction] for prediction in (*LABELS, "UNCONFIRMED")]
            lines.append(f"| {label} | " + " | ".join(map(str, values))
                         + f" | {correct[label]} / {sum(values)} |")
        angles = [result.median_angle_deg for result in results
                  if result.expected == "NEUTRAL" and result.median_angle_deg is not None]
        lines.extend((
            "",
            f"评分窗口内出现方向互判的轮数为 {opposite}。",
            f"评分窗口内平放时出现动作标签的轮数为 {neutral}。",
            "30 姿势验收结果为 " + ("通过。" if passed else "未完成或未达到目标。"),
        ))
        if angles:
            lines.append(f"平放各轮的转角中位数为 {median(angles):.2f}°，最大为 {max(angles):.2f}°。")
        return lines, passed


class BenchLog:
    def __init__(self, root: Path, seed: int | None) -> None:
        self.root = root
        self.trials = GuidedTrials(seed) if seed is not None else None
        self.seed = seed
        self.files = ExitStack()
        self.calibration = None
        self.generation = None
        self.stop_reason = None
        self.last_result = None

    def __enter__(self) -> "BenchLog":
        self.files.__enter__()
        try:
            self.root.mkdir(parents=True)
            self.samples = self.csv_file("samples", (
                "host_s", "device_tick", "c1", "c2", "c3", "c4", "trial", "expected",
                "predicted", "relative_angle_deg",
            ))
            self.events = self.csv_file("events", ("host_s", "event", "detail"))
            if self.trials is not None:
                self.results = self.csv_file("trials", tuple(TrialResult.__dataclass_fields__))
                self.event(0, "validation_seed", self.seed)
        except BaseException:
            self.files.close()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.files.close()
        if self.trials is not None:
            lines, _ = self.trials.summary()
            if self.stop_reason:
                lines.extend(("", self.stop_reason))
            lines.extend(("", f"动作顺序种子为 `{self.seed}`。本报告的通过结果仅覆盖 30 姿势试验，断线重连另行验证。"))
            (self.root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def csv_file(self, name: str, header: tuple[str, ...]) -> csv.writer:
        stream = self.files.enter_context((self.root / f"{name}.csv").open(
            "x", encoding="utf-8", newline="",
        ))
        writer = csv.writer(stream)
        writer.writerow(header)
        return writer

    def event(self, now: float, name: str, detail: object) -> None:
        self.events.writerow((f"{now:.6f}", name, detail))

    def sync(self, now: float, generation: int, calibration: Calibration | None, reason: str) -> None:
        if self.generation is not None and generation != self.generation:
            self.event(now, "reset", reason)
            if self.trials is not None and self.calibration is not None:
                self.stop_reason = f"Validation interrupted: {reason} Start a fresh session to retest."
        self.generation = generation
        if calibration is not None and calibration is not self.calibration and not self.stop_reason:
            self.event(now, "calibration", json.dumps(asdict(calibration)))
            if self.trials is not None:
                self.prompt(now)
        self.calibration = calibration

    def prompt(self, now: float) -> None:
        self.event(now, "pose_prompt", self.trials.target)

    def start_trial(self, now: float) -> None:
        if self.trials.started_at is None and not self.stop_reason:
            self.trials.start(now)
            self.event(now, "pose_confirmed", self.trials.target)

    def sample(self, now: float, reading: Reading, prediction: str, angle: float | None) -> None:
        number = expected = ""
        if self.trials is not None and self.trials.started_at is not None and not self.stop_reason:
            number, expected = len(self.trials.results) + 1, self.trials.target
            self.trials.observe(now, prediction, angle)
        self.samples.writerow((f"{now:.6f}", reading.tick, *reading.quaternion,
                               number, expected, prediction, angle))

    def update_trials(self, now: float) -> None:
        if self.trials is None or self.trials.started_at is None or self.stop_reason:
            return
        if now - self.trials.started_at < TRIAL_DURATION_S:
            return
        self.last_result = self.trials.finish()
        self.results.writerow(asdict(self.last_result).values())
        if self.trials.target:
            self.prompt(now)

    def status(self) -> str:
        if self.trials.started_at is not None:
            return f"Trial {len(self.trials.results) + 1}/30 | Hold still."
        prior = f"Last: {self.last_result.predicted} | " if self.last_result else ""
        return f"{prior}{len(self.trials.results) + 1}/30 | Set {self.trials.target}, then Enter."


def run_folder(parent: Path) -> Path:
    return parent / ("imu-bench-" + datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f"))
