"""Recognize bench gestures from unlabeled, consistently ordered quaternion fields."""

from dataclasses import dataclass
from functools import cached_property
from math import acos, degrees, hypot, isfinite
from statistics import median

Quaternion = tuple[float, float, float, float]
NEUTRAL_DEG = 8.0
MIN_GESTURE_DEG = 12.0
MIN_DIRECTION_COSINE = 0.8
MAX_HOLD_SPREAD_DEG = 4.0
MIN_HOLD_SAMPLES = 20


@dataclass(frozen=True)
class Reading:
    tick: int
    quaternion: Quaternion


def parse_reading(line: bytes) -> Reading | None:
    fields = line.strip().split(b",")
    if len(fields) != 5:
        return None
    try:
        tick = int(fields[0])
        q = tuple(map(float, fields[1:]))
    except ValueError:
        return None
    if tick < 0 or not all(map(isfinite, q)) or not 0.9 <= hypot(*q) <= 1.1:
        return None
    return Reading(tick, unit(q))


def dot(a: Quaternion, b: Quaternion) -> float:
    return sum(x * y for x, y in zip(a, b))


def unit(q: Quaternion) -> Quaternion:
    length = hypot(*q)
    return tuple(value / length for value in q)


def align(q: Quaternion, reference: Quaternion) -> Quaternion:
    return q if dot(q, reference) >= 0 else tuple(-value for value in q)


def rotation_deg(q: Quaternion, reference: Quaternion) -> float:
    return degrees(2 * acos(min(1.0, abs(dot(q, reference)))))


def direction(q: Quaternion, reference: Quaternion) -> Quaternion:
    q = align(q, reference)
    radial = dot(q, reference)
    return unit(tuple(x - radial * base for x, base in zip(q, reference)))


def held_pose(samples: list[Quaternion]) -> Quaternion:
    if len(samples) < MIN_HOLD_SAMPLES:
        raise ValueError("Too few IMU samples. Hold the pose and press Enter again.")
    reference = samples[0]
    q = unit(tuple(median(values) for values in zip(*(align(s, reference) for s in samples))))
    residuals = sorted(rotation_deg(sample, q) for sample in samples)
    if residuals[int(0.9 * (len(residuals) - 1))] > MAX_HOLD_SPREAD_DEG:
        raise ValueError("Pose moved during sampling. Hold it still and press Enter again.")
    return q


@dataclass(frozen=True)
class Gesture:
    axis: Quaternion
    angle_deg: float

    @classmethod
    def from_pose(cls, pose: Quaternion, flat: Quaternion) -> "Gesture":
        angle = rotation_deg(pose, flat)
        if angle < MIN_GESTURE_DEG:
            raise ValueError(f"Tilt measured only {angle:.1f} deg. Try a larger tilt.")
        return cls(direction(pose, flat), angle)


@dataclass(frozen=True)
class Calibration:
    flat: Quaternion
    toe: Gesture
    heel: Gesture

    def __post_init__(self) -> None:
        if dot(self.toe.axis, self.heel.axis) > -0.5:
            raise ValueError("Toe and heel did not rotate in opposing directions. Recheck the box orientation.")

    @cached_property
    def gesture_axis(self) -> Quaternion:
        # The difference keeps the opposing tilt and cancels any shared offset.
        return unit(tuple(toe - heel for toe, heel in zip(self.toe.axis, self.heel.axis)))

    def classify(self, q: Quaternion) -> tuple[str, float]:
        angle = rotation_deg(q, self.flat)
        if angle <= NEUTRAL_DEG:
            return "NEUTRAL", angle
        alignment = dot(direction(q, self.flat), self.gesture_axis)
        if alignment >= MIN_DIRECTION_COSINE and angle >= self.toe.angle_deg / 2:
            return "TOE_UP", angle
        if alignment <= -MIN_DIRECTION_COSINE and angle >= self.heel.angle_deg / 2:
            return "HEEL_UP", angle
        return "UNCONFIRMED", angle
