"""Write a replayable snapshot of each synthetic input and controller result."""

import csv
from typing import TextIO

from .controller import Step
from .samples import Frame


class CsvTrace:
    def __init__(self, stream: TextIO) -> None:
        self.writer = csv.writer(stream)
        self.writer.writerow([
            "now_ms", "pitch_deg", "pitch_at_ms", "pitch_healthy",
            "emg_envelope", "emg_at_ms", "emg_healthy",
            "tension_n", "tension_at_ms", "tension_healthy",
            "arm_pressed", "reset_pressed", "emergency_stop", "travel_limit_hit",
            "state", "command", "reel_in_mm", "fault",
        ])

    def write(self, frame: Frame, step: Step) -> None:
        row = [frame.now_ms]
        for sample in (frame.pitch_deg, frame.emg_envelope, frame.tension_n):
            row.extend((sample.value, sample.at_ms, sample.healthy))
        row.extend((
            frame.arm_pressed, frame.reset_pressed, frame.emergency_stop,
            frame.travel_limit_hit, step.state.name, step.command.name,
            step.reel_in_mm, step.fault.name if step.fault else "",
        ))
        self.writer.writerow(row)
