"""Run a deterministic demonstration with synthetic signals."""

import argparse
import sys
from pathlib import Path
from typing import Iterator, TextIO

from .controller import SimulationController
from .logger import CsvTrace
from .samples import Frame, Sample


def demo_frames() -> Iterator[Frame]:
    for now in range(0, 2050, 50):
        pitch, envelope = 0.0, 0.1
        if 100 <= now < 650:
            pitch, envelope = 25.0, 0.65
        elif 850 <= now < 1600:
            pitch = -25.0
        yield Frame(
            now_ms=now,
            pitch_deg=Sample(pitch, now),
            emg_envelope=Sample(envelope if now != 1450 else None, now, now != 1450),
            tension_n=Sample(4.0, now),
            arm_pressed=now in (0, 1750, 1950),
            reset_pressed=now == 1650,
        )


def run_demo(stream: TextIO) -> None:
    controller = SimulationController()
    trace = CsvTrace(stream)
    for frame in demo_frames():
        trace.write(frame, controller.tick(frame))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Create a trace file instead of writing to stdout.")
    args = parser.parse_args()
    if args.csv is None:
        run_demo(sys.stdout)
    else:
        with args.csv.open("x", encoding="utf-8", newline="") as stream:
            run_demo(stream)


if __name__ == "__main__":
    main()
