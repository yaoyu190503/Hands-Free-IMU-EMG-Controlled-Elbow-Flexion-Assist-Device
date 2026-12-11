"""Read the current blue-box USB serial firmware and display bench gestures."""

import argparse
import os
import random
from pathlib import Path
import select
import shutil
import sys
import time

from .imu_pose import (
    NEUTRAL_DEG, Calibration, Gesture, Quaternion, Reading, held_pose,
    parse_reading, rotation_deg,
)
from .imu_validation import BenchLog, run_folder

POSES = (
    "FLAT: place the box flat.",
    "TOE_UP: lift the toe end.",
    "FLAT: return to the same flat position.",
    "HEEL_UP: lift the heel end.",
    "FLAT: return to the same flat position.",
)
FRESH_S = 0.5
HOLD_S = 1.25
CONFIRM_S = 0.25
FIRMWARE_FAULTS = (b"failed to find bno08x", b"i2c address not found", b"sensor was reset")
BOOT_MESSAGES = (b"esp-rom:", b"adafruit bno08x test!")


class Monitor:
    def __init__(self) -> None:
        self.generation = -1
        self.reset("Waiting for numeric IMU data.")

    def reset(self, message: str) -> None:
        self.generation += 1
        self.reset_reason = message
        self.last = None
        self.last_at = 0.0
        self.samples: list[Quaternion] = []
        self.end_at = None
        self.step = 0
        self.flat = None
        self.toe = None
        self.pending = None
        self.calibration = None
        self.candidate = None
        self.candidate_at = 0.0
        self.message = message
        self.hold_error = None

    def see(self, reading: Reading, now: float) -> None:
        if self.last is not None:
            if now - self.last_at > FRESH_S:
                self.reset("IMU stream resumed after a gap. Recalibrate.")
            elif reading.tick < self.last.tick:
                self.reset("Device timestamps restarted. Recalibrate.")
            elif reading.tick == self.last.tick:
                return
        self.last, self.last_at = reading, now
        if self.end_at is not None and now <= self.end_at:
            self.samples.append(reading.quaternion)

    def start_hold(self, now: float) -> None:
        if self.calibration is not None or self.end_at is not None:
            return
        if self.last is None or now - self.last_at > FRESH_S:
            self.message = "No current IMU data. Wait for the stream to recover."
            return
        self.samples.clear()
        self.hold_error = None
        self.end_at = now + HOLD_S
        self.message = "Sampling. Keep still."

    def finish_hold(self) -> None:
        self.end_at = None
        try:
            q = held_pose(self.samples)
            if self.step == 0:
                self.flat = q
            elif self.step in (2, 4):
                angle = rotation_deg(q, self.flat)
                if angle > NEUTRAL_DEG:
                    raise ValueError(f"Flat position is {angle:.1f} deg from the initial reference. Try again.")
                if self.step == 4:
                    self.calibration = self.pending
            elif self.step == 1:
                self.toe = Gesture.from_pose(q, self.flat)
            else:
                heel = Gesture.from_pose(q, self.flat)
                self.pending = Calibration(self.flat, self.toe, heel)
        except ValueError as error:
            self.hold_error = str(error)
            return
        self.step += 1
        self.message = "Calibration complete." if self.calibration else "Pose saved."

    def status(self, now: float) -> str:
        if self.last is not None and now - self.last_at > FRESH_S:
            self.reset("IMU stream timed out. Recalibrate after reconnecting.")
        if self.last is None:
            return f"NO_IMU_DATA | {self.message}"
        if self.end_at is not None and now >= self.end_at:
            self.finish_hold()
        if self.calibration is None:
            if self.end_at is not None:
                return f"CALIBRATING {self.step + 1}/{len(POSES)} | {self.message}"
            angle = f" | From flat: {rotation_deg(self.last.quaternion, self.flat):.1f} deg" if self.flat else ""
            instruction = self.hold_error or (POSES[self.step] + angle)
            return f"CALIBRATION {self.step + 1}/{len(POSES)} | {instruction}"

        pose, angle = self.classification(now)
        return f"{pose:<12} | From flat: {angle:5.1f} deg"

    def classification(self, now: float) -> tuple[str, float | None]:
        if self.last is None:
            return "NO_IMU_DATA", None
        if self.calibration is None:
            return "CALIBRATION", None
        pose, angle = self.calibration.classify(self.last.quaternion)
        if pose != self.candidate:
            self.candidate, self.candidate_at = pose, now
        if pose in ("TOE_UP", "HEEL_UP") and now - self.candidate_at < CONFIRM_S:
            pose = "UNCONFIRMED"
        return pose, angle


def open_port(device: str) -> int:
    import termios
    import tty

    fd = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attrs = termios.tcgetattr(fd)
        tty.cfmakeraw(attrs)
        attrs[2] = (attrs[2] | termios.CLOCAL | termios.CREAD) & ~termios.HUPCL
        attrs[4:6] = [termios.B115200, termios.B115200]
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    except BaseException:
        os.close(fd)
        raise
    return fd


def run(device: str, probe: bool, log: BenchLog | None = None) -> int:
    monitor = Monitor()
    fd = None
    buffer = b""
    retry_at = draw_at = 0.0
    start = time.monotonic()
    stop_at = start + 8.0 if probe else float("inf")
    previous = None
    if not probe:
        print(f"IMU monitor ({device})")
        print("Enter: sample | r + Enter: recalibrate | q + Enter: quit")
        if log is not None:
            print(f"Saving session to {log.root.resolve()}")
            if log.trials is not None:
                print("After calibration, return flat between trials and confirm each prompted pose.")
    try:
        while (now := time.monotonic()) < stop_at:
            if fd is None and now >= retry_at:
                try:
                    fd = open_port(device)
                except OSError as error:
                    monitor.message = f"Waiting for {device} ({error.strerror or error})."
                    retry_at = now + 0.75
            watched = [] if probe else [sys.stdin]
            if fd is not None:
                watched.append(fd)
            ready, _, _ = select.select(watched, [], [], 0.05)
            if fd is not None and fd in ready:
                try:
                    data = os.read(fd, 32768)
                    if not data:
                        raise OSError("Serial connection closed")
                except BlockingIOError:
                    data = None
                except OSError:
                    os.close(fd)
                    fd = None
                    buffer = b""
                    retry_at = now + 0.5
                    monitor.reset("USB serial disconnected. Waiting for the device.")
                    data = None
                if data:
                    *lines, buffer = (buffer + data).split(b"\n")
                    buffer = buffer[-4096:]
                    for line in lines:
                        reading = parse_reading(line)
                        if reading:
                            received = time.monotonic()
                            was_reading = monitor.last is not None
                            generation = monitor.generation
                            monitor.see(reading, received)
                            if log is not None:
                                log.sync(received - start, monitor.generation, monitor.calibration, monitor.reset_reason)
                                if monitor.last is reading:
                                    if not was_reading or generation != monitor.generation:
                                        log.event(received - start, "data_available", reading.tick)
                                    pose, angle = monitor.classification(received)
                                    log.sample(received - start, reading, pose, angle)
                            if probe:
                                print(f"Read IMU sample on {device}: tick={reading.tick}, q={reading.quaternion}")
                                return 0
                        else:
                            lower = line.lower()
                            if any(marker in lower for marker in FIRMWARE_FAULTS):
                                monitor.reset("IMU firmware error: " + line.decode(errors="replace").strip())
                            elif any(marker in lower for marker in BOOT_MESSAGES):
                                monitor.reset("Device rebooted. Waiting for numeric data.")
                            if log is not None:
                                log.sync(time.monotonic() - start, monitor.generation,
                                         monitor.calibration, monitor.reset_reason)
            if not probe and sys.stdin in ready:
                line = sys.stdin.readline()
                command = line.strip().lower()
                if not line or command == "q":
                    return 0
                if command == "r":
                    last, stamp = monitor.last, monitor.last_at
                    monitor.reset("Calibration reset.")
                    monitor.last, monitor.last_at = last, stamp
                elif not command:
                    pressed_at = time.monotonic()
                    if (log is not None and log.trials is not None and monitor.calibration is not None
                            and pressed_at - monitor.last_at <= FRESH_S):
                        log.start_trial(pressed_at - start)
                    else:
                        monitor.start_hold(pressed_at)
            if not probe and now >= draw_at:
                display_at = time.monotonic()
                message = monitor.status(display_at)
                if log is not None:
                    log.sync(display_at - start, monitor.generation, monitor.calibration, monitor.reset_reason)
                    if log.stop_reason:
                        print(f"\n{log.stop_reason}")
                        return 1
                    if log.trials is not None and monitor.calibration is not None:
                        log.update_trials(display_at - start)
                        if not log.trials.target:
                            _, passed = log.trials.summary()
                            verdict = "PASS" if passed else "BELOW TARGET"
                            print(f"\n30-pose validation {verdict}. See {log.root / 'summary.md'}.")
                            return 0 if passed else 1
                        message = log.status()
                width = max(1, shutil.get_terminal_size((80, 24)).columns - 1)
                display = message[:width]
                if display != previous:
                    print(f"\r\x1b[2K{display}", end="", flush=True)
                    previous = display
                draw_at = now + 0.12
        print(monitor.message, file=sys.stderr)
        return 1
    finally:
        if fd is not None:
            os.close(fd)
        if log is not None:
            log.event(time.monotonic() - start, "session_end", monitor.reset_reason if log.stop_reason else "")
        if not probe:
            print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="USB serial device path")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--probe", action="store_true", help="Check for a numeric IMU sample and exit")
    modes.add_argument("--record", action="store_true", help="Save a freeform session to runs/")
    modes.add_argument("--validate", action="store_true", help="Save and score 30 prompted poses")
    parser.add_argument("--seed", type=int, help="Reuse a pose order with --validate")
    args = parser.parse_args()
    if args.seed is not None and not args.validate:
        parser.error("--seed requires --validate.")
    if sys.platform not in ("darwin", "linux"):
        parser.error("Live USB serial is available on macOS and Linux.")
    if not args.probe and not sys.stdin.isatty():
        parser.error("Open a terminal to use interactive calibration.")
    if args.port is None:
        pattern = "cu.usbmodem*" if sys.platform == "darwin" else "ttyACM*"
        ports = list(Path("/dev").glob(pattern))
        if len(ports) != 1:
            parser.error(f"Found {len(ports)} matching USB devices. Connect one or specify --port.")
        args.port = str(ports[0])
    try:
        if args.record or args.validate:
            seed = args.seed
            if args.validate and seed is None:
                seed = random.SystemRandom().randrange(2**32)
            with BenchLog(run_folder(Path("runs")), seed) as log:
                return run(args.port, args.probe, log)
        return run(args.port, args.probe)
    except KeyboardInterrupt:
        return 130
    except OSError as error:
        print(f"Could not run the IMU monitor: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
