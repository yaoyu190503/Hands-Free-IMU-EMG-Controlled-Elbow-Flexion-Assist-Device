"""Run the unloaded IMU-to-STS3215 test with the matching bench firmware."""

import argparse
import os
import select
import sys
import time

from .imu_monitor import BOOT_MESSAGES, FIRMWARE_FAULTS, Monitor, open_port
from .imu_pose import parse_reading

BANNER = "READY IMU_SERVO_BENCH 1"
FRESH_S = 0.18
HEARTBEAT_S = 0.05
ARM_WINDOW_S = 45.0
POSE_CODES = {"NEUTRAL": "N", "TOE_UP": "T", "HEEL_UP": "H", "UNCONFIRMED": "U"}


class SerialLines:
    def __init__(self, fd):
        self.fd = fd
        self.partial = b""

    def read(self):
        try:
            data = os.read(self.fd, 8192)
        except BlockingIOError:
            return []
        if not data:
            raise OSError("USB serial disconnected")
        *lines, self.partial = (self.partial + data).split(b"\n")
        if len(self.partial) > 4096:
            raise OSError("USB serial line exceeded the receive limit")
        return lines

    def send(self, command):
        payload = (command + "\n").encode("ascii")
        if os.write(self.fd, payload) != len(payload):
            raise OSError("Incomplete USB command")


def current_pose(monitor, now):
    if monitor.calibration is None or monitor.last is None or now - monitor.last_at > FRESH_S:
        return None
    pose, _ = monitor.classification(now)
    return POSE_CODES[pose]


def run(imu, board):
    monitor = Monitor()
    arm_until = 0.0
    arm_generation = -1
    last_pose = None
    pose_sent_at = 0.0
    last_display = ""
    board_ready = False
    hello_at = 0.0
    started_at = time.monotonic()

    def report(message):
        print(f"{time.monotonic() - started_at:7.2f}s {message}", flush=True)

    def halt(reason):
        nonlocal arm_until
        arm_until = 0.0
        board.send("HALT")
        report(reason)

    report("Enter: sample | r: recalibrate | a: arm with the foot flat | x: stop | q: quit")
    try:
        while True:
            ready, _, _ = select.select([imu.fd, board.fd, sys.stdin], [], [], 0.02)
            if imu.fd in ready:
                for line in imu.read():
                    reading = parse_reading(line)
                    if reading is not None:
                        monitor.see(reading, time.monotonic())
                    elif any(marker in line.lower() for marker in (*FIRMWARE_FAULTS, *BOOT_MESSAGES)):
                        monitor.reset("IMU firmware restarted or reported a sensor problem.")
            if board.fd in ready:
                for line in board.read():
                    reply = line.decode("ascii", errors="replace").strip()
                    if not reply:
                        continue
                    report(f"SERVO {reply}")
                    if reply == BANNER:
                        if arm_until:
                            halt("Driver restarted. Arm again only after checking the bench.")
                        board_ready = True
                    elif reply.endswith("torque_off=0"):
                        raise OSError("Torque release unconfirmed. Disconnect servo power.")
                    elif reply.startswith("FAULT ") or (
                        reply.startswith("STOP ") and reply.split()[1]
                        not in {"reason=target", "reason=neutral", "reason=pose_changed"}
                    ):
                        halt("Driver stopped. Arm again only after checking the bench.")

            now = time.monotonic()
            display = monitor.status(now)
            pose = current_pose(monitor, now)
            if arm_until and (now >= arm_until or monitor.generation != arm_generation or pose is None):
                halt("Arming window ended or current IMU data became unavailable.")
            if sys.stdin in ready:
                line = sys.stdin.readline()
                user_command = line.strip().lower()
                if not line or user_command == "q":
                    return
                if user_command == "x":
                    halt("Operator stop.")
                elif user_command == "r":
                    if arm_until:
                        halt("Operator stopped the driver for recalibration.")
                    last, stamp = monitor.last, monitor.last_at
                    monitor.reset("Calibration reset.")
                    monitor.last, monitor.last_at = last, stamp
                elif user_command == "a":
                    if not arm_until and board_ready and pose == "N":
                        board.send("ARM")
                        arm_generation = monitor.generation
                        arm_until = now + ARM_WINDOW_S
                        last_pose = None
                        report("Arming requested. Keep the foot flat until NEUTRAL_READY.")
                    else:
                        report("Arming requires a ready board and a calibrated, fresh, flat IMU.")
                elif not user_command:
                    monitor.start_hold(now)

            if not board_ready and now >= hello_at:
                board.send("HELLO")
                hello_at = now + 0.7
            if arm_until and (now - pose_sent_at >= HEARTBEAT_S or pose != last_pose):
                if pose != last_pose:
                    report(f"POSE {pose}")
                board.send(f"P {pose}")
                pose_sent_at, last_pose = now, pose
            display_state = display.split(" | ", 1)[0].strip()
            if display_state != last_display or monitor.hold_error:
                report(display)
                last_display = display_state
                monitor.hold_error = None
    finally:
        try:
            board.send("HALT")
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imu", required=True, help="IMU USB serial device")
    parser.add_argument("--servo", required=True, help="Servo driver USB serial device")
    args = parser.parse_args()
    if args.imu == args.servo:
        parser.error("The IMU and servo driver must use different USB ports.")
    try:
        import serial
    except ImportError:
        parser.error("The servo driver connection requires pyserial.")

    def usb_port(device):
        port = serial.Serial(baudrate=115200, timeout=0, exclusive=True)
        port.port = device
        port.dtr = False
        port.rts = False
        return port

    imu_fd = None
    try:
        imu_fd = open_port(args.imu)
        with usb_port(args.servo) as board:
            run(SerialLines(imu_fd), SerialLines(board.fileno()))
        return 0
    except KeyboardInterrupt:
        return 130
    except OSError as error:
        print(f"Bench stopped: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        if imu_fd is not None:
            os.close(imu_fd)


if __name__ == "__main__":
    raise SystemExit(main())
