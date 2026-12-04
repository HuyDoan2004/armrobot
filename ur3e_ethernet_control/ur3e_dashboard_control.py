
#!/usr/bin/env python3
"""Dashboard interface for Universal Robots CB3 / PolyScope 3.13."""

import argparse
import socket
import time

ROBOT_IP = "192.168.50.10"
PORT = 29999


def dashboard(command):
    with socket.create_connection((ROBOT_IP, PORT), timeout=3) as sock:
        sock.settimeout(5)
        sock.recv(1024)  # Connection banner
        sock.sendall((command + "\n").encode("ascii"))
        return sock.recv(4096).decode(
            "ascii", errors="replace"
        ).strip()


def status():
    mode = dashboard("robotmode")
    safety = dashboard("safetymode")
    program = dashboard("programState")

    print("Robot:", mode)
    print("Safety:", safety)
    print("Program:", program)
    return mode, safety, program


def initialize():
    mode, safety, program = status()

    if "NORMAL" not in safety.upper():
        raise RuntimeError("Safety not NORMAL; initialization blocked")

    if "PLAYING" in program.upper():
        raise RuntimeError("Program currently running")

    if mode == "Robotmode: RUNNING":
        print("Robot already RUNNING; no commands sent.")
        return

    if mode not in ("Robotmode: POWER_OFF", "Robotmode: IDLE"):
        raise RuntimeError(f"Unexpected robot mode: {mode}")

    print("\nWARNING: Brake release may cause robot movement.")
    print("Verify workspace clearance, payload and accessible E-stop.")
    if input("Type RELEASE BRAKES to continue: ").strip() != "RELEASE BRAKES":
        print("Cancelled.")
        return

    if mode == "Robotmode: POWER_OFF":
        print("Power:", dashboard("power on"))
        time.sleep(2)

    mode, safety, _ = status()
    if "NORMAL" not in safety.upper():
        raise RuntimeError("Safety changed; initialization stopped")

    if mode == "Robotmode: IDLE":
        print("Brakes:", dashboard("brake release"))

    time.sleep(2)
    print("\nFinal status:")
    status()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("status", "initialize"))
    args = parser.parse_args()

    if args.command == "status":
        status()
    else:
        initialize()
