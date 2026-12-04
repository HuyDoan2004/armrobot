#!/usr/bin/env python3
"""UR3e Ethernet protocol phase 1: diagnostics and read-only RTDE telemetry."""
import argparse
import csv
import json
import math
import socket
import sys
from pathlib import Path
from ur3e_rtde import RTDEClient, RTDEError, FIELDS

PORTS = {29999:'Dashboard', 30001:'Primary/URScript', 30002:'Secondary/URScript', 30004:'RTDE'}

def probe(host, timeout):
    for port, label in PORTS.items():
        try:
            with socket.create_connection((host, port), timeout=timeout):
                print(f'OPEN   {port:5d}  {label}')
        except OSError as e:
            print(f'CLOSED {port:5d}  {label}: {e}')

def print_sample(sample):
    joints = [round(math.degrees(x), 3) for x in sample['actual_q']]
    speeds = [round(math.degrees(x), 3) for x in sample['actual_qd']]
    print('t={:.3f} | joints_deg={} | velocity_deg_s={} | speed_scaling={:.4f} | target_speed_fraction={:.4f} | runtime_state={} | mode={} | safety={}'.format(
        sample['timestamp'], joints, speeds, sample['speed_scaling'],
        sample['target_speed_fraction'], sample['runtime_state'],
        sample['robot_mode'], sample['safety_status']))

def main():
    parser = argparse.ArgumentParser(description='UR3e Ethernet read-only RTDE monitor')
    parser.add_argument('--ip', required=True, help='IP address of UR3e controller or URSim')
    parser.add_argument('--probe', action='store_true', help='Test TCP ports without sending commands')
    parser.add_argument('--read', action='store_true', help='Subscribe to read-only RTDE outputs')
    parser.add_argument('--count', type=int, default=100, help='Number of samples, 0 = until Ctrl+C')
    parser.add_argument('--hz', type=float, default=25.0)
    parser.add_argument('--timeout', type=float, default=4.0)
    parser.add_argument('--csv', type=Path, help='Optional CSV path')
    a = parser.parse_args()
    if not (a.probe or a.read):
        parser.error('Choose --probe or --read')
    if a.count < 0:
        parser.error('--count must be >= 0')
    if a.probe:
        probe(a.ip, a.timeout)
    if not a.read:
        return
    fh = None
    try:
        if a.csv:
            a.csv.parent.mkdir(parents=True, exist_ok=True)
            fh = a.csv.open('w', newline='', encoding='utf-8')
            writer = csv.writer(fh)
            writer.writerow(['timestamp'] + [f'{name}_{i}' for name in FIELDS if name != 'timestamp'
                                                  for i in (range(6) if name in ('actual_q','actual_qd','target_q','target_qd','actual_TCP_pose','actual_TCP_speed') else (0,))])
        else:
            writer = None
        with RTDEClient(a.ip, frequency=a.hz, timeout=a.timeout) as client:
            version = client.start()
            print(f'RTDE v2 CONNECTED | URControl version={version} | requested_hz={a.hz}')
            print('Read-only monitoring. Ctrl+C to stop.')
            for sample in client.samples(a.count):
                print_sample(sample)
                if writer:
                    record = [sample['timestamp']]
                    for name in FIELDS[1:]:
                        value = sample[name]
                        record.extend(value if isinstance(value, list) else [value])
                    writer.writerow(record)
    except KeyboardInterrupt:
        print('\nStopped by user')
    except (OSError, RTDEError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2
    finally:
        if fh:
            fh.close()
            print(f'CSV saved: {a.csv}')
    return 0

if __name__ == '__main__':
    sys.exit(main())
