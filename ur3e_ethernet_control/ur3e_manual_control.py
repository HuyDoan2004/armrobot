#!/usr/bin/env python3
"""Conservative CB3 Ethernet single-step joint jogging + capture of a USER home.

Does not replace robot zero, does not perform collision checking, does not auto-return Home.
Requires existing read-only ur3e_rtde.py in same folder.
"""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

import yaml
from ur3e_rtde import RTDEClient

JOINT_NAMES = ('shoulder_pan_joint','shoulder_lift_joint','elbow_joint',
               'wrist_1_joint','wrist_2_joint','wrist_3_joint')
ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / 'config' / 'ur3_control.yaml'


def load_config(path):
    with path.open(encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or 'robot' not in cfg or 'jog' not in cfg:
        raise ValueError('Invalid config YAML')
    return cfg


def sample_once(ip, hz=25):
    with RTDEClient(ip, frequency=hz, timeout=4) as client:
        version = client.start()
        sample = next(client.samples(count=1))
    if version[0] != 3:
        raise RuntimeError(f'Expected CB3 controller, received {version}')
    if len(sample['actual_q']) != 6:
        raise RuntimeError('Invalid actual_q length')
    return sample


def deg(q):
    return [round(math.degrees(x), 4) for x in q]


def status_line(s):
    print('Joints (degrees, raw RTDE, NOT normalized):')
    for i, value in enumerate(deg(s['actual_q']), 1):
        print(f'  J{i} {JOINT_NAMES[i-1]:24s}: {value:+.4f}')
    print('robot_mode:', s['robot_mode'], 'safety_status:', s['safety_status'],
          'runtime_state:', s['runtime_state'])
    print('speed slider:', round(100 * s['target_speed_fraction'], 2), '%',
          'speed_scaling:', round(s['speed_scaling'], 4))


def ready(s, require_idle=True):
    if s['robot_mode'] != 7 or s['safety_status'] != 1:
        raise RuntimeError('Robot not RUNNING / safety not NORMAL; no motion allowed')
    if require_idle and s['runtime_state'] != 1:
        raise RuntimeError('Another program appears active; refusing to override')
    if any(not math.isfinite(x) for x in s['actual_q'] + s['actual_qd']):
        raise RuntimeError('Nonfinite RTDE state')
    if max(abs(x) for x in s['actual_qd']) > math.radians(0.15):
        raise RuntimeError('Robot is moving; wait for full stop')


def dashboard(ip, command):
    with socket.create_connection((ip, 29999), timeout=3.0) as sock:
        sock.settimeout(3.0)
        sock.recv(1024)  # banner
        sock.sendall((command + '\n').encode('ascii'))
        return sock.recv(1024).decode('utf-8', 'replace').strip()


def send_script(ip, script):
    with socket.create_connection((ip, 30002), timeout=3.0) as sock:
        sock.sendall(script.encode('utf-8'))


def save_home(s, path, ip):
    ready(s)
    if path.exists():
        print('Existing Home:', path)
        if input('Replace saved Home? type REPLACE: ').strip() != 'REPLACE':
            print('Cancelled')
            return
    data = {'robot_ip': ip, 'controller': 'CB3',
            'saved_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'joint_names': list(JOINT_NAMES), 'joints_rad': list(s['actual_q']),
            'joints_deg_display': deg(s['actual_q']),
            'note': 'User-defined joint Home only, NOT hardware zero / UR factory Home'}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)
    print('HOME SAVED:', path)
    print('No motion commanded.')


def monitor_move(ip, joint_idx, goal, cfg):
    timeout = float(cfg['jog']['timeout_s'])
    tolerance = math.radians(float(cfg['jog']['goal_tolerance_deg']))
    start = time.monotonic()
    reached_since = None
    saw_motion = False
    try:
        with RTDEClient(ip, frequency=25, timeout=4) as rtde:
            rtde.start()
            for s in rtde.samples(count=0):
                if s['robot_mode'] != 7 or s['safety_status'] != 1:
                    raise RuntimeError('Robot mode/safety changed during jog')
                err = abs(s['actual_q'][joint_idx] - goal)
                moving = max(abs(v) for v in s['actual_qd']) > math.radians(0.02)
                saw_motion |= moving
                if err <= tolerance and not moving:
                    if reached_since is None:
                        reached_since = time.monotonic()
                    if time.monotonic() - reached_since >= 0.4:
                        print('Goal reached (RTDE tolerance); motion observed:', saw_motion)
                        status_line(s)
                        return
                else:
                    reached_since = None
                if time.monotonic() - start > timeout:
                    raise TimeoutError('Jog completion timeout')
    except (Exception, KeyboardInterrupt):
        # Dashboard stop is a best-effort stop, not a safety-rated E-stop.
        try:
            print('ABORT: Dashboard stop:', dashboard(ip, 'stop'), file=sys.stderr)
        except Exception as e:
            print(f'ABORT: Dashboard stop failed: {e}; use physical E-stop if needed', file=sys.stderr)
        raise


def main():
    p = argparse.ArgumentParser(description='CB3 manual single joint jogging and user Home capture')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--ip', help='Override configured controller IP')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('status')
    sub.add_parser('save-home')
    sub.add_parser('show-home')
    sub.add_parser('stop', help='Request dashboard program stop (NOT emergency stop)')
    jog = sub.add_parser('jog', help='One relative single-joint step, default preview')
    jog.add_argument('--joint', required=True, choices=[f'J{i}' for i in range(1,7)])
    jog.add_argument('--direction', required=True, choices=['+','-'])
    jog.add_argument('--step-deg', type=float, default=None)
    jog.add_argument('--execute', action='store_true', help='Allow motion after interactive confirmation')
    args = p.parse_args()
    cfg = load_config(args.config)
    ip = args.ip or str(cfg['robot']['ip'])
    home_file = ROOT / cfg['robot'].get('home_file', 'config/home.json')
    if args.cmd == 'show-home':
        if not home_file.exists():
            print('No user-defined Home saved yet:', home_file)
            return 0
        print(home_file.read_text(encoding='utf-8'))
        return 0
    if args.cmd == 'stop':
        print('Dashboard STOP response:', dashboard(ip, 'stop'))
        return 0
    s = sample_once(ip)
    if args.cmd == 'status':
        status_line(s)
        return 0
    if args.cmd == 'save-home':
        status_line(s)
        save_home(s, home_file, ip)
        return 0
    if args.cmd == 'jog':
        ready(s)
        if str(cfg['robot'].get('controller', '')).upper() != 'CB3':
            raise RuntimeError('Config controller must explicitly be CB3')
        index = int(args.joint[1]) - 1
        step = float(args.step_deg if args.step_deg is not None else cfg['jog']['default_step_deg'])
        MAX_ALLOWED_STEP = 1.0  # hard-coded pilot limit, cannot be raised via YAML
        if not math.isfinite(step) or not 0 < step <= min(MAX_ALLOWED_STEP, float(cfg['jog']['max_step_deg'])):
            raise ValueError('Invalid jog step: must be >0 and <= configured max (hard cap 1 degree)')
        vel = float(cfg['jog']['velocity_rad_s'])
        acc = float(cfg['jog']['acceleration_rad_s2'])
        if not (0 < vel <= 0.15 and 0 < acc <= 0.3):
            raise ValueError('Speed/acceleration outside pilot caps')
        direction = 1 if args.direction == '+' else -1
        q = list(s['actual_q'])
        q[index] += math.radians(step * direction)
        if not math.isfinite(q[index]):
            raise ValueError('Invalid target')
        print('Current joint:', args.joint, '%.4f deg' % math.degrees(s['actual_q'][index]))
        print('Target joint: ', args.joint, '%.4f deg' % math.degrees(q[index]))
        print('Change:', f'{direction*step:+.4f} deg; URScript movej velocity={vel} rad/s acceleration={acc} rad/s^2')
        script = ('def jetson_manual_jog():\n'
                  '  movej([' + ', '.join(f'{v:.9f}' for v in q) + f'], a={acc:.6f}, v={vel:.6f}, t=0, r=0)\n'
                  'end\n')
        print('\nURScript PREVIEW:\n' + script)
        if not args.execute:
            print('PREVIEW ONLY. Add --execute to enable one manual step.')
            return 0
        print('CAUTION: No collision or joint-limit validation against the real cell.')
        print('Verify free space, correct payload/TCP, no people nearby, E-stop accessible.')
        print('Speed slider is currently:', round(100*s['target_speed_fraction'],2), '%')
        if input(f'Type MOVE {args.joint} {args.direction}{step:g} to execute: ').strip() != f'MOVE {args.joint} {args.direction}{step:g}':
            print('Cancelled')
            return 0
        # Repeat safety/idle check immediately before issuing a command.
        s2 = sample_once(ip)
        ready(s2)
        if max(abs(a-b) for a,b in zip(s2['actual_q'], s['actual_q'])) > math.radians(0.1):
            raise RuntimeError('Robot moved since preview. Restart jog command.')
        if not 0 < s2['target_speed_fraction'] <= 0.05:
            raise RuntimeError('For initial pilot, slider must be above 0% and <=5%')
        # Keep accurate q for unchanged joints, from fresh sample.
        q = list(s2['actual_q'])
        q[index] += math.radians(step*direction)
        script = ('def jetson_manual_jog():\n'
                  '  movej([' + ', '.join(f'{v:.9f}' for v in q) + f'], a={acc:.6f}, v={vel:.6f}, t=0, r=0)\n'
                  'end\n')
        send_script(ip, script)
        print('Sent URScript. Watching RTDE. Ctrl+C triggers best-effort Dashboard stop.')
        monitor_move(ip, index, q[index], cfg)
        return 0
    raise ValueError('Invalid command')


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, TimeoutError, KeyboardInterrupt) as exc:
        print('STOP / ERROR:', exc, file=sys.stderr)
        sys.exit(2)
