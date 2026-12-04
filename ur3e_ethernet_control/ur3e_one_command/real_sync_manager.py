#!/usr/bin/env python3
"""Process supervisor for the user's proven UR3e CB3 real->Gazebo+RViz setup.

Uses existing launch and ROS nodes without changing workspace config or commanding
physical robot motion. Run via start_real_sync.sh (sources ROS and mesh resources).
"""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def check(command, timeout=8):
    try:
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=timeout, check=False)
    except (subprocess.TimeoutExpired, OSError):
        return None


def main():
    ap = argparse.ArgumentParser(description='Start CB3 GUI, RTDE bridge, Gazebo+RViz, and real->Gazebo mirror')
    ap.add_argument('--ip', default='192.168.50.10')
    ap.add_argument('--hz', type=int, default=25, help='RTDE bridge Hz')
    ap.add_argument('--ready-timeout', type=int, default=180, help='Seconds to wait for Gazebo controller')
    args = ap.parse_args()

    ws = Path(os.environ.get('UR3E_WS', str(Path.home() / 'ur3e_ws')))
    root = ws / 'src' / 'ur3e_ethernet_control'
    monitor = root / 'ur3e_real_monitor'
    paths = [root / 'ur_cb3_control_gui.py', root / 'ur_cb3_joint_bridge.py',
             monitor / 'real_to_gazebo.py']
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print('ERROR: Missing required files:\n' + '\n'.join(missing), file=sys.stderr)
        return 2
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        print('ERROR: Desktop session missing (DISPLAY/WAYLAND_DISPLAY). Run in a Jetson graphical terminal.', file=sys.stderr)
        return 2

    # Avoid silently taking over an already-running simulation/RTDE bridge.
    nodes = check(['ros2', 'node', 'list'], timeout=8)
    existing = set(nodes.stdout.splitlines()) if nodes else set()
    conflicts = sorted(n for n in existing if n in {
        '/ur_cb3_joint_bridge', '/ur3e_real_to_gazebo', '/controller_manager',
        '/robot_state_publisher', '/gz_ros2_control'
    })
    if conflicts:
        print('ERROR: Existing ROS nodes detected; stop the old launch/RTDE bridge first: '
              + ', '.join(conflicts), file=sys.stderr)
        return 2

    logdir = ws / 'log' / 'real_sync'
    logdir.mkdir(parents=True, exist_ok=True)
    procs = []
    stopping = False

    def start(name, cmd):
        logfile = open(logdir / f'{name}.log', 'a', buffering=1)
        logfile.write(f'\n===== START {time.strftime("%Y-%m-%d %H:%M:%S")} =====\n')
        # New group ensures Gazebo/RViz/ros2 launch children can be stopped together.
        proc = subprocess.Popen(cmd, cwd=str(ws), stdout=logfile, stderr=subprocess.STDOUT,
                                start_new_session=True, env=os.environ.copy())
        logfile.close()
        procs.append((name, proc))
        print(f'[START] {name}: PID {proc.pid} | {logdir / (name + ".log")}', flush=True)
        return proc

    def stop_all():
        nonlocal stopping
        if stopping:
            return
        stopping = True
        print('\n[STOP] Stopping this session (does not power off or send motion commands to CB3)...', flush=True)
        for name, proc in reversed(procs):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 12
        for name, proc in reversed(procs):
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.2)
        for name, proc in reversed(procs):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        print('[STOP] Session ended. GUI, RTDE and Gazebo log files retained.', flush=True)

    def on_signal(sig, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    try:
        start('gui', [sys.executable, str(root / 'ur_cb3_control_gui.py')])
        start('rtde', [sys.executable, str(root / 'ur_cb3_joint_bridge.py'),
                       '--ip', args.ip, '--hz', str(args.hz)])
        start('gazebo', ['ros2', 'launch', 'ur3e_gazebo', 'simulation.launch.py'])

        print('[WAIT] Gazebo+RViz launching. Waiting for active joint_trajectory_controller...', flush=True)
        end = time.monotonic() + args.ready_timeout
        while time.monotonic() < end:
            for name, proc in procs:
                if proc.poll() is not None:
                    print(f'ERROR: {name} exited with status {proc.returncode}. Log: {logdir / (name + ".log")}', file=sys.stderr)
                    return 1
            status = check(['ros2', 'control', 'list_controllers'], timeout=5)
            if status and any(('joint_trajectory_controller' in line and 'active' in line.split())
                              for line in status.stdout.splitlines()):
                topic = check(['ros2', 'topic', 'info', '/joint_trajectory_controller/joint_trajectory'], timeout=5)
                if topic and 'Subscription count: 1' in topic.stdout:
                    print('[READY] Gazebo trajectory controller active and subscribed.', flush=True)
                    break
            time.sleep(2)
        else:
            print(f'ERROR: Gazebo controller did not become ready within {args.ready_timeout}s. '
                  f'See {logdir / "gazebo.log"}', file=sys.stderr)
            return 1

        # Controller is active; the mirror itself ignores all-zero/stale RTDE and never commands the real CB3.
        start('mirror', [sys.executable, str(monitor / 'real_to_gazebo.py')])
        print('\n[RUNNING] GUI + RTDE + Gazebo + RViz + real->Gazebo mirror.', flush=True)
        print('Robot Power On / Brake Release remain manual in GUI. No MoveIt Execute or simulated Pick & Place.', flush=True)
        print('Ctrl+C here stops all processes started by this script. Logs:', logdir, flush=True)
        while True:
            for name, proc in procs:
                if proc.poll() is not None:
                    print(f'ERROR: {name} exited ({proc.returncode}). See {logdir / (name + ".log")}', file=sys.stderr)
                    return 1
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        stop_all()


if __name__ == '__main__':
    sys.exit(main())
