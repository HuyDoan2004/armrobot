#!/usr/bin/env python3
"""UR CB3 MoveIt trajectory intake and opt-in joint-waypoint pilot executor.

Designed for ~/ur3e_ws/src/ur3e_ethernet_control/ alongside the existing
ur3e_manual_control.py (sample_once). Works with ROS 2 Humble, when available.

The existing real_sync.launch.py continues to mirror RTDE -> Gazebo.
The module validates MoveIt trajectories and can explicitly issue URScript
movej waypoint stages after operator confirmation. It is NOT a time-faithful
MoveIt trajectory follower or a tested CB3 FollowJointTrajectory driver.

Usage:
 python3 ur3e_real_executor.py --check-home
 python3 ur3e_real_executor.py --trajectory-json /path/to/trajectory.json
 python3 ur3e_real_executor.py --watch-moveit

Trajectory JSON format:
 {"joint_names": [six ROS names], "points": [
   {"positions": [six rad], "time_from_start": 0.1}, ...]}
Time values can also be ROS-style {"sec": 0, "nanosec": 100000000}.
"""
import argparse
import json
import math
import sys
import time
import socket
import yaml
from pathlib import Path

NAMES = (
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
)
TWO_PI = 2 * math.pi


def six(values, name):
    if not isinstance(values, (list, tuple)) or len(values) != 6:
        raise ValueError(f'{name} must contain exactly six values')
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) for v in values):
        raise ValueError(f'{name} contains a non-finite/non-numeric value')
    return [float(v) for v in values]


def load_home(path):
    d = json.loads(Path(path).expanduser().read_text(encoding='utf-8'))
    if d.get('controller') != 'CB3' or tuple(d.get('joint_names', ())) != NAMES:
        raise ValueError('HOME controller/joint mapping mismatch')
    home = six(d.get('joints_rad'), 'HOME joints_rad')
    if 'joints_deg_display' in d:
        deg = six(d['joints_deg_display'], 'HOME joints_deg_display')
        if max(abs(math.degrees(q) - v) for q, v in zip(home, deg)) > 0.01:
            raise ValueError('HOME rad/deg fields do not match')
    ip = d.get('robot_ip')
    if not isinstance(ip, str) or not ip.strip():
        raise ValueError('HOME robot_ip is absent')
    return ip, home


def read_rtde(ip):
    # Same read-only helper as existing GUI, imported lazily.
    from ur3e_manual_control import sample_once
    s = sample_once(ip)
    q = six(s.get('actual_q'), 'RTDE actual_q')
    velocities = s.get('actual_qd')
    if velocities is not None:
        velocities = six(velocities, 'RTDE actual_qd')
    return q, velocities, s


def closest_equivalent(angle, reference):
    """Change a simulated ±pi wrist angle to a nearby RAW CB3 revolution.

    Only a coordinate conversion for analysis; never approves joint limits or
    execution. Exact physical joint limits are verified separately by driver.
    """
    k = math.floor((reference - angle) / TWO_PI + 0.5)
    return angle + TWO_PI * k


def trajectory_seconds(t):
    if isinstance(t, dict):
        if not isinstance(t.get('sec'), int) or not isinstance(t.get('nanosec'), int):
            raise ValueError('Invalid sec/nanosec timestamp')
        if t['sec'] < 0 or not 0 <= t['nanosec'] < 1000000000:
            raise ValueError('Invalid sec/nanosec range')
        return float(t['sec']) + float(t['nanosec']) * 1e-9
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise ValueError('Invalid timestamp')
    return float(t)


def normalize_candidate(names, raw_points, live, start_tolerance_deg=2.0):
    if not isinstance(names, (list, tuple)) or len(names) != 6 or set(names) != set(NAMES):
        raise ValueError('Trajectory joint names must match six UR joints exactly')
    if not isinstance(raw_points, list) or len(raw_points) < 2:
        raise ValueError('Trajectory must have at least 2 points')
    order = [names.index(n) for n in NAMES]
    out = []
    last = list(live)
    last_time = -1.0
    for i, point in enumerate(raw_points):
        if not isinstance(point, dict):
            raise ValueError(f'Waypoint {i} must be an object')
        positions = six(point.get('positions'), f'Waypoint {i} positions')
        q = [positions[j] for j in order]
        # The simulation has only a wrapped wrist_3. Unwrap against RAW live J6
        # at first point; against previous physical-equivalent point afterwards.
        q[5] = closest_equivalent(q[5], last[5])
        t = trajectory_seconds(point.get('time_from_start'))
        if not math.isfinite(t) or t < 0 or (i > 0 and t <= last_time):
            raise ValueError(f'Waypoint {i} has non-increasing/invalid time')
        out.append({'time_from_start': t, 'positions_rad_raw_j6': q})
        last, last_time = q, t
    difference = [math.degrees(out[0]['positions_rad_raw_j6'][j] - live[j])
                  for j in range(6)]
    if max(abs(x) for x in difference) > start_tolerance_deg:
        raise ValueError('Trajectory start differs from LIVE robot by '
                         f'{max(abs(x) for x in difference):.3f} deg '
                         f'(limit {start_tolerance_deg:.3f} deg). '
                         'A previewed later stage is not executable from the current state.')
    travel = [0.0] * 6
    largest_step = [0.0] * 6
    for a, b in zip(out, out[1:]):
        for j in range(6):
            delta = abs(math.degrees(b['positions_rad_raw_j6'][j] -
                                     a['positions_rad_raw_j6'][j]))
            travel[j] += delta
            largest_step[j] = max(largest_step[j], delta)
    return out, travel, largest_step


def show_state(home, live, velocities, meta):
    print('RTDE connection: read-only; robot mode=', meta.get('robot_mode'),
          'safety=', meta.get('safety_status'),
          'runtime=', meta.get('runtime_state'))
    print('JOINT                      HOME deg     LIVE deg      DIFF deg')
    for name, h, q in zip(NAMES, home, live):
        print(f'{name:26s} {math.degrees(h):+10.3f} '
              f'{math.degrees(q):+12.3f} {math.degrees(q-h):+12.3f}')
    if velocities is not None:
        print('Largest joint speed: '
              f'{max(abs(math.degrees(v)) for v in velocities):.4f} deg/s')
    print(f'J6 RAW: {live[5]:+.9f} rad = {math.degrees(live[5]):+.3f} deg')
    print('NOTE: live HOME match does not certify physical clearance or TCP/FK.')


def inspect_trajectory(data, live, start_tol):
    if 'joint_trajectory' in data and isinstance(data['joint_trajectory'], dict):
        data = data['joint_trajectory']
    points, travel, steps = normalize_candidate(data.get('joint_names'),
                                                data.get('points'), live, start_tol)
    print(f'VALIDATED JSON STRUCTURE: {len(points)} points; '
          f'duration {points[-1]["time_from_start"]:.3f} s')
    print('Cumulative per-joint travel (deg):',
          ', '.join(f'J{i+1}={a:.2f}' for i, a in enumerate(travel)))
    print('Largest waypoint steps (deg):',
          ', '.join(f'J{i+1}={a:.2f}' for i, a in enumerate(steps)))
    print('J6 final RAW-equivalent (not a validated drive target):',
          f'{math.degrees(points[-1]["positions_rad_raw_j6"][5]):.3f} deg')
    print('WARNING: This does NOT validate physical joint bounds, continuous '
          'collision clearance, velocity/acceleration, controller synchronization '
          'or a time-faithful URScript trajectory executor.')
    print('MOTION COMMANDS SENT: 0')


def inspect_cycle(data, live, tolerance):
    """Validate every segment as a chained plan without sending any motion."""
    if data.get('schema') != 'ur3e_moveit_preview_stages_v1':
        raise ValueError('Unrecognized full-cycle export schema')
    segments = data.get('segments')
    if not isinstance(segments, list) or len(segments) < 4:
        raise ValueError('Incomplete Pick & Place stage list')
    previous = list(live)
    total = 0.0
    for i, segment in enumerate(segments, 1):
        label = segment.get('label', f'Stage {i}')
        # Each stage is planned from its predecessor's end, not the actual
        # robot location; only the first stage is checked against live RTDE.
        points, travel, _ = normalize_candidate(
            segment.get('joint_names'), segment.get('points'), previous,
            start_tolerance_deg=tolerance if i == 1 else 0.75)
        previous = list(points[-1]['positions_rad_raw_j6'])
        total += sum(travel)
        print(f'{i:02d} {label}: {len(points)} points, '
              f'{points[-1]["time_from_start"]:.2f}s, '
              f'joint travel sum {sum(travel):.2f} deg')
    print(f'CHAIN STRUCTURE OK: {len(segments)} stages; joint travel sum {total:.2f} deg')
    print('NOT EXECUTION-CERTIFIED: no CB3 trajectory driver / URScript servoj '
          'streaming / physical joint-limit validation is included.')
    print('PREFLIGHT COMPLETE: motion commands sent so far = 0')


def watch_moveit(live, tolerance):
    # MoveIt publishes DisplayTrajectory in preview. We accept the message
    # only for logging; no action client/server controlling hardware is created.
    import rclpy
    from moveit_msgs.msg import DisplayTrajectory
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    rclpy.init()
    node = rclpy.create_node('ur3e_real_executor_preview_inspector')
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)

    def callback(msg):
        for index, trajectory in enumerate(msg.trajectory):
            jt = trajectory.joint_trajectory
            data = {
                'joint_names': list(jt.joint_names),
                'points': [
                    {'positions': list(p.positions),
                     'time_from_start': {'sec': p.time_from_start.sec,
                                         'nanosec': p.time_from_start.nanosec}}
                    for p in jt.points]
            }
            print(f'\n=== MoveIt preview segment {index + 1} ===', flush=True)
            try:
                inspect_trajectory(data, live, tolerance)
            except ValueError as exc:
                print('NOT CURRENT-STATE EXECUTABLE:', exc,
                      '(expected for future stages in a multi-stage preview)', flush=True)
    sub = node.create_subscription(DisplayTrajectory, '/display_planned_path',
                                   callback, qos)
    print('READ-ONLY watching /display_planned_path. Ctrl+C to stop.')
    try:
        rclpy.spin(node)
    finally:
        node.destroy_subscription(sub)
        node.destroy_node()
        rclpy.shutdown()



# ACTUAL CB3 execution uses a conservative, STOP-AT-WAYPOINT joint-space
# follower: every MoveIt waypoint is traversed with a speed-limited movej.
# This follows the planned joint-space polyline but NOT its timestamps or smooth
# velocity profile; the RTDE->Gazebo mirror remains authoritative.
def read_joint_limits(path):
    with Path(path).open(encoding='utf-8') as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict) or cfg.get('controller') != 'CB3':
        raise ValueError('Invalid CB3 joint_limits.yaml')
    out = []
    for i in range(6):
        joint = (cfg.get('joints') or {}).get(f'J{i+1}')
        if not isinstance(joint, dict):
            raise ValueError(f'Missing J{i+1} joint limits')
        if i == 5 and joint.get('unrestricted') is True:
            out.append(None)
            continue
        low, high = float(joint['min_deg']), float(joint['max_deg'])
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError(f'Invalid J{i+1} position limits')
        if i < 5 and (low < -363 or high > 363):
            raise ValueError(f'J{i+1} limits exceed CB3 reference range')
        out.append((math.radians(low), math.radians(high)))
    return out


def assert_limits(positions, limits, stage):
    for i, q in enumerate(positions):
        if limits[i] is not None and not (limits[i][0] <= q <= limits[i][1]):
            raise ValueError(f'{stage}: J{i+1} outside configured limits: {math.degrees(q):.3f} deg')


def stage_waypoints(segment, reference, limits, initial_tolerance):
    points, travel, jumps = normalize_candidate(
        segment.get('joint_names'), segment.get('points'), reference,
        start_tolerance_deg=initial_tolerance)
    poses = [pt['positions_rad_raw_j6'] for pt in points]
    for q in poses:
        assert_limits(q, limits, segment.get('label', 'stage'))
    if max(jumps) > 5.0:
        raise ValueError(f"{segment.get('label')}: joint waypoint gap exceeds 5 deg")
    # Keep ALL MoveIt waypoints. Do not skip samples or insert shortcuts.
    out = [poses[0]]
    for q in poses[1:]:
        if max(abs(a-b) for a, b in zip(q, out[-1])) > math.radians(0.003):
            out.append(q)
    return out, travel


def send_primary(ip, program):
    # Same tested port as the existing single-joint GUI. A full primary
    # def program, not a 'sec' program (secondary scripts cannot move robots).
    with socket.create_connection((ip, 30002), timeout=5) as sock:
        sock.settimeout(10)
        sock.sendall(program.encode('ascii'))


def stop_motion(ip):
    try:
        send_primary(ip, 'def ur3e_stop_now():\n  stopj(1.0)\nend\n')
        print('STOPJ requested; CHECK ROBOT AND PENDANT', flush=True)
    except Exception as exc:
        print('STOPJ REQUEST FAILED:', exc, 'USE PHYSICAL STOP', file=sys.stderr, flush=True)


def joint_distance_to_route(q, path):
    # Closest distance in six-dimensional joint space to any planned
    # polyline segment; fail closed when RTDE diverges from path.
    best = math.inf
    for a, b in zip(path, path[1:]):
        ab = [v-u for u, v in zip(a, b)]
        denom = sum(d*d for d in ab)
        t = 0.0 if denom < 1e-14 else max(0.0, min(1.0,
                sum((v-u)*d for v, u, d in zip(q, a, ab))/denom))
        err = max(abs(v-(u+t*d)) for v, u, d in zip(q, a, ab))
        best = min(best, err)
    return best


def make_stage_program(path, vel, acc, index):
    lines = [f'def ur3e_cycle_stage_{index}():']
    for q in path[1:]:
        positions = ', '.join(f'{v:.9f}' for v in q)
        lines.append(f'  movej([{positions}], a={acc:.5f}, v={vel:.5f}, t=0, r=0)')
    lines.append('end')
    return '\n'.join(lines) + '\n'


def wait_stage(ip, path, label, timeout_s, endpoint_tolerance_deg=0.7):
    from ur3e_rtde import RTDEClient
    goal = path[-1]
    threshold = math.radians(endpoint_tolerance_deg)
    corridor = math.radians(3.0)
    start = time.monotonic()
    stable = 0
    running_seen = False
    progressed = False
    with RTDEClient(ip, frequency=25, timeout=5) as client:
        client.start()
        for sample in client.samples(count=0):
            now = time.monotonic()
            q = six(sample['actual_q'], 'RTDE actual_q')
            qd = six(sample['actual_qd'], 'RTDE actual_qd')
            if sample['robot_mode'] != 7 or sample['safety_status'] != 1:
                raise RuntimeError(f'{label}: controller left RUNNING/NORMAL')
            if sample.get('runtime_state') == 2:
                running_seen = True
            if max(abs(a-b) for a,b in zip(q,path[0])) > math.radians(0.15):
                progressed = True
            if joint_distance_to_route(q, path) > corridor:
                raise RuntimeError(f'{label}: RTDE diverged >3deg from MoveIt joint path')
            if max(abs(a-b) for a,b in zip(q,goal)) < threshold and max(abs(v) for v in qd) < math.radians(0.2):
                stable += 1
                if stable >= 12 and sample.get('runtime_state') == 1:
                    print(f'{label}: endpoint reached, RTDE stable', flush=True)
                    return q
            else:
                stable = 0
            if running_seen and sample.get('runtime_state') == 1 and now-start > 1.0:
                raise RuntimeError(f'{label}: UR program stopped before reaching endpoint')
            if now-start > 8.0 and not running_seen and not progressed:
                raise RuntimeError(f'{label}: CB3 did not start executing URScript')
            if now - start > timeout_s:
                raise TimeoutError(f'{label}: motion timeout ({timeout_s:.0f}s)')


def execute_cycle(data, ip, home_file, limits_file, speed, accel, start_tolerance, max_stage_s):
    from ur3e_manual_control import ready, dashboard
    if data.get('schema') != 'ur3e_moveit_preview_stages_v1':
        raise ValueError('Unknown cycle schema')
    segments = data.get('segments')
    if not isinstance(segments, list) or len(segments) < 4:
        raise ValueError('Cycle must contain multiple complete stages')
    if data.get('tcp_link') != 'grasp_tcp' or data.get('frame_id') != 'base_link':
        raise ValueError('MoveIt TCP/frame mismatch')
    if Path(data.get('home_file','')).expanduser().resolve() != Path(home_file).expanduser().resolve():
        raise ValueError('Cycle was planned with a different HOME file')
    limits = read_joint_limits(limits_file)
    live, vel, meta = read_rtde(ip)
    ready(meta)
    if dashboard(ip, 'safetymode') != 'Safetymode: NORMAL':
        raise RuntimeError('CB3 safety not NORMAL')
    if 'STOPPED' not in dashboard(ip, 'programState').upper():
        raise RuntimeError('Another UR program is active')
    print('LIVE RTDE start verified; validating the COMPLETE chain.', flush=True)
    previous = live
    compiled = []
    for index, seg in enumerate(segments, 1):
        points, travel = stage_waypoints(
            seg, previous, limits, start_tolerance if index == 1 else 0.8)
        previous = points[-1]
        label = seg.get('label', f'Stage {index}')
        compiled.append((label, points))
        print(f'{index}/{len(segments)} {label}: {len(points)} commands; '
              f'max joint travel {max(travel):.1f}deg', flush=True)
    print('FULL CHAIN VERIFIED against cached plan and joint_limits.yaml.', flush=True)
    print(f'MODE: movej waypoints; speed={speed:g} rad/s; accel={accel:g} rad/s^2', flush=True)
    print('Timing/blending differs from MoveIt; Gazebo follows ACTUAL RTDE.', flush=True)
    answer = input('Confirm clear workspace, pendant in reach; type RUN_REAL_CYCLE: ').strip()
    if answer != 'RUN_REAL_CYCLE':
        print('Cancelled: no robot motion.')
        return
    for index, (label, planned) in enumerate(compiled, 1):
        s_live, v_live, state = read_rtde(ip)
        ready(state)
        if 'STOPPED' not in dashboard(ip, 'programState').upper():
            raise RuntimeError('Unexpected active UR program')
        if max(abs(a-b) for a,b in zip(planned[0],s_live)) > math.radians(0.8):
            raise RuntimeError(f'{label}: live state no longer matches planned start')
        if len(planned) < 2:
            print(f'{label}: already at target', flush=True)
            continue
        program = make_stage_program(planned, speed, accel, index)
        if len(program.encode('ascii')) > 500000:
            raise RuntimeError(f'{label}: URScript is too large for untested CB3 transfer')
        print(f'EXECUTE REAL STAGE {index}/{len(compiled)}: {label}', flush=True)
        try:
            send_primary(ip, program)
            wait_stage(ip, planned, label, max_stage_s)
        except BaseException:
            stop_motion(ip)
            raise
        print('Stage complete; Gazebo tracks live RTDE.', flush=True)
    print('REAL CYCLE COMPLETE. RTDE->Gazebo remains the only Gazebo command source.')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    p.add_argument('--home-file', default=str(root / 'config/home.json'))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-home', action='store_true')
    mode.add_argument('--trajectory-json', type=Path)
    mode.add_argument('--cycle-json', type=Path)
    mode.add_argument('--watch-moveit', action='store_true')
    p.add_argument('--start-tolerance-deg', type=float, default=0.8)
    p.add_argument('--execute-real', action='store_true', help='Explicitly enable CB3 waypoint execution with console confirmation')
    p.add_argument('--joint-limits-file', default=str(root / 'config/joint_limits.yaml'))
    p.add_argument('--speed-rad', type=float, default=0.5,
                   help="CB3 movej velocity rad/s, user-selected")
    p.add_argument('--accel-rad', type=float, default=1.0,
                   help="CB3 movej acceleration rad/s^2, user-selected")
    p.add_argument('--max-stage-seconds', type=float, default=1200.0)
    args = p.parse_args()
    if not math.isfinite(args.start_tolerance_deg) or args.start_tolerance_deg <= 0:
        p.error('--start-tolerance-deg must be positive and finite')
    if args.execute_real and not args.cycle_json:
        p.error('--execute-real requires --cycle-json')
    if (not math.isfinite(args.speed_rad) or args.speed_rad <= 0
            or not math.isfinite(args.accel_rad) or args.accel_rad <= 0
            or not math.isfinite(args.max_stage_seconds) or args.max_stage_seconds <= 0):
        p.error("Velocity, acceleration, and stage timeout must be positive and finite")
    ip, home = load_home(args.home_file)
    live, qd, meta = read_rtde(ip)
    print(f'UR CB3: {ip} | HOME file: {args.home_file}')
    show_state(home, live, qd, meta)
    if args.trajectory_json:
        data = json.loads(args.trajectory_json.read_text(encoding='utf-8'))
        inspect_trajectory(data, live, args.start_tolerance_deg)
    elif args.cycle_json:
        data = json.loads(args.cycle_json.read_text(encoding='utf-8'))
        inspect_cycle(data, live, args.start_tolerance_deg)
        if args.execute_real:
            execute_cycle(data, ip, args.home_file, args.joint_limits_file,
                          args.speed_rad, args.accel_rad,
                          args.start_tolerance_deg, args.max_stage_seconds)
    elif args.watch_moveit:
        watch_moveit(live, args.start_tolerance_deg)
    else:
        print('READ-ONLY CHECK COMPLETE. MOTION COMMANDS SENT: 0')


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        print(f'EXECUTOR PREFLIGHT FAILED: {error}', file=sys.stderr)
        sys.exit(1)
