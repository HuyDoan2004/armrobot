#!/usr/bin/env python3
"""Collision-aware MoveIt2 return-HOME plan from live CB3 RTDE state.

Only PLAN by default. Real execution requires a separate, explicit confirmation.
This script reuses the project's validated PickPlaceMotion planner and the
existing ServoJ prequeue executor, without changing the seven-stage task or I/O.
"""
import argparse
import math
import struct
import sys
from pathlib import Path

import ur3e_real_executor as ex
import ur3e_servoj_stream as stream
from ur3e_motion_speed import motion_speed

NAMES = ex.NAMES
ROOT = Path(__file__).resolve().parent
MOTION_DIR = ROOT.parent / 'ur3e_moveit_config' / 'scripts'


def plan_home(ip, home_file, limits_file, time_scale=1.0,
              velocity_scaling=None, acceleration_scaling=None,
              interpolation='smooth', stationary_deg_s=0.2):
    """Return (frames, raw joint path, stage metadata), no hardware commands."""
    cfg_v, cfg_a = motion_speed("home")
    if velocity_scaling is None:
        velocity_scaling = cfg_v
    if acceleration_scaling is None:
        acceleration_scaling = cfg_a

    print(f"HOME SPEED: velocity={velocity_scaling:.2f}, "
          f"acceleration={acceleration_scaling:.2f}")

    if not (0 < velocity_scaling <= 1 and 0 < acceleration_scaling <= 1):
        raise ValueError('MoveIt scaling must be in (0,1]')
    if not (math.isfinite(time_scale) and time_scale > 0):
        raise ValueError('time_scale must be positive and finite')
    live, qd, meta = ex.read_rtde(ip)
    from ur3e_manual_control import ready
    ready(meta)
    if qd is None or max(map(abs, qd)) > math.radians(stationary_deg_s):
        raise RuntimeError('Robot must be stationary before planning HOME')
    _, home_raw = ex.load_home(home_file)
    limits = ex.read_joint_limits(limits_file)
    ex.assert_limits(live, limits, 'Live start for HOME recovery')
    ex.assert_limits(home_raw, limits, 'Saved HOME recovery target')
    # ROS/MoveIt uses a wrapped J6, while the CB3 can report full turns.
    start_sim = list(live)
    goal_sim = list(home_raw)
    for q in (start_sim, goal_sim):
        q[5] = math.atan2(math.sin(q[5]), math.cos(q[5]))
    sys.path.insert(0, str(MOTION_DIR))
    from ur3e_pick_place_current_home import PickPlaceMotion
    m = PickPlaceMotion(
        robot_description_service='/ur3e_real_robot_state_publisher/get_parameters'
    )
    try:
        m.velocity_scaling = velocity_scaling
        m.acceleration_scaling = acceleration_scaling
        start = dict(zip(NAMES, start_sim))
        target = dict(zip(NAMES, goal_sim))
        m.check_state(start)
        m.check_state(target)
        print('PLAN_TO_HOME: MoveIt OMPL planning LIVE RTDE -> saved HOME', flush=True)
        trajectory = m.plan_joint_task(start, target)
        m.validate_joint_task(trajectory, start, target)
        jt = trajectory.joint_trajectory
        original = [{
            'positions': list(p.positions),
            'time_from_start': {'sec': int(p.time_from_start.sec),
                                'nanosec': int(p.time_from_start.nanosec)},
        } for p in jt.points]
        points, _, _ = ex.normalize_candidate(
            list(jt.joint_names), original, live, start_tolerance_deg=0.5)
        # The trajectory MUST terminate at raw HOME equivalent, without
        # switching wrist revolution. Never silently choose a 360-degree turn.
        actual_end = points[-1]['positions_rad_raw_j6']
        # J1-J5: exact saved HOME angles.
        # J6: accept equivalent orientation modulo 2*pi.
        errors = [
            abs(actual_end[i] - home_raw[i])
            for i in range(5)
        ]

        j6_delta = actual_end[5] - home_raw[5]
        j6_error = abs(math.atan2(
            math.sin(j6_delta),
            math.cos(j6_delta)
        ))

        errors.append(j6_error)
        end_err_deg = math.degrees(max(errors))
        if end_err_deg > 0.6:
            raise RuntimeError('MoveIt HOME endpoint differs from raw saved HOME by '
                               f'{end_err_deg:.3f}deg (possible J6 revolution ambiguity)')
        if interpolation == 'smooth':
            samples, accepted, offset, oldjerk, newjerk = stream.smooth_segment(points, time_scale)
            print(f'HOME SMOOTH: {"ACCEPTED" if accepted else "BASELINE FALLBACK"}; '
                  f'offset={offset:.5f}deg; command jerk RMS {oldjerk:.3f}->{newjerk:.3f}', flush=True)
        else:
            samples = stream.sample_segment(points, time_scale)
        if not samples:
            raise RuntimeError('Empty MoveIt HOME plan')
        # Do not forcibly overwrite the planned endpoint with raw HOME: MoveIt
        # tolerances are real, and executor verifies endpoint from RTDE.
        vmax, amax, _ = stream._metrics(live, samples)

        if vmax > 0.35 or amax > 1.5:
            raise RuntimeError(
                f"HOME dynamic guard: v={vmax:.3f}, "
                f"a={amax:.3f}. Reduce motion_speed.yaml."
            )

        print(f"HOME ServoJ: v={vmax:.3f} rad/s, "
              f"a={amax:.3f} rad/s^2")

        frames = []
        for q in samples:
            ex.assert_limits(q, limits, 'MoveIt-planned HOME sample')
            integers = [int(round(angle * stream.SCALE)) for angle in q]
            if any(v < -2147483648 or v > 2147483647 for v in integers):
                raise ValueError('Joint encoding exceeds 32-bit integer')
            frames.append(struct.pack('!6i', *integers))
        path = [list(live)] + samples
        print(f'HOME PLAN READY: {len(samples)} samples, {len(samples)*stream.DT:.3f}s; '
              'no gripper changes; no physical motion sent.', flush=True)
        print('NOTE: MoveIt checks its planning scene; verify real workspace/obstacles match it.', flush=True)
        return frames, path, [('MOVEIT LIVE -> HOME', len(samples), list(samples[-1]))]
    finally:
        m.close()


def run_home(ip, home_file, limits_file, time_scale, velocity_scaling,
             acceleration_scaling, interpolation, execute_real, jetson_ip=None,
             port=50051, lookahead=0.1, gain=300):
    frames, path, stages = plan_home(
        ip, home_file, limits_file, time_scale=time_scale,
        velocity_scaling=velocity_scaling,
        acceleration_scaling=acceleration_scaling,
        interpolation=interpolation)
    if not execute_real:
        print('PLAN_TO_HOME CHECK COMPLETE. MOTION COMMANDS SENT: 0', flush=True)
        return False
    stream.execute(ip, frames, path, stages,
                   jetson_ip or stream.jetson_source_ip(ip), port, lookahead, gain,
                   start_tolerance_deg=0.5,
                   confirmation='RETURN_HOME_MOVEIT',
                   completion_label='MOVEIT HOME RECOVERY COMPLETE',
                   gripper_enabled=False)
    # Never assume success based only on stream completion.
    live, velocities, state = ex.read_rtde(ip)
    from ur3e_manual_control import ready
    ready(state)
    _, home = ex.load_home(home_file)
    diff = math.degrees(max(abs(a-b) for a,b in zip(live, home)))
    if velocities is None or max(map(abs, velocities)) > math.radians(0.2) or diff > 0.8:
        raise RuntimeError(f'HOME recovery not verified: {diff:.3f}deg; no cycle may start')
    print(f'PLAN_TO_HOME VERIFIED: joint error {diff:.3f}deg; robot stationary', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home-file', default=str(ROOT/'config/home.json'))
    parser.add_argument('--joint-limits-file', default=str(ROOT/'config/joint_limits.yaml'))
    parser.add_argument('--velocity-scaling', type=float, default=None)
    parser.add_argument('--acceleration-scaling', type=float, default=None)
    parser.add_argument('--time-scale', type=float, default=1.0)
    parser.add_argument('--interpolation', choices=('smooth','baseline'), default='smooth')
    parser.add_argument('--execute-real', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--jetson-ip')
    parser.add_argument('--port', type=int, default=50051)
    parser.add_argument('--lookahead-time', type=float, default=0.1)
    parser.add_argument('--gain', type=int, default=300)
    args = parser.parse_args()
    if args.execute_real and args.check_only:
        parser.error('Choose --check-only OR --execute-real')
    if not (0.03 <= args.lookahead_time <= 0.2 and 100 <= args.gain <= 2000):
        parser.error('Invalid servoj gain/lookahead')
    ip, _ = ex.load_home(args.home_file)
    run_home(ip, args.home_file, args.joint_limits_file,
             args.time_scale, args.velocity_scaling, args.acceleration_scaling,
             args.interpolation, args.execute_real, jetson_ip=args.jetson_ip,
             port=args.port, lookahead=args.lookahead_time, gain=args.gain)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('PLAN_TO_HOME interrupted; verify robot is stationary', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'PLAN_TO_HOME FAILED: {exc}', file=sys.stderr)
        sys.exit(1)

