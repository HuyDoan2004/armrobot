#!/usr/bin/env python3
"""Preplanned 7-stage UR CB3 servoj trajectory streamer (no added holds).

Not hardware-certified. Existing GUI, MoveIt, RTDE->Gazebo, and movej executor remain unchanged.
Jetson prequeues a bounded window (~1 s nominal) via reverse TCP with
controller consumption-progress ACKs. CB3 consumes ordered targets and confirms FINISHED; missing frames
request stopj. No CSV is produced by this full-cycle module.

Default: --check-only; physical execution requires --execute-real and operator consent.
"""
import argparse
import bisect
import json
import math
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import ur3e_real_executor as ex

DT = 0.008  # CB3/URScript servoj nominal period, seconds
SCALE = 1000000
QUEUE_CHUNK = 25  # CB3 acknowledges every 25 consumed targets; initial window=125 targets.
PREQUEUE_WINDOW = 125
FRAME_TIMEOUT = 0.35  # Controller-side loss-of-data timeout (NOT a safety-rated stop).



def tangent_1d(t, q):
    """Shape-preserving, nonovershooting Hermite slopes for each joint."""
    n = len(t)
    secants = [(q[i + 1] - q[i]) / (t[i + 1] - t[i]) for i in range(n - 1)]
    m = [0.0] * n
    for i in range(1, n - 1):
        a, b = secants[i - 1], secants[i]
        if a * b > 0:
            d0, d1 = t[i] - t[i - 1], t[i + 1] - t[i]
            w1, w2 = 2 * d1 + d0, d1 + 2 * d0
            m[i] = (w1 + w2) / (w1 / a + w2 / b)
    return m  # zero velocity at each stage endpoint


def sample_segment(points, duration_scale):
    """C1 interpolation through ALL original MoveIt waypoints, zero end velocity.

    Deliberately does not insert a HOLD at boundaries. Total stage duration is
    rounded up to an integer number of 8-ms controller cycles.
    """
    times = [p['time_from_start'] * duration_scale for p in points]
    poses = [p['positions_rad_raw_j6'] for p in points]
    if times[-1] <= times[0] or times[0] < 0:
        raise ValueError('Bad stage timestamps')
    count = math.ceil(times[-1] / DT)
    if count <= 0 or count > 1000000:
        raise ValueError('Unreasonable stage duration / sample count')
    end = count * DT
    # Stretch only by <8 ms so exact endpoint lands on controller period.
    scale = end / times[-1]
    t = [x * scale for x in times]
    derivatives = [tangent_1d(t, [pose[j] for pose in poses]) for j in range(6)]
    out = []
    for k in range(1, count + 1):
        x = min(end, k * DT)
        i = max(0, min(len(t) - 2, bisect.bisect_right(t, x) - 1))
        h = t[i + 1] - t[i]
        if h <= 0:
            raise ValueError('Nonincreasing timestamp')
        u = min(1.0, max(0.0, (x - t[i]) / h))
        h00, h10 = (2*u**3 - 3*u**2 + 1), (u**3 - 2*u*u + u)
        h01, h11 = (-2*u**3 + 3*u*u), (u**3 - u*u)
        q = [h00*poses[i][j] + h10*h*derivatives[j][i]
             + h01*poses[i + 1][j] + h11*h*derivatives[j][i + 1]
             for j in range(6)]
        out.append(q)
    out[-1] = list(poses[-1])
    return out




def _metrics(start, samples):
    """Command-only metrics; these are not measured joint dynamics."""
    path = [list(start)] + samples
    def diffs(a):
        return [[(b[j] - x[j])/DT for j in range(6)]
                for x, b in zip(a, a[1:])]
    v = diffs(path)
    a = diffs(v)
    jerk = diffs(a)
    vmax = max((abs(x) for row in v for x in row), default=0.0)
    amax = max((abs(x) for row in a for x in row), default=0.0)
    squares = sum(x*x for row in jerk for x in row)
    count = sum(len(row) for row in jerk)
    rms_jerk = (squares/count)**0.5 if count else 0.0
    return vmax, amax, rms_jerk


def smooth_segment(points, time_scale):
    """Same optional 3-tap FIR and acceptance rule as the proven stage-1 test.

    Endpoints and number of 125-Hz targets remain unchanged. If the candidate
    fails the original test's strict offset, peak-dynamics or RMS-jerk checks,
    use the original Hermite setpoints for that stage.
    """
    base = sample_segment(points, time_scale)
    if len(base) < 4:
        return base, False, 0.0, 0.0, 0.0
    start = list(points[0]['positions_rad_raw_j6'])
    path = [start] + base
    candidate = [list(q) for q in base]
    for k in range(1, len(path)-1):
        candidate[k-1] = [(path[k-1][j]+2*path[k][j]+path[k+1][j])/4
                          for j in range(6)]
    candidate[-1] = list(base[-1])
    offset = max(abs(a-b) for q0,q1 in zip(base,candidate)
                 for a,b in zip(q0,q1))
    old = _metrics(start,base)
    new = _metrics(start,candidate)
    accepted = (offset <= math.radians(0.02) and
                new[0] <= old[0]*1.02+1e-7 and
                new[1] <= old[1]*1.02+1e-7 and
                new[2] < old[2])
    return (candidate if accepted else base), accepted, math.degrees(offset), old[2], new[2]

def compile_cycle(data, ip, home_file, limits_file, time_scale, start_tolerance_deg,
                  max_speed, max_acceleration, interpolation="smooth", nominal_start=False):
    if data.get('schema') != 'ur3e_moveit_preview_stages_v1':
        raise ValueError('Unexpected MoveIt plan schema')
    if data.get('tcp_link') != 'grasp_tcp' or data.get('frame_id') != 'base_link':
        raise ValueError('Wrong MoveIt TCP/frame')
    if Path(data.get('home_file', '')).expanduser().resolve() != Path(home_file).expanduser().resolve():
        raise ValueError('Plan was generated with another HOME file')
    segments = data.get('segments')
    if not isinstance(segments, list) or len(segments) != 7:
        raise ValueError('Expected exactly seven stages')
    limits = ex.read_joint_limits(limits_file)
    live, qd, meta = ex.read_rtde(ip)
    from ur3e_manual_control import ready
    ready(meta)
    if qd is None or max(map(abs, qd)) > math.radians(0.2):
        raise RuntimeError('Robot must be stationary at planned start')
    if nominal_start:
        _, planned_home = ex.load_home(home_file)
        print('CHECK ONLY: compiling 7-stage plan from saved HOME, not LIVE current pose', flush=True)
        previous = list(planned_home)
    else:
        previous = live
    stages = []
    full_path = [previous]
    frames = []
    for index, segment in enumerate(segments, 1):
        pts, _, jumps = ex.normalize_candidate(
            segment.get('joint_names'), segment.get('points'), previous,
            start_tolerance_deg=start_tolerance_deg if index == 1 else 0.8)
        # Do not impose an arbitrary per-waypoint angular step cap: MoveIt
        # timing and optional user-defined dynamic limits validate the motion.
        for point in pts:
            ex.assert_limits(point['positions_rad_raw_j6'], limits, f'Stage {index}')
        if interpolation == 'smooth':
            stage_samples, accepted, offset, j0, j1 = smooth_segment(pts, time_scale)
            print(f'  SMOOTH STAGE {index}: {"ACCEPTED" if accepted else "BASELINE FALLBACK"}; '
                  f'max offset {offset:.5f} deg; command RMS jerk {j0:.3f} -> {j1:.3f} rad/s^3',
                  flush=True)
        else:
            stage_samples = sample_segment(pts, time_scale)
        for q in stage_samples:
            ex.assert_limits(q, limits, f'Interpolated stage {index}')
        # Reject numeric time parameterization that exceeds the operator-specified
        # (NOT silent clipping) velocity/acceleration acceptance criteria.
        stage_path = [pts[0]['positions_rad_raw_j6']] + stage_samples
        peak_speed = max(max(abs((b[j] - a[j]) / DT) for j in range(6))
                         for a, b in zip(stage_path, stage_path[1:]))
        peak_acceleration = max((max(abs((c[j] - 2*b[j] + a[j]) / DT**2)
                                 for j in range(6))
                                 for a, b, c in zip(stage_path, stage_path[1:], stage_path[2:])),
                                default=0.0)
        if max_speed is not None and peak_speed > max_speed + 1e-7:
            raise ValueError(f'Stage {index}: {peak_speed:.3f} rad/s exceeds requested dynamic limit {max_speed:g} rad/s')
        if max_acceleration is not None and peak_acceleration > max_acceleration + 1e-7:
            raise ValueError(f'Stage {index}: {peak_acceleration:.3f} rad/s^2 exceeds requested dynamic limit {max_acceleration:g} rad/s^2')
        for q in stage_samples:
            raw = [int(round(angle * SCALE)) for angle in q]
            if any(v > 2147483647 or v < -2147483648 for v in raw):
                raise ValueError('CB3 binary integer encoding exceeded 32-bit range')
            frames.append(struct.pack('!6i', *raw))
        full_path += stage_samples
        stages.append((segment.get('label', f'Stage {index}'), len(stage_samples), stage_samples[-1]))
        previous = pts[-1]['positions_rad_raw_j6']
        print(f'STAGE {index}/7: {stages[-1][0]}, {len(stage_samples)} servoj cycles, '
              f'{len(stage_samples)*DT:.3f}s; peak calculated speed {peak_speed:.3f} rad/s, '
              f'accel {peak_acceleration:.3f} rad/s^2; no added HOLD', flush=True)
    print(f'COMPILED: {len(frames)} samples, {len(frames)*DT:.3f}s, '
          f'{len(frames)*24} binary payload bytes', flush=True)
    return frames, full_path, stages


def jetson_source_ip(cb3_ip):
    """Select the Jetson interface which routes to the controller; sends no packet."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect((cb3_ip, 30002))
        return probe.getsockname()[0]


def gripper_schedule(stages):
    """Sample indices marking completed LOWER TO A / LOWER TO B stages.

    Uses actual compiled stage sample counts, never hard-coded timestamps.
    The commanded tool outputs are confirmed by the user's physical test:
    OPEN TO0=True, TO1=False; CLOSE TO0=False, TO1=True.
    """
    expected = (
        'HOME -> PRE-GRASP A', 'LOWER TO A', 'LIFT FROM A',
        'TRANSFER A -> B', 'LOWER TO B', 'RETREAT FROM B',
        'RETURN HOME',
    )
    if len(stages) != 7 or tuple(stage[0] for stage in stages) != expected:
        raise ValueError('Gripper sequence requires the original seven-stage task order')
    counts = [int(stage[1]) for stage in stages]
    if any(n <= 0 for n in counts):
        raise ValueError('Empty stage in gripper sequence')
    return (sum(counts[:2]) - 1, sum(counts[:5]) - 1)


def cb3_program(jetson_ip, port, count, lookahead, gain,
                gripper_actions=None, gripper_settle_seconds=1.0):
    """Prequeue streaming with optional in-program gripper I/O events.

    Important: never send a separate primary URScript program while ServoJ
    owns the controller; it would preempt the ongoing trajectory.
    """
    if not (math.isfinite(gripper_settle_seconds) and
            0.0 <= gripper_settle_seconds <= 10.0):
        raise ValueError('Invalid gripper completion allowance')
    actions = gripper_actions
    if actions is not None:
        close_at, open_at = map(int, actions)
        if not (0 <= close_at < open_at < count):
            raise ValueError('Invalid gripper transition indices')
    script = (f'def ur3e_servostream_cycle():\n'
              f'  ok = socket_open("{jetson_ip}", {port}, "trajectory")\n'
              f'  if (not ok):\n'
              f'    popup("UR3e servoj stream connect failed", warning=True)\n'
              f'    return None\n'
              f'  end\n'
              f'  socket_send_byte(1, "trajectory")\n')
    if actions is not None:
        # Clear/open the jaws before the approach, as observed on this robot.
        script += ('  set_tool_digital_out(0, True)\n'
                   '  set_tool_digital_out(1, False)\n')
    script += (f'  i = 0\n'
               f'  while (i < {count}):\n'
               f'    data = socket_read_binary_integer(6, "trajectory", {FRAME_TIMEOUT:.2f})\n'
               f'    if (data[0] != 6):\n'
               f'      stopj(1.0)\n'
               f'      socket_close("trajectory")\n'
               f'      popup("UR3e stream timeout/invalid sample", warning=True)\n'
               f'      return None\n'
               f'    end\n'
               f'    q = [data[1]/{SCALE}.0, data[2]/{SCALE}.0, data[3]/{SCALE}.0, '
               f'data[4]/{SCALE}.0, data[5]/{SCALE}.0, data[6]/{SCALE}.0]\n'
               f'    servoj(q, t={DT:.3f}, lookahead_time={lookahead:.3f}, gain={gain})\n')
    if actions is not None:
        script += (f'    if (i == {close_at}):\n'
                   '      stopj(1.0)\n'
                   '      set_tool_digital_out(0, False)\n'
                   '      set_tool_digital_out(1, True)\n'
                   '      socket_send_byte(3, "trajectory")\n'
                   f'      sleep({gripper_settle_seconds:.3f})\n'
                   '    end\n'
                   f'    if (i == {open_at}):\n'
                   '      stopj(1.0)\n'
                   '      set_tool_digital_out(0, True)\n'
                   '      set_tool_digital_out(1, False)\n'
                   '      socket_send_byte(4, "trajectory")\n'
                   f'      sleep({gripper_settle_seconds:.3f})\n'
                   '    end\n')
    script += (f'    i = i + 1\n'
               f'    if ((i % {QUEUE_CHUNK}) == 0):\n'
               f'      socket_send_byte(5, "trajectory")\n'
               f'    end\n'
               f'  end\n'
               f'  stopj(1.0)\n'
               f'  socket_send_byte(2, "trajectory")\n'
               f'  socket_close("trajectory")\n'
               f'end\n')
    return script


def monitor(ip, path, errors, done, max_seconds):
    """Read-only RTDE state checker. Does not publish Gazebo commands."""
    from ur3e_rtde import RTDEClient
    started = time.monotonic()
    # The route monitor detects gross errors. Do not turn a tracking lag
    # tolerance into an artificial joint travel limit. Keep finite and bounded.
    check_path = path[::10] + ([path[-1]] if path[-1] != path[::10][-1] else [])
    try:
        with RTDEClient(ip, frequency=25, timeout=5) as client:
            client.start()
            for s in client.samples(count=0):
                if done.is_set():
                    return
                if s['robot_mode'] != 7 or s['safety_status'] != 1:
                    raise RuntimeError('Robot left RUNNING/NORMAL')
                q = ex.six(s.get('actual_q'), 'actual_q')
                if ex.joint_distance_to_route(q, check_path) > math.radians(5):
                    raise RuntimeError('RTDE deviated >5 degrees from joint route')
                if time.monotonic() - started > max_seconds:
                    raise TimeoutError('Cycle exceeded expected execution time')
    except BaseException as err:
        errors.append(err)
        done.set()
        # The stream also has its own 0.20s on-controller timeout. Request
        # a stop immediately rather than waiting for the socket sender.
        ex.stop_motion(ip)


def transmit(ip, frames, bind_ip, port, connect_timeout, abort, listener_ready):
    """Consumption-paced TCP prequeue for CB3, robust to changing Speed Slider.

    CB3 sends 0x05 after every 25 *consumed* servoj targets. Keep at most
    PREQUEUE_WINDOW additional samples queued (125 = 1 s nominal), not based
    on Jetson wall clock. Gripper status events share this same socket.
    There is no auto-restart on error. TCP remains non-safety-rated.
    """
    if not frames or any(len(frame) != 24 for frame in frames):
        raise ValueError('Malformed ServoJ payload')
    total = len(frames)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((bind_ip, port))
        server.listen(1)
        listener_ready.set()
        server.settimeout(connect_timeout)
        print(f'Waiting for CB3 reverse connection on {bind_ip}:{port}...', flush=True)
        client, peer = server.accept()
        with client:
            if peer[0] != ip:
                raise RuntimeError(f'Unexpected stream client {peer[0]} (expected {ip})')
            client.settimeout(1.0)
            ready = client.recv(1)
            if ready != b'\x01':
                raise RuntimeError(f'CB3 stream READY missing: {ready!r}')
            print('CB3 READY; consumption-paced prequeue (125 samples, ACK every 25).', flush=True)
            consumed = 0
            sent = 0
            ack_count = 0
            last_progress = time.monotonic()
            def enqueue():
                nonlocal sent
                while sent < total and sent-consumed < PREQUEUE_WINDOW:
                    n = min(QUEUE_CHUNK, total-sent, PREQUEUE_WINDOW-(sent-consumed))
                    if n <= 0:
                        break
                    client.sendall(b''.join(frames[sent:sent+n]))
                    sent += n
            enqueue()
            # Progress-based timeout: allow slider reductions without creating
            # a false full-cycle wall-clock timeout. 2% can take ~50x longer.
            # An independent RTDE watcher still checks controller safety/route.
            while True:
                if abort.is_set():
                    raise RuntimeError('RTDE monitor aborted streaming')
                if time.monotonic()-last_progress > 45.0:
                    raise TimeoutError('No controller waypoint progress for 45s')
                try:
                    status = client.recv(1)
                except socket.timeout:
                    continue
                if status == b'\x05':
                    ack_count += 1
                    consumed = min(total, ack_count*QUEUE_CHUNK)
                    if consumed > sent:
                        raise RuntimeError('CB3 progress exceeded frames sent')
                    last_progress = time.monotonic()
                    enqueue()
                elif status == b'\x03':
                    print('CB3 GRIPPER: CLOSE I/O commanded at A (no jaw feedback)', flush=True)
                elif status == b'\x04':
                    print('CB3 GRIPPER: OPEN I/O commanded at B (no jaw feedback)', flush=True)
                elif status == b'\x02':
                    if sent != total or consumed < (total//QUEUE_CHUNK)*QUEUE_CHUNK:
                        raise RuntimeError('CB3 FINISHED before complete trajectory upload')
                    print(f'CB3 FINISHED: consumed {total} ServoJ samples, stopj complete', flush=True)
                    return
                elif status == b'':
                    raise RuntimeError('CB3 socket closed before FINISHED')
                else:
                    raise RuntimeError(f'Unexpected CB3 status {status!r}')


def execute(ip, frames, path, stages, jetson_ip, port, lookahead, gain,
            start_tolerance_deg=0.8, confirmation='RUN_REAL_SERVOJ_CYCLE',
            completion_label='REAL SERVOJ CYCLE COMPLETE',
            gripper_enabled=False, gripper_settle_seconds=1.0,
            gui_confirmed=False):

    from ur3e_manual_control import ready, dashboard
    live, qd, meta = ex.read_rtde(ip)
    ready(meta)
    if qd is None or max(map(abs, qd)) > math.radians(0.2):
        raise RuntimeError('Robot is no longer stationary')
    if max(abs(a - b) for a, b in zip(live, path[0])) > math.radians(start_tolerance_deg):
        raise RuntimeError('Robot moved since trajectory compilation')
    if dashboard(ip, 'safetymode') != 'Safetymode: NORMAL':
        raise RuntimeError('Safety is not NORMAL')
    if 'STOPPED' not in dashboard(ip, 'programState').upper():
        raise RuntimeError('Another robot program is active')
    gripper_actions = gripper_schedule(stages) if gripper_enabled else None
    program = cb3_program(jetson_ip, port, len(frames), lookahead, gain,
                          gripper_actions, gripper_settle_seconds)
    if gripper_actions is not None:
        print('GRIPPER: OPEN before stage 1; CLOSE at A after stage 2; '
              'OPEN at B after stage 5. Tool outputs TO0/TO1; '
              f'actuation allowance {gripper_settle_seconds:.2f}s at A/B.', flush=True)
        print('CAUTION: tool output states are NOT confirmation that the jaws finished moving.', flush=True)
    print(f'PLAN VERIFIED. Physical robot route: {[x[0] for x in stages]}', flush=True)
    if not gui_confirmed:
        if input(f'Type {confirmation} to move the REAL robot: ').strip() != confirmation:
            print('Cancelled; no motion commands sent')
            return
    else:
        print('Operator confirmed this HOME trajectory via GUI; checking RTDE again.', flush=True)
    # Confirm again after human response.
    live, qd, meta = ex.read_rtde(ip)
    ready(meta)
    if qd is None or max(map(abs, qd)) > math.radians(0.2):
        raise RuntimeError('Robot moved while waiting for confirmation')
    if max(abs(a - b) for a, b in zip(live, path[0])) > math.radians(start_tolerance_deg):
        raise RuntimeError('Robot no longer at cached start')
    if 'STOPPED' not in dashboard(ip, 'programState').upper():
        raise RuntimeError('Another UR program started')
    if dashboard(ip, 'safetymode') != 'Safetymode: NORMAL':
        raise RuntimeError('Controller safety state changed')
    stop = threading.Event()
    errors = []
    worker = threading.Thread(target=monitor,
        args=(ip, path, errors, stop, max(90.0, len(frames)*DT*65.0 + 30)), daemon=True)
    worker.start()
    result = []
    listener_ready = threading.Event()
    # Bind listener before sending URScript to avoid connect race.
    def stream_worker():
        try:
            transmit(ip, frames, '0.0.0.0', port, 10.0, stop, listener_ready)
        except BaseException as err:
            result.append(err)
            stop.set()
    streamer = threading.Thread(target=stream_worker, daemon=True)
    streamer.start()
    if not listener_ready.wait(timeout=3.0):
        stop.set()
        raise RuntimeError(f'Jetson reverse listener failed: {result!r}')
    try:
        if result:
            raise result[0]
        ex.send_primary(ip, program)
        streamer.join(timeout=max(90.0, len(frames)*DT*65.0 + 30))
        if streamer.is_alive():
            raise TimeoutError('Stream did not complete in time')
        if result:
            raise result[0]
        if errors:
            raise errors[0]
        # Do not declare completion just because bytes were sent: verify RTDE endpoint.
        endpoint = path[-1]
        stable = 0
        from ur3e_rtde import RTDEClient
        with RTDEClient(ip, frequency=25, timeout=5) as client:
            client.start()
            for sample in client.samples(count=300):
                if errors:
                    raise errors[0]
                if sample['robot_mode'] != 7 or sample['safety_status'] != 1:
                    raise RuntimeError('CB3 safety changed at endpoint')
                q = ex.six(sample['actual_q'], 'RTDE endpoint position')
                qd = ex.six(sample['actual_qd'], 'RTDE endpoint speed')
                if max(abs(a-b) for a,b in zip(q,endpoint)) < math.radians(0.7) and \
                        max(abs(v) for v in qd) < math.radians(0.2):
                    stable += 1
                    if stable >= 12:
                        print(f'{completion_label}: HOME reached, RTDE stable', flush=True)
                        return
                else:
                    stable = 0
        raise TimeoutError('Endpoint not confirmed after streaming')
    except BaseException:
        stop.set()
        ex.stop_motion(ip)
        raise
    finally:
        stop.set()
        worker.join(timeout=2.0)



def recovery_from_cached_stage1(data, ip, home_file, limits_file, time_scale,
                                match_tolerance_deg=0.5):
    """Plan a *separately authorized* return to HOME, only from cached stage-1 route.

    This is NOT a general-purpose collision-free planner. If the live 6-joint pose
    does not lie close to the stored path, reject without sending robot commands.
    """
    if data.get('schema') != 'ur3e_moveit_preview_stages_v1':
        raise ValueError('Wrong cached plan schema')
    if data.get('tcp_link') != 'grasp_tcp' or data.get('frame_id') != 'base_link':
        raise ValueError('Wrong TCP/frame for cached plan')
    if Path(data.get('home_file', '')).expanduser().resolve() != Path(home_file).expanduser().resolve():
        raise ValueError('Cached plan HOME file mismatch')
    segments = data.get('segments')
    if not isinstance(segments, list) or len(segments) != 7:
        raise ValueError('Require the original full 7-stage cached plan')
    _, home = ex.load_home(home_file)
    points, _, _ = ex.normalize_candidate(
        segments[0].get('joint_names'), segments[0].get('points'), home,
        start_tolerance_deg=0.8)
    outward, _, _, _, _ = smooth_segment(points, time_scale)
    reference = [list(points[0]['positions_rad_raw_j6'])] + outward
    live, qd, meta = ex.read_rtde(ip)
    from ur3e_manual_control import ready
    ready(meta)
    if qd is None or max(map(abs, qd)) > math.radians(0.2):
        raise RuntimeError('Robot must be stationary before HOME recovery')
    nearest_idx = min(range(len(reference)), key=lambda i: max(
        abs(a-b) for a,b in zip(live, reference[i])))
    nearest = reference[nearest_idx]
    difference_deg = math.degrees(max(abs(a-b) for a,b in zip(live,nearest)))
    if difference_deg > match_tolerance_deg:
        raise RuntimeError(
            f'Robot is not on cached HOME-to-PRE-A route: nearest error '
            f'{difference_deg:.3f}deg (max {match_tolerance_deg:.3f}deg). '
            'No automatic direct-to-HOME move. Plan/verify a new recovery route.')
    if nearest_idx == 0:
        raise RuntimeError('Robot at cached route beginning; check HOME mismatch and saved offsets')
    # Rejoin using a one-second zero-end-velocity ramp. Explicitly check every
    # 6-DOF target; this interpolated rejoin is not a new MoveIt collision check.
    joins = []
    count = round(1.0/DT)
    for k in range(1, count+1):
        u = k/count
        h = 10*u**3 - 15*u**4 + 6*u**5
        joins.append([live[j] + h*(nearest[j] - live[j]) for j in range(6)])
    reverse_remaining = list(reversed(reference[:nearest_idx]))
    samples = joins + reverse_remaining
    if not samples or max(abs(a-b) for a,b in zip(samples[-1], home)) > 1e-6:
        raise ValueError('Recovery path does not end at saved raw-joint HOME')
    limits = ex.read_joint_limits(limits_file)
    frames = []
    for q in samples:
        ex.assert_limits(q, limits, 'HOME recovery sample')
        ints = [int(round(angle*SCALE)) for angle in q]
        if any(abs(v) > 2147483647 for v in ints):
            raise ValueError('Recovery packet integer overflow')
        frames.append(struct.pack('!6i', *ints))
    path = [list(live)] + samples
    print(f'RECOVERY: live near cached HOME-to-PRE-A path sample '
          f'{nearest_idx}/{len(reference)-1}; error {difference_deg:.4f}deg', flush=True)
    print(f'RECOVERY ROUTE: CURRENT -> cached path (1s rejoin) -> HOME; '
          f'{len(frames)} samples; {len(frames)*DT:.3f}s', flush=True)
    print('CAUTION: reversed path and 1s rejoin are not independently collision-certified.', flush=True)
    return frames, path, [('RECOVER HOME via reversed stage 1', len(frames), samples[-1])]


def ensure_home_before_full_cycle(data, ip, home_file, limits_file, time_scale,
                                  start_tolerance_deg, jetson_ip, port,
                                  lookahead, gain, execute_real,
                                  moveit_home_enabled=True,
                                  moveit_velocity_scaling=0.10,
                                  moveit_acceleration_scaling=0.10,
                                  interpolation="smooth"):
    """Check live joints. Optionally recover on cached stage 1 *before* 7 stages.

    A completed recovery is not an automatic restart of a failed full cycle.
    Execution is separately confirmed for recovery and for the following cycle.
    """
    live, qd, meta = ex.read_rtde(ip)
    from ur3e_manual_control import ready
    ready(meta)
    if qd is None or max(map(abs, qd)) > math.radians(0.2):
        raise RuntimeError('Robot must be stationary before HOME precheck')
    _, home = ex.load_home(home_file)
    delta = math.degrees(max(abs(a-b) for a,b in zip(live, home)))
    print(f'LIVE HOME CHECK: max joint delta {delta:.3f} deg', flush=True)
    if delta <= start_tolerance_deg:
        print('LIVE HOME CHECK: already HOME; no recovery motion', flush=True)
        return
    try:
        frames, path, stages = recovery_from_cached_stage1(
            data, ip, home_file, limits_file, time_scale)
    except RuntimeError as err:
        # Only the clearly identified off-cached-route situation can trigger
        # collision-aware MoveIt replanning. Other failures remain hard errors.
        if not moveit_home_enabled or 'not on cached HOME-to-PRE-A route' not in str(err):
            raise
        from ur3e_plan_to_home import run_home
        print(f'CACHED ROUTE UNAVAILABLE: {err}', flush=True)
        print('FALLBACK: PLAN_TO_HOME using MoveIt from LIVE RTDE state', flush=True)
        returned = run_home(ip, home_file, limits_file, time_scale,
                            moveit_velocity_scaling, moveit_acceleration_scaling,
                            interpolation, execute_real, jetson_ip=jetson_ip,
                            port=port, lookahead=lookahead, gain=gain)
        if not returned:
            print('CHECK ONLY: MoveIt HOME route validated; robot has NOT moved.', flush=True)
            return
    else:
        if not execute_real:
            print('RECOVERY CHECK ONLY: no motion commands sent; 7-stage route follows after HOME', flush=True)
            return
        print('HOME recovery requires separate operator confirmation BEFORE the 7 stages.', flush=True)
        execute(ip, frames, path, stages, jetson_ip, port, lookahead, gain,
                start_tolerance_deg=0.5, confirmation='RETURN_HOME_SERVOJ',
                completion_label='HOME RECOVERY COMPLETE')
    # The full-cycle path must be checked from *new* live RTDE data after recovery.
    new_live, new_qd, new_meta = ex.read_rtde(ip)
    ready(new_meta)
    if new_qd is None or max(map(abs, new_qd)) > math.radians(0.2):
        raise RuntimeError('HOME recovery ended but robot not stationary. Do not start cycle.')
    final_delta = math.degrees(max(abs(a-b) for a,b in zip(new_live,home)))
    if final_delta > start_tolerance_deg:
        raise RuntimeError(f'HOME recovery incomplete: {final_delta:.3f}deg from HOME. No cycle started.')
    print(f'HOME RECOVERY VERIFIED: {final_delta:.3f}deg. Full cycle requires NEW confirmation.', flush=True)


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cycle-json', type=Path, required=True)
    p.add_argument('--home-file', default=str(root/'config/home.json'))
    p.add_argument('--joint-limits-file', default=str(root/'config/joint_limits.yaml'))
    p.add_argument('--time-scale', type=float, default=1.0, help='>1 slows ALL MoveIt timing; 1=as planned')
    p.add_argument('--interpolation', choices=('smooth', 'baseline'), default='smooth',
                   help='smooth = stage-1 validated 3-tap FIR; fallback automatically if metrics fail')
    p.add_argument('--max-joint-speed-rad', type=float, default=None,
                   help='Optional trajectory acceptance threshold (rad/s); no extra software cap by default')
    p.add_argument('--max-joint-accel-rad', type=float, default=None,
                   help='Optional trajectory acceptance threshold (rad/s^2); no extra software cap by default')
    p.add_argument('--lookahead-time', type=float, default=0.1)
    p.add_argument('--gain', type=int, default=300)
    p.add_argument('--port', type=int, default=50051)
    p.add_argument('--jetson-ip', help='Source IP reachable from CB3; auto-detected by default')
    p.add_argument('--start-tolerance-deg', type=float, default=0.8)
    p.add_argument('--check-only', action='store_true', help='Validate plan, do not send motion (default)')
    p.add_argument('--no-auto-home', action='store_true', help='Require manual HOME; do not try cached-path recovery')
    p.add_argument('--no-plan-to-home', action='store_true',
                   help='Disable MoveIt fallback when off cached HOME-PRE-A route')
    p.add_argument('--home-velocity-scaling', type=float, default=0.10)
    p.add_argument('--home-acceleration-scaling', type=float, default=0.10)
    p.add_argument('--no-gripper', action='store_true',
                   help='Disable automatic ST-RG20 gripper actions (enabled in seven-stage full cycle)')
    p.add_argument('--gripper-settle-seconds', type=float, default=1.0,
                   help='Physical jaw actuation allowance at A and B, not a general stage HOLD; '
                        'adjust to measured ST-RG20 motion time')
    p.add_argument('--execute-real', action='store_true', help='Send servoj program after operator confirmation')
    a = p.parse_args()
    if a.check_only and a.execute_real:
        p.error('Choose --check-only OR --execute-real')
    for name in ('time_scale','max_joint_speed_rad','max_joint_accel_rad','start_tolerance_deg'):
        value = getattr(a, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            p.error(f'--{name.replace("_","-")} must be finite and >0')
    if not (0 < a.home_velocity_scaling <= 1 and 0 < a.home_acceleration_scaling <= 1):
        p.error('MoveIt HOME velocity/acceleration scaling must be in (0,1]')
    if not (0.03 <= a.lookahead_time <= 0.2 and 100 <= a.gain <= 2000):
        p.error('Unsupported servoj lookahead_time/gain values')
    if not (1025 <= a.port <= 65535):
        p.error('--port must be in [1025,65535]')
    if not (math.isfinite(a.gripper_settle_seconds) and 0 <= a.gripper_settle_seconds <= 10):
        p.error('--gripper-settle-seconds must be 0..10 seconds')
    ip, home = ex.load_home(a.home_file)
    data = json.loads(a.cycle_json.expanduser().read_text(encoding='utf-8'))
    jetson_ip = a.jetson_ip or jetson_source_ip(ip)
    if not a.no_auto_home:
        ensure_home_before_full_cycle(data, ip, a.home_file, a.joint_limits_file,
                                      a.time_scale, a.start_tolerance_deg, jetson_ip,
                                      a.port, a.lookahead_time, a.gain, a.execute_real,
                                      moveit_home_enabled=not a.no_plan_to_home,
                                      moveit_velocity_scaling=a.home_velocity_scaling,
                                      moveit_acceleration_scaling=a.home_acceleration_scaling,
                                      interpolation=a.interpolation)
    frames, path, stages = compile_cycle(data, ip, a.home_file,
        a.joint_limits_file, a.time_scale, a.start_tolerance_deg,
        a.max_joint_speed_rad, a.max_joint_accel_rad, a.interpolation,
        nominal_start=not a.execute_real)

    print(f'TRANSPORT: consumption-paced TCP prequeue (125 samples; progress ACK every 25); interpolation={a.interpolation}; NO CSV', flush=True)
    print(f'CB3={ip}; Jetson={jetson_ip}:{a.port}; 125Hz; gain={a.gain}; '
          f'lookahead={a.lookahead_time}s', flush=True)
    print('NOTE: commanded joint positions are checked against joint_limits.yaml; CB3 safety remains authoritative.', flush=True)
    print('NOTE: no added software speed/accel ceiling unless --max-joint-* is provided; dynamics and clearance must be validated for the actual robot.', flush=True)
    print('NOTE: interpolated trajectory is not an independent collision certification.', flush=True)
    if not a.no_gripper:
        close_i, open_i = gripper_schedule(stages)
        print('GRIPPER PLAN: TO0/TO1 OPEN at start; CLOSE after LOWER TO A '
              f'(sample {close_i+1}); OPEN after LOWER TO B (sample {open_i+1}); '
              f'gripper actuation allowance {a.gripper_settle_seconds:.2f}s at A/B.', flush=True)
    if not a.execute_real:
        print('CHECK COMPLETE. MOTION COMMANDS SENT: 0', flush=True)
        return
    execute(ip, frames, path, stages, jetson_ip, a.port, a.lookahead_time, a.gain,
            start_tolerance_deg=a.start_tolerance_deg,
            gripper_enabled=not a.no_gripper,
            gripper_settle_seconds=a.gripper_settle_seconds)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted; ensure robot has stopped', file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f'SERVOJ STREAM FAILED: {error}', file=sys.stderr)
        sys.exit(1)

