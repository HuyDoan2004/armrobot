#!/usr/bin/env python3
"""Independent ServoJ test: recover along known route to HOME, then round-trip.

Imports the installed full-cycle streaming module without modifying it.
Default is check-only. Physical motion requires --execute-real and typed consent.
No extra HOLD and no stages 2..7. Recovery only when safely near cached stage-1 route.
Never automatically resumes after a fault: every run requires fresh operator confirmation.
"""
import argparse
import json
import struct
import math
import sys
from pathlib import Path
import socket
import time
import csv
from datetime import datetime

import ur3e_servoj_stream as stream



# Conservative optional smoothing of the precomputed 125-Hz setpoints.
# This filter is an experiment on the stage-1 test only. The TCP prequeue,
# ServoJ params, MoveIt plan, physical limits and fault handling are unchanged.
BASELINE_SAMPLE_SEGMENT = stream.sample_segment
SMOOTH_REPORT = {}


def _dynamic_metrics(q0, trajectory):
    # Numerical peak speed/acceleration and RMS jerk of sampled setpoints.
    path = [q0] + trajectory
    d1 = [[(b[j] - a[j]) / stream.DT for j in range(6)]
          for a, b in zip(path, path[1:])]
    d2 = [[(b[j] - a[j]) / stream.DT for j in range(6)]
          for a, b in zip(d1, d1[1:])]
    d3 = [[(b[j] - a[j]) / stream.DT for j in range(6)]
          for a, b in zip(d2, d2[1:])]
    peak_v = max((abs(x) for row in d1 for x in row), default=0.0)
    peak_a = max((abs(x) for row in d2 for x in row), default=0.0)
    jerk_flat = [x for row in d3 for x in row]
    rms_j = (sum(x*x for x in jerk_flat)/len(jerk_flat))**0.5 if jerk_flat else 0.0
    return peak_v, peak_a, rms_j


def conservative_smooth_segment(points, duration_scale):
    """Tiny symmetric 3-tap FIR at 125 Hz, auto-reject if metrics worsen.

    Use original Hermite output as the reference.  Endpoints and number of
    points are identical. This is NOT a new collision-checked trajectory.
    """
    baseline = BASELINE_SAMPLE_SEGMENT(points, duration_scale)
    if len(baseline) < 4:
        return baseline
    start = list(points[0]['positions_rad_raw_j6'])
    path = [start] + baseline
    result = [list(q) for q in baseline]
    for k in range(1, len(path)-1):
        result[k-1] = [(path[k-1][j] + 2*path[k][j] + path[k+1][j])/4
                       for j in range(6)]
    result[-1] = list(baseline[-1])
    drift = max(abs(a-b) for row0,row1 in zip(baseline,result)
                for a,b in zip(row0,row1))
    old = _dynamic_metrics(start,baseline)
    new = _dynamic_metrics(start,result)
    # Experimental smoothing must not introduce a noticeable change to
    # the cached plan or a higher peak of velocity/acceleration.
    acceptable = (drift <= math.radians(0.02) and
                  new[0] <= old[0]*1.02+1e-7 and
                  new[1] <= old[1]*1.02+1e-7 and
                  new[2] < old[2])
    SMOOTH_REPORT.update(accepted=acceptable,
                         max_offset_deg=math.degrees(drift),
                         peak_speed_before=old[0], peak_speed_after=new[0],
                         peak_accel_before=old[1], peak_accel_after=new[1],
                         rms_jerk_before=old[2], rms_jerk_after=new[2])
    return result if acceptable else baseline

def transmit_stage1_prefetch(ip, frames, bind_ip, port, connect_timeout, abort, listener_ready, ack_path=None):
    """Stage-1 sender: allow > one full batch duration for each CB3 ACK.

    This is a host-side ACK timeout, NOT the CB3 missing-frame watchdog.
    Do not silently retry a batch or resume motion after a failure.
    """
    batch = stream.BATCH
    ack_timeout = max(5.0, batch * stream.DT + 3.0)
    ack_log = []
    try:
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
                    raise RuntimeError(f'Unexpected client {peer[0]}, expected {ip}')
                client.settimeout(ack_timeout)
                print(f'CB3 stream connected: {peer[0]}; ACK timeout {ack_timeout:.1f}s '
                      f'for {batch} samples ({batch * stream.DT:.3f}s)', flush=True)
                for k in range(0, len(frames), batch):
                    if abort.is_set():
                        raise RuntimeError('RTDE monitor aborted streaming')
                    batch_no = (k // batch) + 1
                    print(f'Waiting for CB3 ACK: batch {batch_no}, sample {k+1}/{len(frames)}',
                          flush=True)
                    wait_started = time.monotonic()
                    try:
                        ack = client.recv(1)
                    except socket.timeout as exc:
                        raise TimeoutError(f'No CB3 ACK for batch {batch_no} within '
                                           f'{ack_timeout:.1f}s') from exc
                    wait_ended = time.monotonic()
                    ack_wait_s = wait_ended - wait_started
                    ack_log.append((batch_no, k, wait_ended, ack_wait_s))
                    if ack_wait_s > batch * stream.DT + 0.25:
                        print(f'ACK SLOW batch={batch_no} wait={ack_wait_s:.3f}s', flush=True)
                    if ack != b'\x01':
                        raise RuntimeError(f'Invalid/closed CB3 ACK for batch {batch_no}: {ack!r}')
                    if abort.is_set():
                        raise RuntimeError('RTDE monitor aborted streaming')
                    n = min(batch, len(frames) - k)
                    client.sendall(b''.join(frames[k:k+n]))
                    print(f'Sent batch {batch_no}: {n} samples; ACK wait={ack_wait_s:.3f}s', flush=True)
    finally:
        if ack_path:
            with open(ack_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['batch','sample_offset','jetson_monotonic_s','ack_wait_s'])
                w.writerows(ack_log)
            print(f'ACK LOG: {ack_path}', flush=True)

def cb3_program_eager(jetson_ip, port, count, lookahead, gain):
    """Consume prequeued frames without a request/ACK at each batch boundary.

    The CB3 still reads and validates every frame before each 8-ms servoj.
    READY=1 is sent before the first read; FINISHED=2 only after the final
    controlled stop.  The socket-timeout stop path is unchanged.
    """
    timeout = stream.FRAME_TIMEOUT
    scale = stream.SCALE
    dt = stream.DT
    return (f'def ur3e_servostream_cycle():\n'
            f'  ok = socket_open("{jetson_ip}", {port}, "trajectory")\n'
            f'  if (not ok):\n'
            f'    popup("UR3e servoj stream connect failed", warning=True)\n'
            f'    return None\n'
            f'  end\n'
            f'  socket_send_byte(1, "trajectory")\n'
            f'  i = 0\n'
            f'  while (i < {count}):\n'
            f'    data = socket_read_binary_integer(6, "trajectory", {timeout:.2f})\n'
            f'    if (data[0] != 6):\n'
            f'      stopj(1.0)\n'
            f'      socket_close("trajectory")\n'
            f'      popup("UR3e stream timeout/invalid sample", warning=True)\n'
            f'      return None\n'
            f'    end\n'
            f'    q = [data[1]/{scale}.0, data[2]/{scale}.0, data[3]/{scale}.0, '
            f'data[4]/{scale}.0, data[5]/{scale}.0, data[6]/{scale}.0]\n'
            f'    servoj(q, t={dt:.3f}, lookahead_time={lookahead:.3f}, gain={gain})\n'
            f'    i = i + 1\n'
            f'  end\n'
            f'  stopj(1.0)\n'
            f'  socket_send_byte(2, "trajectory")\n'
            f'  socket_close("trajectory")\n'
            f'end\n')


def transmit_stage1_eager(ip, frames, bind_ip, port, connect_timeout,
                          abort, listener_ready, log_path=None):
    """Maintain a bounded host-side TCP lead, without batch-boundary ACKs.

    This is not a CB3 real-time double-buffer. A bounded horizon reduces how
    much motion can remain queued if host communication is lost.
    """
    events = []
    try:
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
                    raise RuntimeError(f'Unexpected client {peer[0]}, expected {ip}')
                client.settimeout(5.0)
                print(f'CB3 connected: {peer[0]}; eager TCP queue, no batch ACK gaps', flush=True)
                ready = client.recv(1)
                if ready != b'\x01':
                    raise RuntimeError(f'CB3 stream READY missing: {ready!r}')
                events.append(('ready', 0, time.monotonic(), 0.0))
                print('CB3 READY; queuing setpoints ~1s ahead, no 2s ACK boundaries', flush=True)
                # Queue about 1 s of setpoints ahead. Unlike eager full-route
                # transmission this bounds queued motion after a host failure.
                # Each 25-frame packet is ~0.2 s; no CB3 per-packet ACK/wait.
                total = 0
                batch_size = 25
                lead_seconds = 1.0
                ready_time = time.monotonic()
                for k in range(0, len(frames), batch_size):
                    send_at = ready_time + (k * stream.DT) - lead_seconds
                    while time.monotonic() < send_at:
                        if abort.is_set():
                            raise RuntimeError('RTDE monitor aborted transmission')
                        time.sleep(min(0.05, send_at - time.monotonic()))
                    if abort.is_set():
                        raise RuntimeError('RTDE monitor aborted transmission')
                    chunk = b''.join(frames[k:k+batch_size])
                    if len(chunk) != 24 * min(batch_size, len(frames)-k):
                        raise ValueError('Unexpected ServoJ frame length')
                    before = time.monotonic()
                    client.sendall(chunk)
                    now = time.monotonic()
                    total += len(chunk)
                    events.append(('queued', k, now, now-before))
                print(f'QUEUED: {len(frames)} samples, {total} bytes; '
                      'bounded ~1s lead; awaiting explicit CB3 FINISHED', flush=True)
                # Last byte queued != final sample executed. Wait for CB3 to
                # finish its servo loop and controlled stop; do not auto-retry.
                deadline = time.monotonic() + max(20.0, len(frames)*stream.DT*1.5+10.0)
                client.settimeout(1.0)
                while time.monotonic() < deadline:
                    if abort.is_set():
                        raise RuntimeError('RTDE monitor aborted while awaiting FINISHED')
                    try:
                        status = client.recv(1)
                    except socket.timeout:
                        continue
                    if status == b'\x02':
                        events.append(('finished', len(frames), time.monotonic(), 0.0))
                        print('CB3 FINISHED: last sample consumed; stopj completed', flush=True)
                        return
                    if status == b'':
                        raise RuntimeError('CB3 closed socket without FINISHED confirmation')
                    raise RuntimeError(f'Unexpected CB3 completion status: {status!r}')
                raise TimeoutError('CB3 did not confirm FINISHED before deadline')
    finally:
        if log_path:
            with open(log_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['event','sample_offset','jetson_monotonic_s','send_duration_s'])
                w.writerows(events)
            print(f'TCP QUEUE LOG: {log_path}', flush=True)


def monitor_rtde_log(ip, path, errors, done, max_seconds, csv_path):
    """Read-only 25 Hz RTDE logging with same abort conditions as base monitor.

    Uses ONE existing monitor connection, not an additional RTDE client.
    """
    from ur3e_rtde import RTDEClient
    started = time.monotonic()
    check_path = path[::10] + ([path[-1]] if path[-1] != path[::10][-1] else [])
    try:
        with open(csv_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['jetson_monotonic_s','elapsed_s','robot_mode','safety_status'] +
                       [f'q{i+1}_rad' for i in range(6)] +
                       [f'qd{i+1}_rad_s' for i in range(6)])
            with RTDEClient(ip, frequency=25, timeout=5) as client:
                client.start()
                for sample in client.samples(count=0):
                    if done.is_set():
                        return
                    now = time.monotonic()
                    q = stream.ex.six(sample.get('actual_q'), 'actual_q')
                    qd = stream.ex.six(sample.get('actual_qd'), 'actual_qd')
                    w.writerow([f'{now:.6f}', f'{now-started:.6f}',
                                sample['robot_mode'], sample['safety_status']] +
                               [f'{v:.8f}' for v in q] + [f'{v:.8f}' for v in qd])
                    if sample['robot_mode'] != 7 or sample['safety_status'] != 1:
                        raise RuntimeError('Robot left RUNNING/NORMAL')
                    if stream.ex.joint_distance_to_route(q, check_path) > math.radians(5):
                        raise RuntimeError('RTDE deviated >5 degrees from joint route')
                    if now - started > max_seconds:
                        raise TimeoutError('Cycle exceeded expected execution time')
    except BaseException as err:
        errors.append(err)
        done.set()
        stream.ex.stop_motion(ip)
    finally:
        print(f'RTDE LOG: {csv_path}', flush=True)


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cycle-json', type=Path, default=Path.home()/'ur3e_ws/real_cycle_preview.json')
    p.add_argument('--home-file', default=str(root/'config/home.json'))
    p.add_argument('--joint-limits-file', default=str(root/'config/joint_limits.yaml'))
    p.add_argument('--time-scale', type=float, default=1.0)
    p.add_argument('--start-tolerance-deg', type=float, default=0.8)
    p.add_argument('--lookahead-time', type=float, default=0.1)
    p.add_argument('--gain', type=int, default=300)
    p.add_argument('--port', type=int, default=50051)
    p.add_argument('--interpolation', choices=('smooth', 'baseline'), default='smooth',
                   help='smooth: 3-tap low-pass with validation; baseline: proven original trajectory')
    p.add_argument('--transport', choices=('eager', 'batch'), default='eager',
                   help='eager: bounded 1-second TCP prequeue, no periodic ACK; batch: original ACK mode')
    p.add_argument('--batch-samples', type=int, default=250,
                   help='ServoJ samples prefetched per TCP request; default 250 (2.0 s)')
    p.add_argument('--jetson-ip')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--execute-real', action='store_true')
    p.add_argument('--diagnostic-dir', default=str(Path.home()/'ur3e_ws/logs/servoj_diagnostics'),
                   help='CSV for read-only RTDE joint speeds and TCP ACK timestamps')
    args = p.parse_args()
    if args.check_only and args.execute_real:
        p.error('Use either --check-only or --execute-real')
    if not (math.isfinite(args.time_scale) and args.time_scale > 0):
        p.error('Invalid time scale')
    if not (math.isfinite(args.start_tolerance_deg) and 0 < args.start_tolerance_deg <= 2):
        p.error('Start tolerance must be >0 and <=2 degrees')
    if not (0.03 <= args.lookahead_time <= 0.2 and 100 <= args.gain <= 2000):
        p.error('Invalid servoj lookahead/gain')
    if not (1025 <= args.port <= 65535):
        p.error('Invalid port')
    if not (25 <= args.batch_samples <= 500):
        p.error('--batch-samples must be between 25 and 500')
    stream.sample_segment = (conservative_smooth_segment if args.interpolation == 'smooth'
                             else BASELINE_SAMPLE_SEGMENT)
    # IMPORTANT: both the CB3 URScript generator and Jetson sender read the
    # same constant. Set it before either is started.
    stream.BATCH = args.batch_samples

    ex = stream.ex
    ip, saved_home = ex.load_home(args.home_file)
    data = json.loads(args.cycle_json.expanduser().read_text(encoding='utf-8'))
    if data.get('schema') != 'ur3e_moveit_preview_stages_v1':
        raise ValueError('Unexpected cached MoveIt plan schema')
    if data.get('tcp_link') != 'grasp_tcp' or data.get('frame_id') != 'base_link':
        raise ValueError('Unexpected TCP or base frame in cached plan')
    if Path(data.get('home_file', '')).expanduser().resolve() != Path(args.home_file).expanduser().resolve():
        raise ValueError('Cached plan uses a different HOME file')
    segments = data.get('segments')
    if not isinstance(segments, list) or len(segments) != 7:
        raise ValueError('Cached plan must contain seven stages')

    # Compile STAGE 1 against SAVED HOME, not LIVE PRE-A. The full-cycle
    # compiler requires HOME and would reject a valid PRE-A starting state.
    segment = segments[0]
    pts, _, _ = ex.normalize_candidate(
        segment.get('joint_names'), segment.get('points'), saved_home,
        start_tolerance_deg=args.start_tolerance_deg)
    limits = ex.read_joint_limits(args.joint_limits_file)
    for point in pts:
        ex.assert_limits(point['positions_rad_raw_j6'], limits, 'Stage 1 waypoint')
    outward_samples = stream.sample_segment(pts, args.time_scale)
    print(f'INTERPOLATION: {args.interpolation.upper()}')
    if args.interpolation == 'smooth':
        r = SMOOTH_REPORT
        print(f'SMOOTH VALIDATION: {"ACCEPTED" if r.get("accepted") else "FALLBACK TO BASELINE"}; '
              f'max joint offset={r.get("max_offset_deg",0):.5f} deg; '
              f'RMS command jerk {r.get("rms_jerk_before",0):.3f} -> '
              f'{r.get("rms_jerk_after",0):.3f} rad/s^3')
    for q in outward_samples:
        ex.assert_limits(q, limits, 'Stage 1 interpolated sample')
    outward_path = [pts[0]['positions_rad_raw_j6']] + outward_samples
    pre_a = outward_path[-1]
    home = outward_path[0]

    def encode_sample(q):
        vals = [int(round(v * stream.SCALE)) for v in q]
        if any(v < -2147483648 or v > 2147483647 for v in vals):
            raise ValueError('CB3 binary sample integer overflow')
        return struct.pack('!6i', *vals)

    # Reverse each sampled edge, never regenerate IK or change the raw
    # multi-turn J6 representation. Both routes end at planned HOME.
    return_samples = list(reversed(outward_path[:-1]))
    for q in return_samples:
        ex.assert_limits(q, limits, 'Stage 1 reversed sample')
    return_path = [pre_a] + return_samples

    live, qd, meta = ex.read_rtde(ip)
    from ur3e_manual_control import ready, dashboard
    ready(meta)
    if qd is None or max(map(abs, qd)) > math.radians(0.2):
        raise RuntimeError('Robot must be stationary before checking start pose')
    dist_home = math.degrees(max(abs(a-b) for a,b in zip(live,home)))
    dist_pre_a = math.degrees(max(abs(a-b) for a,b in zip(live,pre_a)))
    threshold = args.start_tolerance_deg
    # Recover from an intermediate position ONLY when it is near the known
    # preplanned stage-1 joint route. This is NOT a general go-home planner.
    # Always require a new manual confirmation before executing a recovery.
    if dist_home <= threshold:
        direction = 'ROUND_TRIP'
        # ServoJ must not jump from a slightly displaced measured HOME to
        # the cached first sample. Add a short zero-speed bounded entry.
        if dist_home > 0.05:
            join_count = math.ceil(1.0 / stream.DT)
            lead = []
            for k in range(1, join_count+1):
                u = k / join_count
                h = u*u*u*(10.0 + u*(-15.0 + 6.0*u))
                lead.append([live[j] + h*(home[j]-live[j]) for j in range(6)])
            path = [list(live)] + lead + outward_samples + return_samples
        else:
            path = [list(live)] + outward_samples + return_samples
        stages = [('HOME -> PRE-A', len(outward_samples)),
                  ('PRE-A -> HOME', len(return_samples))]
        recovery_error_deg = None
    else:
        # Find the nearest cached 125 Hz waypoint using all 6 RAW joints.
        # Check the whole route rather than using angle distance from HOME.
        # Reject any pose not close to the validated path instead of making
        # a potentially colliding straight-line jump to HOME.
        nearest_idx = min(range(len(outward_path)),
                          key=lambda i: sum((outward_path[i][j] - live[j]) ** 2
                                            for j in range(6)))
        nearest = outward_path[nearest_idx]
        recovery_error_deg = math.degrees(max(abs(a-b) for a,b in zip(live, nearest)))
        recovery_limit_deg = min(0.5, threshold)
        if nearest_idx == 0 or recovery_error_deg > recovery_limit_deg:
            raise RuntimeError(
                f'Robot outside cached stage-1 path: nearest #{nearest_idx}/'
                f'{len(outward_path)-1}, max joint offset {recovery_error_deg:.3f} deg '
                f'(limit {recovery_limit_deg:.3f} deg). '
                'NO automatic HOME move; replan a collision-checked route from LIVE pose.')

        # Smooth, zero-velocity rejoin of measured position to nearest
        # recorded sample. Keep local deviation bounded by 0.5 deg.
        # Extra transition is only for recovery; it is NOT a stage HOLD.
        join_count = math.ceil(1.0 / stream.DT)
        rejoin = []
        for k in range(1, join_count+1):
            u = k / join_count
            h = u*u*u*(10.0 + u*(-15.0 + 6.0*u))  # quintic easing
            rejoin.append([live[j] + h*(nearest[j]-live[j]) for j in range(6)])
        # Following previous (HOME->PRE-A) samples BACKWARDS from nearest.
        # nearest_idx points to the current route location; use earlier samples.
        reverse_remaining = list(reversed(outward_path[:nearest_idx]))
        path = [list(live)] + rejoin + reverse_remaining + outward_samples + return_samples
        direction = 'RECOVER_HOME_THEN_ROUND_TRIP'
        stages = [('REJOIN CACHED PATH', len(rejoin)),
                  ('CURRENT -> HOME (reverse stage 1)', len(reverse_remaining)),
                  ('HOME -> PRE-A', len(outward_samples)),
                  ('PRE-A -> HOME', len(return_samples))]
        print(f'RECOVERY: nearest stage-1 sample {nearest_idx}/{len(outward_path)-1}; '
              f'offset={recovery_error_deg:.3f} deg; rejoin={join_count*stream.DT:.3f}s', flush=True)

    # Ensure all recovery and reversed samples retain existing physical limits.
    for q in path:
        ex.assert_limits(q, limits, 'Stage 1 / return / recovery sample')

    frames = [encode_sample(q) for q in path[1:]]
    if not frames or len(path) != len(frames) + 1:
        raise RuntimeError('Invalid stream path length')
    print(f'POSE CHECK: HOME delta={dist_home:.3f} deg; PRE-A delta={dist_pre_a:.3f} deg', flush=True)
    if args.transport == 'eager':
        print('TRANSPORT: BOUNDED TCP prequeue (~1s lead; no batch ACK); ServoJ 125Hz', flush=True)
    else:
        print(f'PREFETCH: {stream.BATCH} samples/request = {stream.BATCH*stream.DT:.3f}s; '
              'ServoJ 125Hz', flush=True)
    print(f'SELECTED: {direction} | '+ ' | '.join(x[0] for x in stages), flush=True)
    print(f'COMPILED: {len(frames)} samples, {len(frames)*stream.DT:.3f}s nominal, '
          'no added HOLD', flush=True)
    print('Only the stage-1 path and its reverse are used; stages 2-7 are NOT transmitted.', flush=True)
    if direction == 'RECOVER_HOME_THEN_ROUND_TRIP':
        print('IMPORTANT: near-route recovery segment is NOT independently collision-certified.', flush=True)
    print('NOTE: reverse follows stage-1 joint route backwards; collision clearance not independently certified.', flush=True)
    if not args.execute_real:
        print('CHECK COMPLETE. MOTION COMMANDS SENT: 0', flush=True)
        return

    import threading
    import time
    from ur3e_rtde import RTDEClient


    def assert_start():
        live, qd, meta = ex.read_rtde(ip)
        ready(meta)
        if qd is None or max(map(abs, qd)) > math.radians(0.2):
            raise RuntimeError('Robot is not stationary')
        err = math.degrees(max(abs(a-b) for a, b in zip(live, path[0])))
        if err > args.start_tolerance_deg:
            raise RuntimeError(f'Live start differs by {err:.3f} deg; limit {args.start_tolerance_deg:.3f} deg')
        if dashboard(ip, 'safetymode') != 'Safetymode: NORMAL':
            raise RuntimeError('CB3 safety not NORMAL')
        if 'STOPPED' not in dashboard(ip, 'programState').upper():
            raise RuntimeError('Another robot program is active')

    assert_start()
    print(f'READY: {direction}; no added HOLD.', flush=True)
    if input(f'Type RUN_SERVOJ_STAGE_1 to move REAL robot ({direction}): ').strip() != 'RUN_SERVOJ_STAGE_1':
        print('Cancelled. No commands sent.')
        return
    assert_start()
    jetson_ip = args.jetson_ip or stream.jetson_source_ip(ip)
    print(f'CB3={ip}; Jetson={jetson_ip}:{args.port}; streaming {len(frames)} samples', flush=True)
    program = (cb3_program_eager if args.transport == 'eager' else stream.cb3_program)(
        jetson_ip, args.port, len(frames), args.lookahead_time, args.gain)
    stop = threading.Event()
    errors = []
    diag_dir = Path(args.diagnostic_dir).expanduser()
    diag_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    rtde_csv = diag_dir/f'rtde_{stamp}.csv'
    ack_csv = diag_dir/f'ack_{stamp}.csv'
    queue_csv = diag_dir/f'queue_{stamp}.csv'
    worker = threading.Thread(target=monitor_rtde_log,
        args=(ip, path, errors, stop, max(45., len(frames)*stream.DT*2.5+15), rtde_csv), daemon=True)
    worker.start()
    result = []
    ready_listener = threading.Event()

    def sender():
        try:
            if args.transport == 'eager':
                transmit_stage1_eager(ip, frames, '0.0.0.0', args.port,
                                      10.0, stop, ready_listener, queue_csv)
            else:
                transmit_stage1_prefetch(ip, frames, '0.0.0.0', args.port,
                                         10.0, stop, ready_listener, ack_csv)
        except BaseException as err:
            result.append(err)
            stop.set()

    tx = threading.Thread(target=sender, daemon=True)
    tx.start()
    if not ready_listener.wait(timeout=3.0):
        stop.set()
        ex.stop_motion(ip)
        raise RuntimeError(f'Stream listener failed: {result!r}')
    try:
        if result:
            raise result[0]
        ex.send_primary(ip, program)
        tx.join(timeout=max(30., len(frames)*stream.DT*2.5+15))
        if tx.is_alive():
            raise TimeoutError('Stream sender did not complete')
        if result:
            raise result[0]
        if errors:
            raise errors[0]
        endpoint = path[-1]  # initial HOME pose
        stable = 0
        with RTDEClient(ip, frequency=25, timeout=5) as client:
            client.start()
            for sample in client.samples(count=300):
                if errors:
                    raise errors[0]
                if sample['robot_mode'] != 7 or sample['safety_status'] != 1:
                    raise RuntimeError('CB3 safety changed at HOME')
                q = ex.six(sample['actual_q'], 'RTDE actual_q')
                qd = ex.six(sample['actual_qd'], 'RTDE actual_qd')
                if max(abs(a-b) for a,b in zip(q,endpoint)) < math.radians(0.7) and \
                        max(abs(v) for v in qd) < math.radians(0.2):
                    stable += 1
                    if stable >= 12:
                        print(f'{direction} COMPLETE: RTDE final HOME stable')
                        return
                else:
                    stable = 0
        raise TimeoutError('Final HOME was not confirmed')
    except BaseException:
        stop.set()
        ex.stop_motion(ip)
        raise
    finally:
        stop.set()
        worker.join(timeout=2.0)



if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('INTERRUPTED. Verify robot is stationary.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'STAGE 1 SERVOJ FAILED: {exc}', file=sys.stderr)
        sys.exit(1)

