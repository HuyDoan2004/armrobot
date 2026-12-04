import yaml

import json

import math

import struct

import threading

import time

from pathlib import Path

import rclpy

from rclpy.node import Node

from rclpy.executors import MultiThreadedExecutor

from geometry_msgs.msg import PoseStamped, PointStamped

from sensor_msgs.msg import JointState

from std_msgs.msg import String

from visualization_msgs.msg import Marker, MarkerArray

from tf2_ros import Buffer, TransformListener

from moveit_msgs.srv import GetPositionIK, GetMotionPlan, GetPositionFK

from moveit_msgs.msg import DisplayTrajectory, RobotTrajectory, RobotState

from moveit_msgs.msg import Constraints, PositionConstraint, OrientationConstraint

from shape_msgs.msg import SolidPrimitive

from ur3e_planning_joint_bridge import planning_positions

import copy

import sys

from moveit_msgs.msg import JointConstraint

from moveit_msgs.srv import GetCartesianPath

import ur3e_real_executor as ex

import ur3e_servoj_stream as stream

from ur3e_motion_speed import motion_speed

from ur3e_manual_control import ready, dashboard, send_script


from .ur3e_grasp_calibration import rotate_pose_base_z
JOINTS = ('shoulder_pan_joint','shoulder_lift_joint','elbow_joint',
          'wrist_1_joint','wrist_2_joint','wrist_3_joint')


def joint_state(positions):
    """Build MoveIt RobotState from six joint angles in radians."""
    values = list(positions)
    if len(values) != len(JOINTS):
        raise ValueError("Expected exactly six joint positions")
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("Non-finite joint position")

    js = JointState()
    js.name = list(JOINTS)
    js.position = [float(v) for v in values]

    state = RobotState()
    state.joint_state = js
    state.is_diff = False
    return state


def fmt(pose):
    p = pose.pose.position if hasattr(pose, "pose") else pose.position
    return f"({p.x:+.5f}, {p.y:+.5f}, {p.z:+.5f}) m"


def check_traj(trajectory, start, goal=None):
    """Validate MoveIt trajectory before ServoJ conversion."""
    jt = trajectory.joint_trajectory
    names = list(jt.joint_names)
    points = list(jt.points)

    if len(names) != len(JOINTS) or set(names) != set(JOINTS):
        raise RuntimeError("Trajectory joint names mismatch")
    if len(points) < 2:
        raise RuntimeError("MoveIt trajectory has fewer than 2 points")
    if len(start) != len(JOINTS):
        raise RuntimeError("Invalid starting joint state")

    index = {name: names.index(name) for name in JOINTS}
    previous_time = -1.0

    for i, point in enumerate(points):
        if len(point.positions) != len(JOINTS):
            raise RuntimeError("Incomplete trajectory waypoint")
        if not all(math.isfinite(v) for v in point.positions):
            raise RuntimeError("Non-finite joint trajectory")

        t = (point.time_from_start.sec +
             point.time_from_start.nanosec * 1e-9)
        if not math.isfinite(t) or t < 0 or t <= previous_time:
            raise RuntimeError("Invalid trajectory timing")
        previous_time = t

        if i == 0:
            error = max(
                abs(point.positions[index[name]] - start[j])
                for j, name in enumerate(JOINTS)
            )
            if error > 0.02:
                raise RuntimeError(
                    f"MoveIt trajectory start mismatch: {error:.5f} rad"
                )

    if previous_time <= 0:
        raise RuntimeError("Trajectory duration must be positive")

    if goal is not None:
        if len(goal) != len(JOINTS):
            raise RuntimeError("Invalid goal joint state")
        error = max(
            abs(points[-1].positions[index[name]] - goal[j])
            for j, name in enumerate(JOINTS)
        )
        if error > math.radians(0.6):
            raise RuntimeError(
                f"MoveIt goal mismatch: {math.degrees(error):.3f} deg"
            )

    return True


def end_q(trajectory):
    """Extract final joints in the canonical UR3 joint order."""
    jt = trajectory.joint_trajectory
    if not jt.points:
        raise RuntimeError("Empty MoveIt trajectory")

    names = list(jt.joint_names)
    if len(names) != len(JOINTS) or set(names) != set(JOINTS):
        raise RuntimeError("Trajectory joint names mismatch")

    values = dict(zip(names, jt.points[-1].positions))
    result = [float(values[name]) for name in JOINTS]

    if not all(math.isfinite(v) for v in result):
        raise RuntimeError("Invalid final joint state")
    return result


class GraspPlannerMixin(object):
    def depth_fk_error(self, joints, target):
        from scipy.spatial.transform import Rotation
        req = GetPositionFK.Request()
        req.header.frame_id = 'base_link'
        req.fk_link_names = ['grasp_tcp']
        req.robot_state = joint_state(joints)
        r = self.call_service(self.fk, req, 5.)
        if r.error_code.val != 1 or len(r.pose_stamped) != 1 or r.pose_stamped[0].header.frame_id != 'base_link':
            raise RuntimeError('FK unavailable or incorrect frame')
        a = r.pose_stamped[0].pose
        b = target.pose
        delta = [(getattr(a.position,k)-getattr(b.position,k))*1000. for k in ('x','y','z')]
        qa = Rotation.from_quat([a.orientation.x,a.orientation.y,a.orientation.z,a.orientation.w])
        qb = Rotation.from_quat([b.orientation.x,b.orientation.y,b.orientation.z,b.orientation.w])
        angle = math.degrees((qb.inv()*qa).magnitude())
        distance = math.sqrt(sum(v*v for v in delta))
        if not all(math.isfinite(v) for v in delta+[angle,distance]):
            raise RuntimeError('Non-finite FK result')
        return delta,distance,angle


    def depth_preview(self, check_ik=False, plan_preview=False, run=False, pick_cycle=False, force_candidate=None):
        # Depth execution is isolated from legacy targets and Phase A.
        import numpy as np
        from scipy.spatial.transform import Rotation
        with self.lock:
            snap = self.depth_snapshot
        if snap is None:
            raise RuntimeError('No valid Depth geometry. Run detect a green cube, wait for FOUND.')
        d, received = snap
        age = time.monotonic() - received
        stamp = float(d.get('image_stamp_sec', 0.0))
        capture_age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        if not math.isfinite(capture_age) or stamp <= 0 or capture_age < -0.5:
            raise RuntimeError('Invalid capture timestamp; check ROS time')
        if check_ik and (age > 15.0 or capture_age > 20.0):
            raise RuntimeError('Depth snapshot stale for IK preview; detect again')
        g = d['rgbd_geometry']
        def vec(key, count=3):
            a = np.asarray(g[key], dtype=float)
            if a.shape != (count,) or not np.isfinite(a).all():
                raise ValueError('Invalid Depth field: ' + key)
            return a
        def unit(a):
            length = np.linalg.norm(a)
            if not np.isfinite(length) or length < 1e-8:
                raise ValueError('Invalid direction vector')
            return a / length
        center = vec('cuboid_center_base_m')
        dims = vec('object_dimensions_mm')
        if np.any(dims <= 0):
            raise ValueError('Invalid object dimensions')
        z_axis = unit(vec('approach_axis_base'))
        if z_axis[2] > -0.90:
            raise ValueError('Approach direction is not sufficiently downward')
        # Use measured rectangle edges, projected onto the tabletop.
        corners = np.asarray(g['top_corners_base_m'], dtype=float)
        if corners.shape != (4, 3) or not np.isfinite(corners).all():
            raise ValueError('Invalid Depth top corners')
        edges = np.roll(corners, -1, axis=0) - corners
        edges -= (edges @ z_axis)[:, None] * z_axis
        spans = np.linalg.norm(edges, axis=1)
        if min(spans) < 1e-6:
            raise ValueError('Degenerate Depth rectangle')
        jaw0 = unit(edges[0])
        jaw1 = unit(np.cross(z_axis, jaw0))
        if abs(np.dot(jaw1, unit(edges[1]))) < 0.98:
            raise ValueError('Depth edges are not orthogonal')
        seed = self.live_joints()
        current = Rotation.from_quat(self.current_orientation())
        if run:
            config = Path.home()/'ur3e_ws/src/ur3e_ethernet_control/config'
            ip, _ = ex.load_home(str(config/'home.json'))
            raw_start, qd, status = ex.read_rtde(ip)
            ready(status)
            if qd is None or max(map(abs, qd)) > math.radians(.2):
                raise RuntimeError('Robot must be stationary')
            if max(abs(x-y) for x,y in zip(seed, planning_positions(raw_start))) > math.radians(.2):
                raise RuntimeError('ROS and physical RTDE starts disagree')
        theta = math.radians(-45.0)
        local_jaw = np.array([math.cos(theta), math.sin(theta), 0.0])
        c = self.calibration
        if c.tcp_offset_mm is None or c.horizontal_mm != 0:
            raise RuntimeError('Undefined TCP offset or nonzero legacy horizontal correction')
        pos = center + np.array([0., c.base_y_offset_mm/1000.,
                                 (c.tcp_offset_mm-c.vertical_mm)/1000.])
        print('\n=== MULTI-CANDIDATE DEPTH GRASP | NO MOTION ===')
        print('Request:', d.get('request_id'), '| label:', d.get('label'))
        print('Depth center [mm]:', np.round(center*1000,3).tolist())
        print('Depth dimensions [mm]:', np.round(dims,3).tolist())
        print('Mechanical jaw offset [deg]: -45.0; empirical yaw:', c.yaw_offset_deg)
        camera_tf = self.tf_buffer.lookup_transform(
            'grasp_tcp', 'camera_color_optical_frame', rclpy.time.Time())
        t = camera_tf.transform.translation
        camera_local = np.array([t.x, t.y, t.z], dtype=float)
        if not np.isfinite(camera_local).all() or np.linalg.norm(camera_local) > .5:
            raise RuntimeError('Invalid camera mounting TF')
        candidates = []
        from itertools import permutations

        jaws = (jaw0, jaw1, -jaw0, -jaw1)
        reference_yaws = (-90., 180., 90., 0.)

        def nominal_yaw(jaw):
            b = unit(np.cross(z_axis, jaw))
            x = math.cos(theta)*jaw - math.sin(theta)*b
            return math.degrees(math.atan2(x[1], x[0]))

        def angular_error(a, b):
            return abs((a-b+180.) % 360. - 180.)

        ordered_jaws = min(
            permutations(jaws),
            key=lambda seq: sum(
                angular_error(nominal_yaw(j), ref)**2
                for j, ref in zip(seq, reference_yaws)
            )
        )

        for i, jaw in enumerate(ordered_jaws):
            print(f'C{i+1}: nominal yaw = {nominal_yaw(jaw):+.2f} deg')
            b = unit(np.cross(z_axis, jaw))
            rot = np.column_stack((math.cos(theta)*jaw-math.sin(theta)*b,
                                   math.sin(theta)*jaw+math.cos(theta)*b, z_axis))
            if not np.allclose(rot @ local_jaw, jaw, atol=1e-7):
                raise RuntimeError('Mechanical jaw alignment check failed')
            a = PoseStamped(); a.header.frame_id = 'base_link'
            a.header.stamp = self.get_clock().now().to_msg()
            a.pose.position.x,a.pose.position.y,a.pose.position.z = map(float,pos)
            q = Rotation.from_matrix(rot).as_quat()
            a.pose.orientation.x,a.pose.orientation.y,a.pose.orientation.z,a.pose.orientation.w = map(float,q)
            yaw = c.depth_yaw_offsets[i]
            rotate_pose_base_z(a, yaw)
            print(f'C{i+1}: yaw correction = {yaw:+.2f} deg')
            actual = Rotation.from_quat([a.pose.orientation.x,a.pose.orientation.y,
                                         a.pose.orientation.z,a.pose.orientation.w])
            # Use the candidate orientation, not the current/detection pose.
            toward = actual.apply(camera_local)
            toward[2] = 0.0
            if np.linalg.norm(toward) < .005:
                raise RuntimeError('Camera direction cannot be resolved in base XY')
            forward = unit(toward)
            left = np.cross(forward, np.array([0., 0., 1.]))
            delta = np.array([
                c.depth_base_x_mm,
                c.depth_base_y_mm,
                0.0
            ]) / 1000.
            a.pose.position.x += float(delta[0])
            a.pose.position.y += float(delta[1])
            # Preserve the original Pre-A height. Requested A is 20 mm below it.
            pre = copy.deepcopy(a)
            pre.pose.position.z += c.prea_mm/1000.
            a.pose.position.z = pre.pose.position.z - c.depth_descent_mm/1000.
            print(f'C{i+1}: camera correction XY [mm] = {delta[0]*1000:+.3f}, {delta[1]*1000:+.3f}')
            angle = math.degrees((current.inv()*actual).magnitude())
            span = float(np.ptp(corners @ jaw)*1000.)
            candidates.append((i+1,a,pre,angle,span))
        candidates.sort(key=lambda item: item[3])
        if force_candidate is not None:
            candidates = [
                item for item in candidates
                if item[0] == force_candidate
            ]
            if not candidates:
                raise RuntimeError('Requested candidate unavailable')
            print(f'TEST MODE: C{force_candidate}')

        results=[]
        for i,a,pre,angle,span in candidates:
            print(f'C{i}: TCP rotation={angle:.2f} deg, required jaw span={span:.2f} mm')
            if not check_ik:
                continue
            try:
                self.phase_a._guard_a(pre,manual=False)
                qp=self.phase_a._ik(pre,seed)
                traj=None
                if plan_preview:
                    traj,_=self.phase_a._joint_plan(seed,qp,f'DEPTH C{i} PRE-A', goal_tol_deg=.02)
                    if traj is None:
                        # Existing planner skips tiny changes. Do not score a missing path as zero.
                        raise RuntimeError('Near target; no explicit trajectory returned')
                    check_traj(traj,seed,qp)
                    endpoint = end_q(traj)
                    joint_err = max(abs(math.degrees(x-y)) for x,y in zip(endpoint,qp))
                    if joint_err > .051:
                        raise RuntimeError(f'Endpoint joint error {joint_err:.4f} deg > 0.051')
                    _,ik_mm,ik_deg = self.depth_fk_error(qp,pre)
                    _,end_mm,end_deg = self.depth_fk_error(endpoint,pre)
                    print(f'C{i}: IK FK={ik_mm:.3f}mm/{ik_deg:.3f}deg; plan FK={end_mm:.3f}mm/{end_deg:.3f}deg')
                    if end_mm > .5 or end_deg > .2:
                        raise RuntimeError('Planned TCP endpoint exceeds 0.5mm / 0.2deg')
                    jt=traj.joint_trajectory
                    idx=[list(jt.joint_names).index(j) for j in JOINTS]
                    path=np.asarray([[p.positions[k] for k in idx] for p in jt.points])
                    travel=float(np.abs(np.diff(np.vstack((seed,path)),axis=0)).sum())
                    last=jt.points[-1].time_from_start
                    duration=last.sec+last.nanosec*1e-9
                else:
                    travel=float(np.abs(np.asarray(qp)-seed).sum()); duration=0.
                results.append((travel,duration,angle,i,a,pre,qp,traj))
                print(f'C{i}: PASS | joint travel={math.degrees(travel):.3f} deg | time={duration:.3f}s')
            except (RuntimeError,ValueError) as err:
                print(f'C{i}: REJECTED: {err}')
        if check_ik:
            if not results:
                raise RuntimeError('No valid PRE-A candidate')
            results.sort(key=lambda r:r[:3])
            if run:
                # Reuse the original guarded ServoJ compiler; no limit changes.
                for candidate in results:
                    try:
                        item = self.phase_a._compile([('DEPTH PRE-A ONLY', candidate[-1])], raw_start, ip)[0]
                        if not item['frames']:
                            raise RuntimeError('Empty compiled path')
                        break
                    except (RuntimeError, ValueError) as err:
                        print(f'C{candidate[3]}: ServoJ rejected: {err}')
                else:
                    raise RuntimeError('No candidate passed existing ServoJ guards')
                travel,duration,angle,i,a,pre,qp,traj = candidate
            else:
                travel,duration,angle,i,a,pre,qp,traj = results[0]
            # All plans must correspond to the same stationary start and snapshot.
            with self.lock:
                unchanged=self.depth_snapshot is snap
                vel=getattr(self,'joint_velocities',None)
            if not unchanged or vel is None or max(abs(v) for v in vel)>math.radians(.2) or max(abs(x-y) for x,y in zip(seed,self.live_joints()))>math.radians(.2):
                raise RuntimeError('Robot or detection changed during planning; discard preview')
            print(f'WINNER: C{i} | joint travel={math.degrees(travel):.3f} deg')
            print('PRE-A IK [deg]:',[round(math.degrees(v),3) for v in qp])
            if plan_preview:
                display=DisplayTrajectory(); display.model_id='ur3e'
                display.trajectory_start=joint_state(seed); display.trajectory.append(traj)
                self.plan_pub.publish(display)
                print('PRE-A PLAN OK:',len(traj.joint_trajectory.points),'waypoints')
            try:
                self.phase_a._guard_a(a,manual=False)
                print('A coarse guard PASS; descent will be planned only after verified PRE-A')
            except RuntimeError as err:
                print('A BLOCKED:',err)
        else:
            i,a,pre,angle,span=candidates[0]
            print(f'Nearest orientation: C{i} (not yet planned)')
        print('A candidate:',fmt(a)); print('PRE-A candidate:',fmt(pre))
        print('TCP quaternion xyzw:',[round(v,6) for v in (a.pose.orientation.x,a.pose.orientation.y,a.pose.orientation.z,a.pose.orientation.w)])
        print('TCP, physical clearance and jaw opening remain UNVERIFIED.')
        if run:
            print('PRE-A first. A is separately guarded and requires LOWER_TO_A. Tool I/O disabled.')
            print('Verify physical TCP, open jaw clearance and ENTIRE swept path, including table and camera.')
            print('Keep people outside workspace; pendant stop ready; use reduced speed.')
            print('Do not authorize if actual clearance is unknown or insufficient.')
            if not pick_cycle and input('Type MOVE_PRE_A to confirm physical clearance and execute: ').strip() != 'MOVE_PRE_A':
                print('Cancelled; no motion sent.')
                return a,pre
            with self.lock:
                if self.depth_snapshot is not snap:
                    raise RuntimeError('Detection changed; re-detect and plan')
            if time.monotonic()-received > 120 or self.get_clock().now().nanoseconds*1e-9-stamp > 120:
                raise RuntimeError('Capture expired; re-detect and plan')
            live, qd, status = ex.read_rtde(ip)
            ready(status)
            if qd is None or max(map(abs, qd)) > math.radians(.2):
                raise RuntimeError('Robot no longer stationary')
            if max(abs(x-y) for x,y in zip(live,raw_start)) > math.radians(.5):
                raise RuntimeError('Robot moved; re-plan')
            self.phase_a._guard_a(pre,manual=False)
            if pick_cycle:
                lower_cached, lift_cached = self.depth_prepare_full_cycle(
                    ip, item, a, pre
                )

                live, qd, status = ex.read_rtde(ip)
                ready(status)

                if qd is None or max(map(abs, qd)) > math.radians(.2):
                    raise RuntimeError('Robot moved during full planning')

                if max(abs(x-y) for x,y in zip(live, raw_start)) > math.radians(.1):
                    raise RuntimeError('Start changed during full planning')

                if time.monotonic()-received > 120:
                    raise RuntimeError('Capture expired during full planning')

            # Consume snapshot so the same route cannot be run a second time.
            with self.lock:
                if self.depth_snapshot is not snap:
                    raise RuntimeError('Detection changed before execution')
                self.depth_snapshot = None
            self.phase_a._execute_segment(ip,item)
            print('PRE-A command completed; no gripper command.')
            # No next motion if the actual endpoint cannot be verified.
            pre_verified = False
            try:
                actual, vel, status = ex.read_rtde(ip)
                ready(status)
                if vel is None or max(map(abs,vel)) > math.radians(.2):
                    raise RuntimeError('Robot not stationary; endpoint audit invalid')
                command = item['path'][-1]
                err = [math.degrees(x-y) for x,y in zip(actual,command)]
                print('RTDE minus final ServoJ target [deg]:', [round(v,5) for v in err])
                delta,mm,deg = self.depth_fk_error(planning_positions(actual),pre)
                pre_verified = mm <= .5 and deg <= .2
                print('Actual model TCP minus target [mm]:', [round(v,4) for v in delta])
                print(f'Endpoint FK error: {mm:.4f} mm / {deg:.4f} deg')
                print('MODEL accuracy:', 'PASS' if mm <= .5 and deg <= .2 else 'OUTSIDE TARGET; inspect before next motion')
            except Exception as exc:
                print('Endpoint audit unavailable:', exc)
            print('No automatic correction; physical TCP accuracy not certified.')
            if pre_verified:
                try:
                    if pick_cycle:
                        self.depth_execute_cached_cycle(
                            ip, lower_cached, lift_cached, a, pre
                        )
                    else:
                        self.depth_lower(
                            ip, a, pre, received, stamp, pick_cycle=False
                        )
                except (RuntimeError, ValueError) as exc:
                    print('A BLOCKED:', exc)
                    print('Robot remains at PRE-A if descent has not started. No gripper command.')
            else:
                print('A BLOCKED: PRE-A endpoint audit failed. No descent.')
        else:
            print('READ ONLY: no target armed, no robot motion, no gripper command.')
        return a,pre


    def depth_prepare_full_cycle(self, ip, item, a, pre):
        c = self.calibration
        started = time.monotonic()

        self.phase_a._guard_a(pre, manual=False)
        self.phase_a._guard_a(a, manual=False)

        probe = copy.deepcopy(a)
        probe.pose.position.z -= .0005
        self.phase_a._guard_a(probe, manual=False)

        if c.depth_descent_mm > 20.0:
            raise RuntimeError('Descent exceeds 20mm limit')

        q = pre.pose.orientation
        axis_z = 1.0 - 2.0*(q.x*q.x + q.y*q.y)

        if axis_z > -math.cos(math.radians(5.0)):
            raise RuntimeError('TCP outside calibrated orientation')

        raw_pre = item['path'][-1]
        start_pre = planning_positions(raw_pre)

        delta, mm, deg = self.depth_fk_error(start_pre, pre)

        if mm > .5 or deg > .2:
            raise RuntimeError('Planned PRE-A endpoint invalid')

        required = (
            c.depth_descent_mm
            + max(5.0, c.min_finger_clearance_mm)
            + 2.0
        )

        gap = (
            pre.pose.position.z*1000.
            + delta[2]
            - c.finger_below_mm
            - c.table_mm
        )

        if not math.isfinite(gap) or gap < required:
            raise RuntimeError('Insufficient planned clearance')

        print('PRECOMPUTING LOWER AND LIFT...')

        # Plan descent from the predicted PRE-A endpoint.
        down, end_down = self.phase_a._cart_plan(
            start_pre, a, 'DEPTH LOWER TO A'
        )

        _, mm, deg = self.depth_fk_error(end_down, a)

        if mm > .5 or deg > .2:
            raise RuntimeError('Planned A endpoint invalid')

        lower = self.phase_a._compile(
            [('DEPTH LOWER TO A', down)],
            raw_pre, ip, time_scale=1.0
        )[0]

        raw_a = lower['path'][-1]
        start_a = planning_positions(raw_a)

        delta_a, mm, deg = self.depth_fk_error(start_a, a)

        if mm > .5 or deg > .2:
            raise RuntimeError('Compiled A endpoint invalid')

        # Plan lift from the predicted A endpoint.
        up, end_up = self.phase_a._cart_plan(
            start_a, pre, 'DEPTH LIFT TO PRE-A'
        )

        _, mm, deg = self.depth_fk_error(end_up, pre)

        if mm > .5 or deg > .2:
            raise RuntimeError('Planned lift endpoint invalid')

        lift = self.phase_a._compile(
            [('DEPTH LIFT TO PRE-A', up)],
            raw_a, ip, time_scale=1.0
        )[0]

        # Validate Cartesian waypoints before any physical motion.
        for traj, target, direction, initial_z in (
            (down, a, -1, pre.pose.position.z + delta[2]/1000.),
            (up, pre, 1, a.pose.position.z + delta_a[2]/1000.)
        ):
            jt = traj.joint_trajectory
            idx = [list(jt.joint_names).index(j) for j in JOINTS]
            previous_z = initial_z

            for point in jt.points:
                joints = [point.positions[k] for k in idx]
                e, _, angle = self.depth_fk_error(joints, target)

                pose = copy.deepcopy(target)
                pose.pose.position.x += e[0]/1000.
                pose.pose.position.y += e[1]/1000.
                pose.pose.position.z += e[2]/1000.

                self.phase_a._guard_a(pose, manual=False)

                if math.hypot(e[0], e[1]) > .5 or angle > .2:
                    raise RuntimeError('Cartesian waypoint error')

                dz = pose.pose.position.z - previous_z

                if direction*dz < -.0001:
                    raise RuntimeError('Cartesian direction error')

                if direction < 0 and e[2] < -.5:
                    raise RuntimeError('Descent overshoot')

                if direction > 0 and e[2] > .5:
                    raise RuntimeError('Lift overshoot')

                previous_z = pose.pose.position.z

        _, mm, deg = self.depth_fk_error(
            planning_positions(lift['path'][-1]), pre
        )

        if mm > .5 or deg > .2:
            raise RuntimeError('Compiled lift endpoint invalid')

        if not lower['frames'] or not lift['frames']:
            raise RuntimeError('Empty compiled trajectory')

        print('FULL CYCLE PLAN READY')
        print(f'Preplanning: {time.monotonic()-started:.2f}s')

        return lower, lift


    def seed_state(self):
        q=self.live_joints()
        js=JointState()
        js.name=list(JOINTS)
        js.position=q
        rs=RobotState()
        rs.joint_state=js
        return rs


    def check_ik(self):
        if self.legacy_clearance_m is None:
            raise RuntimeError('Legacy IK/plan is PRE-A-only. Supply explicit xyz X Y Z clearance_mm. Use pick estimate for Phase A.')
        if self.pose is None:raise RuntimeError('Set XYZ first')
        req=GetPositionIK.Request()
        req.ik_request.group_name='ur_manipulator'
        req.ik_request.ik_link_name='grasp_tcp'
        req.ik_request.pose_stamped=self.pose
        req.ik_request.robot_state=self.seed_state()
        req.ik_request.avoid_collisions=True
        req.ik_request.timeout.sec=5
        resp=self.call_service(self.ik,req,12)
        if resp.error_code.val!=1:raise RuntimeError(f'IK rejected MoveIt code={resp.error_code.val}')
        jointmap=dict(zip(resp.solution.joint_state.name,resp.solution.joint_state.position))
        if not all(j in jointmap for j in JOINTS):raise RuntimeError('IK solution incomplete')
        self.valid_ik=[jointmap[j] for j in JOINTS]
        return self.valid_ik


    def plan(self):
        joints=self.check_ik()
        req=GetMotionPlan.Request()
        mr=req.motion_plan_request
        mr.group_name='ur_manipulator'
        mr.start_state=self.seed_state()
        mr.num_planning_attempts=10
        mr.allowed_planning_time=8.0
        # MoveIt trajectory ceiling, not CB3 Speed Slider setting.
        # The existing GUI/CB3 slider remains authoritative for execution speed.
        # Raise conservative planning ceiling from 5% to 20% while preserving
        # the first-trial ServoJ dynamic limits in preflight_real().
        mr.max_velocity_scaling_factor=motion_speed("grasp")[0]
        mr.max_acceleration_scaling_factor=motion_speed("grasp")[1]
        constraint=Constraints()
        from moveit_msgs.msg import JointConstraint
        for n,val in zip(JOINTS,joints):
            c=JointConstraint()
            c.joint_name=n
            c.position=val
            c.tolerance_above=math.radians(1.)
            c.tolerance_below=math.radians(1.)
            c.weight=1.
            constraint.joint_constraints.append(c)
        mr.goal_constraints=[constraint]
        resp=self.call_service(self.planner,req,25)
        r=resp.motion_plan_response
        if r.error_code.val!=1 or not r.trajectory.joint_trajectory.points:
            raise RuntimeError(f'MoveIt planning failed, code={r.error_code.val}')
        names=list(r.trajectory.joint_trajectory.joint_names)
        if set(names)!=set(JOINTS):
            raise RuntimeError('Planned joint names mismatch')
        q0=self.live_joints()  # planning equivalents, never physical RAW
        start=dict(zip(names,r.trajectory.joint_trajectory.points[0].positions))
        if max(abs(start[j]-q0[i]) for i,j in enumerate(JOINTS))>math.radians(2):
            raise RuntimeError('Plan starts >2 deg away from LIVE RTDE; reject')
        d=DisplayTrajectory()
        d.model_id='ur3e'
        d.trajectory_start=r.trajectory_start
        d.trajectory.append(r.trajectory)
        self.plan_pub.publish(d)
        # Record the exact real-robot starting revolution at planning time.
        with self.lock:
            self.last_plan = r.trajectory
            self.last_plan_time = time.monotonic()
            self.last_plan_raw_start = list(self.raw_joints) if self.raw_joints is not None else None
        return len(r.trajectory.joint_trajectory.points)


    def preflight_real(self):
        """Convert the cached MoveIt path into bounded, verified 125-Hz CB3 samples.

        Read-only: no commands to physical robot. Must be called again for execute.
        """
        import ur3e_real_executor as ex
        import ur3e_servoj_stream as stream
        from ur3e_manual_control import ready

        with self.lock:
            trajectory = self.last_plan
            stamp = self.last_plan_time
            planned_raw = list(self.last_plan_raw_start) if self.last_plan_raw_start is not None else None
            target = self.pose
            clearance = self.legacy_clearance_m
        if trajectory is None or target is None or planned_raw is None:
            raise RuntimeError('No cached MoveIt plan. Run xyz -> ik -> plan first')
        if time.monotonic() - stamp > 120.0:
            raise RuntimeError('Plan older than 120 seconds; re-run plan')
        if clearance is None or clearance < 0.10:
            raise RuntimeError('Real execution requires original TCP clearance >=100 mm')
        joint_trajectory = trajectory.joint_trajectory
        if len(joint_trajectory.points) < 2:
            raise RuntimeError('Empty MoveIt trajectory')
        if set(joint_trajectory.joint_names) != set(JOINTS):
            raise RuntimeError('MoveIt joint-name mismatch')
        config_root = Path.home() / 'ur3e_ws' / 'src' / 'ur3e_ethernet_control' / 'config'
        ip, _ = ex.load_home(str(config_root / 'home.json'))
        joint_limits = ex.read_joint_limits(str(config_root / 'joint_limits.yaml'))
        live, qd, status = ex.read_rtde(ip)
        ready(status)
        if qd is None or max(abs(v) for v in qd) > math.radians(0.2):
            raise RuntimeError('CB3 must be stationary before real execution')
        start_change = max(abs(math.degrees(a-b)) for a,b in zip(live,planned_raw))
        if start_change > 0.5:
            raise RuntimeError(f'Robot moved {start_change:.3f}deg since planning (>0.5deg). Re-plan')
        ex.assert_limits(live, joint_limits, 'RTDE live')
        points = [
            {'positions': list(p.positions),
             'time_from_start': {'sec': int(p.time_from_start.sec),
                                 'nanosec': int(p.time_from_start.nanosec)}}
            for p in joint_trajectory.points
        ]
        normalized, travel, steps = ex.normalize_candidate(
            list(joint_trajectory.joint_names), points, live, start_tolerance_deg=0.5)
        # Restrict the initial experiment to a modest single approach.
        if max(travel) > 45.0:
            raise RuntimeError(f'First trial: cumulative single-joint travel {max(travel):.2f}deg >45deg')
        if max(steps) > 5.0:
            raise RuntimeError(f'Waypoint gap {max(steps):.2f}deg >5deg')
        for p in normalized:
            ex.assert_limits(p['positions_rad_raw_j6'], joint_limits, 'MoveIt point')
        samples = stream.sample_segment(normalized, 1.0)
        if not samples:
            raise RuntimeError('No ServoJ samples')
        for q in samples:
            ex.assert_limits(q, joint_limits, '125-Hz ServoJ sample')
        # Check numerical derivatives after interpolation, never clamp silently.
        vmax, amax, jerk = stream._metrics(live, samples)
        if vmax > 0.35 or amax > 1.5:
            raise RuntimeError(f'Interpolated trajectory exceeds first-trial dynamics: '
                               f'vmax={vmax:.3f} (<=0.35 rad/s), '
                               f'amax={amax:.3f} (<=1.5 rad/s^2). No motion sent')
        if len(samples) > 25000:
            raise RuntimeError('First trial sample count too large')
        frames = []
        for q in samples:
            values = [int(round(v*stream.SCALE)) for v in q]
            if any(not(-2147483648 <= v <= 2147483647) for v in values):
                raise RuntimeError('CB3 int32 sample overflow')
            frames.append(struct.pack('!6i', *values))
        target_xyz = (target.pose.position.x, target.pose.position.y, target.pose.position.z)
        print('\n=== PHYSICAL MOTION PREFLIGHT (NO COMMAND SENT) ===')
        print('CB3:', ip)
        print('Target TCP /base_link [mm]:',*[f'{x*1000:+.2f}' for x in target_xyz])
        print('RTDE starting angles RAW [deg]:',*[f'{math.degrees(x):+.2f}' for x in live])
        print('Target ending angles RAW [deg]:',*[f'{math.degrees(x):+.2f}' for x in samples[-1]])
        print(f'Waypoints: {len(normalized)}; ServoJ frames: {len(frames)}; nominal {len(frames)*stream.DT:.2f}s')
        print(f'Peak command speed {vmax:.3f} rad/s; acceleration {amax:.3f} rad/s^2')
        print('NOTE: MoveIt collision world may not include physical table or cube.')
        return ip, frames, [list(live)] + samples, [('MANUAL GRASP APPROACH ONLY', len(frames), list(samples[-1]))], target_xyz



class PhaseAPlanner(object):
    def _guard_a(self,a,manual=False):
        c=self.node.calibration
        p=a.pose.position
        if a.header.frame_id!='base_link':raise RuntimeError('A frame must be base_link')
        if not all(math.isfinite(v) for v in (p.x,p.y,p.z)):
            raise RuntimeError('A XYZ is not finite')
        if p.z*1000. < c.min_tcp_z_mm:
            raise RuntimeError(f'A TCP Z={p.z*1000:.1f}mm below software guard {c.min_tcp_z_mm:.1f}mm')
        if not (-1.<p.x<1. and -1.<p.y<1. and p.z<1.):
            raise RuntimeError('A outside coarse workspace limits')
        # Physical table model required for automatic execution.
        if not manual:
            if c.table_mm is None or c.finger_below_mm is None:
                raise RuntimeError('Set table_top_z_mm and lowest_finger_below_tcp_mm in YAML')
            bottom_mm=p.z*1000.-c.finger_below_mm
            if bottom_mm-c.table_mm < c.min_finger_clearance_mm:
                raise RuntimeError(f'Finger/table clearance only {bottom_mm-c.table_mm:.1f} mm; minimum is {c.min_finger_clearance_mm:.1f} mm')


    def _ik(self,pose,seed):
        req=GetPositionIK.Request()
        ik=req.ik_request
        ik.group_name='ur_manipulator'; ik.ik_link_name='grasp_tcp'
        ik.pose_stamped=pose
        ik.robot_state=joint_state(seed)
        ik.avoid_collisions=True
        ik.timeout.sec=5
        r=self.node.call_service(self.node.ik,req,12)
        if r.error_code.val!=1:
            raise RuntimeError(f'MoveIt IK failed code={r.error_code.val}')
        m=dict(zip(r.solution.joint_state.name,r.solution.joint_state.position))
        if not all(n in m for n in JOINTS):
            raise RuntimeError('Incomplete IK solution')
        return [m[n] for n in JOINTS]


    def _joint_plan(self,start,goal,label,goal_tol_deg=.3):
        if max(abs(a-b) for a,b in zip(start,goal))<math.radians(min(.15,goal_tol_deg)):
            return None, list(start)
        req=GetMotionPlan.Request(); mp=req.motion_plan_request
        mp.group_name='ur_manipulator'; mp.start_state=joint_state(start)
        mp.num_planning_attempts=10; mp.allowed_planning_time=10.0
        mp.max_velocity_scaling_factor=motion_speed("grasp")[0]
        mp.max_acceleration_scaling_factor=motion_speed("grasp")[1]
        c=Constraints()
        for n,v in zip(JOINTS,goal):
            j=JointConstraint();j.joint_name=n;j.position=float(v)
            j.tolerance_above=math.radians(goal_tol_deg);j.tolerance_below=math.radians(goal_tol_deg);j.weight=1.
            c.joint_constraints.append(j)
        mp.goal_constraints=[c]
        r=self.node.call_service(self.node.planner,req,30).motion_plan_response
        if r.error_code.val!=1:
            raise RuntimeError(f'{label}: MoveIt OMPL failed code={r.error_code.val}')
        check_traj(r.trajectory,start,goal)
        return r.trajectory,end_q(r.trajectory)


    def _cart_plan(self,start,goal_pose,label,speed_scaling=None):
        req=GetCartesianPath.Request()
        req.header.frame_id='base_link'
        req.start_state=joint_state(start)
        req.group_name='ur_manipulator'
        req.link_name='grasp_tcp'
        req.waypoints=[copy.deepcopy(goal_pose.pose)]
        req.max_step=.002
        req.jump_threshold=0.0
        req.avoid_collisions=True
        if hasattr(req,'max_velocity_scaling_factor'):
            req.max_velocity_scaling_factor=motion_speed("grasp")[0] if speed_scaling is None else speed_scaling
        if hasattr(req,'max_acceleration_scaling_factor'):
            req.max_acceleration_scaling_factor=motion_speed("grasp")[1] if speed_scaling is None else speed_scaling
        response=self.node.call_service(self.cartesian,req,35.)
        if response.error_code.val!=1 or response.fraction<.999:
            raise RuntimeError(f'{label}: collision-aware Cartesian MoveIt route rejected: fraction={response.fraction:.3f}, code={response.error_code.val}')
        check_traj(response.solution,start)
        return response.solution,end_q(response.solution)


    def _compile(self,trajectories,live_raw,ip,time_scale=1.0):
        limits_file=Path.home()/'ur3e_ws/src/ur3e_ethernet_control/config/joint_limits.yaml'
        limits=ex.read_joint_limits(str(limits_file))
        raw_start=list(live_raw)
        ex.assert_limits(raw_start,limits,'phase A live start')
        products=[]
        for label,traj in trajectories:
            if traj is None:
                products.append({'label':label,'frames':[],'path':[list(raw_start)],'stages':[]})
                continue
            jt=traj.joint_trajectory
            points=[{'positions':list(p.positions),
                     'time_from_start':{'sec':int(p.time_from_start.sec),'nanosec':int(p.time_from_start.nanosec)}}
                    for p in jt.points]
            normalized,travel,steps=ex.normalize_candidate(
                list(jt.joint_names),points,raw_start,start_tolerance_deg=.5)
            if max(travel)>170.0 or max(steps)>5.0:
                raise RuntimeError(f'{label}: winding/large waypoint jump: travel={max(travel):.1f}deg, gap={max(steps):.1f}deg')
            for p in normalized:
                ex.assert_limits(p['positions_rad_raw_j6'],limits,label)
            samples=stream.sample_segment(normalized,time_scale)
            if not samples or len(samples)>25000:
                raise RuntimeError(f'{label}: invalid ServoJ sample count')
            for q in samples:
                ex.assert_limits(q,limits,label+' ServoJ')
            vmax,amax,_=stream._metrics(raw_start,samples)
            if vmax>.35 or amax>1.5:
                raise RuntimeError(f'{label}: ServoJ dynamics above verified limits (v={vmax:.3f}, a={amax:.3f})')
            frames=[]
            for q in samples:
                v=[int(round(x*stream.SCALE)) for x in q]
                if any(abs(n)>2147483647 for n in v):
                    raise RuntimeError('ServoJ integer overflow')
                frames.append(struct.pack('!6i',*v))
            products.append({'label':label,'frames':frames,
                             'path':[list(raw_start)]+samples,
                             'stages':[(label,len(samples),list(samples[-1]))]})
            raw_start=list(samples[-1])
            print(f'{label}: {len(jt.points)} MoveIt waypoints, {len(samples)} ServoJ frames, '
                  f'{len(samples)*stream.DT:.2f}s, vmax={vmax:.3f}, amax={amax:.3f}')
        return products


    def estimate_a(self):
        """THE sole geometry calculation for preview, estimate and prepare.

        Vision surface -> physical cube center -> nominal TCP -> measured residual.
        An unknown dimension blocks automatic A; no 130mm subtraction or TF replay.
        """
        n=self.node
        if n.target is None or n.pose is None:raise RuntimeError('Enter xyz X Y Z first')
        c=n.calibration
        with n.lock: capture=n.capture
        if capture is None:
            if c.horizontal_mm != 0.0:
                raise RuntimeError('No cube/camera snapshot in this run. Detect cube once.')
            seen, image_left = n.target, (0.0, 0.0)
        else:
            seen, image_left = capture
            if c.horizontal_mm != 0.0 and max(abs(a-b) for a,b in zip(seen,n.target)) > .003:
                raise RuntimeError('XYZ differs from detected cube by >3mm; use latest point')
        if c.horizontal_mm and image_left is None:
            raise RuntimeError('Image-left direction was not captured; detect while robot stationary')

        lx,ly=image_left or (0.,0.)
        x=n.target[0] + lx*c.horizontal_mm/1000.
        y=n.target[1] + (ly*c.horizontal_mm + c.base_y_offset_mm)/1000.
        self.estimated=None
        print('\n=== GRASP TARGET (single YAML calibration) ===')
        print('Vision visible SURFACE XYZ [mm]:',*[round(v*1000,2) for v in n.target])
        print('Image-left correction base XY [mm]:',round(lx*c.horizontal_mm,2),round(ly*c.horizontal_mm,2))
        print('Vertical trial residual [mm]:',c.vertical_mm,'(provisional)')

        if c.height_mm is None or c.tcp_offset_mm is None:
            print('A NOT CALCULATED: object_height_mm and tcp_center_offset_z_mm are null in YAML.')
            print('The previous 100->130mm measurement alone cannot define actual TCP at cube center.')
            return None

        # Camera detects visible top surface. Cube center is below by half its height.
        # tcp_center_offset_z_mm is nominal TCP Z relative to the physical cube center;
        # subtract positive vertical residual because previous TCP was too high.
        z=n.target[2] + (-c.height_mm/2.+c.tcp_offset_mm-c.vertical_mm)/1000.
        a=copy.deepcopy(n.pose)
        a.pose.position.x=x;a.pose.position.y=y;a.pose.position.z=z
        pre=copy.deepcopy(a);pre.pose.position.z+=c.prea_mm/1000.
        self.estimated={'a':a,'pre':pre,'capture':tuple(seen)}
        print('CANDIDATE A [mm]:',*[round(v*1000,2) for v in (x,y,z)])
        print('PRE-A = A +',c.prea_mm,'mm:',fmt(pre))
        print('Automatic execution:', 'CONFIG ENABLED' if c.auto and c.verified else 'NOT AUTHORIZED')
        try:
            self._guard_a(a,manual=False)
            print('Coarse geometry guards: PASS (not proof of physical collision clearance)')
        except RuntimeError as e:
            print('GUARD:',e)
        return self.estimated


    def prepare(self):
        if self.node.pose is None:raise RuntimeError('Enter xyz first')
        c=self.node.calibration
        if self.a_pose is not None:
            a=copy.deepcopy(self.a_pose)
            self._guard_a(a,manual=True)
            print('Using manual A:',fmt(a))
        else:
            estimate=self.estimate_a()
            if estimate is None:
                raise RuntimeError('Automatic A undefined: fill object_height_mm and tcp_center_offset_z_mm in YAML, or manually verify pick a X Y Z')
            if not (c.auto and c.verified):
                print('WARNING: calibration provisional; supervised execution required')
            a=copy.deepcopy(estimate['a'])
            print('WARNING: A is an unverified grasp candidate')
        rotate_pose_base_z(a, c.yaw_offset_deg)
        print(f'TCP yaw correction about base Z: {c.yaw_offset_deg:+.1f} deg')
        pre=copy.deepcopy(a)
        pre.pose.position.z += c.prea_mm/1000.
        print('=== PHASE A TARGETS ===')
        print('A TCP:',fmt(a));print('PRE-A TCP:',fmt(pre))
        print(f'PRE-A above A: {c.prea_mm:.1f} mm')
        config=Path.home()/'ur3e_ws/src/ur3e_ethernet_control/config'
        ip,home_raw=ex.load_home(str(config/'home.json'))
        home_q=planning_positions(home_raw)
        live_raw,qd,status=ex.read_rtde(ip)
        ready(status)
        if qd is None or max(abs(v) for v in qd)>math.radians(.2):
            raise RuntimeError('CB3 must be stationary')
        live_q=planning_positions(live_raw)
        import sys
        script_dir=Path.home()/'ur3e_ws/src/ur3e_moveit_config/scripts'
        if not (script_dir/'ur3e_pick_place_current_home.py').is_file():
            raise RuntimeError(f'Missing original MoveIt algorithm: {script_dir}')
        if str(script_dir) not in sys.path:sys.path.insert(0,str(script_dir))
        from ur3e_pick_place_current_home import plan_phase_a_only
        out=plan_phase_a_only(live_q,home_q,pre,a,self._joint_plan,self._ik,self._cart_plan)
        products=self._compile(out,live_raw,ip)
        self.prepared={'ip':ip,'created':time.monotonic(),'products':products,
                       'raw_start':list(live_raw),'prea':copy.deepcopy(pre),'a':copy.deepcopy(a)}
        # Supervised execution with geometric clearance check.
        # Existing MoveIt/RTDE/ServoJ checks remain active.
        self._guard_a(a, manual=False)
        self.state='READY'
        print('MoveIt planned Phase A. State:', self.state)
        print('Operator must verify table/finger clearance before executing.')
        return products


