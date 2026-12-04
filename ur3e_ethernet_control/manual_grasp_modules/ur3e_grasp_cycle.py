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
from .ur3e_grasp_planner import JOINTS, joint_state, fmt, check_traj, end_q, PhaseAPlanner

class GraspCycleMixin(object):
    def depth_lower(self, ip, a, pre, received, stamp, pick_cycle=False):
        # Separate supervised descent. Never use the legacy manual=True bypass.
        c = self.calibration
        self.phase_a._guard_a(a, manual=False)
        # Allow for the existing 0.5 mm modeled endpoint tolerance as well.
        floor_probe = copy.deepcopy(a)
        floor_probe.pose.position.z -= .0005
        self.phase_a._guard_a(floor_probe, manual=False)
        if time.monotonic()-received > 120 or self.get_clock().now().nanoseconds*1e-9-stamp > 120:
            raise RuntimeError('Depth capture expired; no descent')
        with self.lock:
            if self.depth_snapshot is not None:
                raise RuntimeError('New detection received; no descent on old target')
        raw, qd, status = ex.read_rtde(ip)
        ready(status)
        if qd is None or max(map(abs, qd)) > math.radians(.2):
            raise RuntimeError('Robot must be stationary at PRE-A')
        start = planning_positions(raw)
        if max(abs(x-y) for x,y in zip(start,self.live_joints())) > math.radians(.2):
            raise RuntimeError('ROS and physical RTDE starts disagree')
        delta, mm, deg = self.depth_fk_error(start,pre)
        if mm > .5 or deg > .2:
            raise RuntimeError('PRE-A actual endpoint outside 0.5mm / 0.2deg')
        # Keep planned XY and orientation; verify actual starting pose first.
        traj, endpoint = self.phase_a._cart_plan(start,a,'DEPTH LOWER TO A',speed_scaling=motion_speed("grasp")[0])
        _, mm, deg = self.depth_fk_error(endpoint,a)
        if mm > .5 or deg > .2:
            raise RuntimeError('Cartesian A endpoint outside 0.5mm / 0.2deg')
        # Check modeled TCP at every Cartesian waypoint, not just A.
        jt = traj.joint_trajectory
        idx = [list(jt.joint_names).index(j) for j in JOINTS]
        previous_z = pre.pose.position.z + .0005
        for point in jt.points:
            q = [point.positions[k] for k in idx]
            e, _, angle = self.depth_fk_error(q,a)
            pose = copy.deepcopy(a)
            pose.pose.position.x += e[0]/1000.
            pose.pose.position.y += e[1]/1000.
            pose.pose.position.z += e[2]/1000.
            self.phase_a._guard_a(pose,manual=False)
            if math.hypot(e[0],e[1]) > .5 or angle > .2 or pose.pose.position.z > previous_z + .0001 or e[2] < -.5:
                raise RuntimeError('Cartesian descent waypoint deviates from vertical target')
            previous_z = pose.pose.position.z
        item = self.phase_a._compile([('DEPTH LOWER TO A',traj)],raw,ip,time_scale=1.0)[0]
        if not item['frames']:
            raise RuntimeError('Empty descent trajectory')
        display=DisplayTrajectory(); display.model_id='ur3e'
        display.trajectory_start=joint_state(start); display.trajectory.append(traj)
        self.plan_pub.publish(display)
        print('A PLAN READY:',fmt(a))
        print('Requested descent [mm]:',c.depth_descent_mm)
        # Calculate clearance from calibrated geometry.
        required = c.depth_descent_mm + max(5.0, c.min_finger_clearance_mm) + 2.0

        q = pre.pose.orientation
        axis_z = 1.0 - 2.0 * (q.x*q.x + q.y*q.y)

        if axis_z > -math.cos(math.radians(5.0)):
            raise RuntimeError('TCP outside calibrated downward orientation')

        if c.depth_descent_mm > 20.0:
            raise RuntimeError('Descent exceeds 20mm limit')

        if c.table_mm is None or c.finger_below_mm is None:
            raise RuntimeError('Missing clearance calibration')

        gap = (
            pre.pose.position.z * 1000.0
            + delta[2]
            - c.finger_below_mm
            - c.table_mm
        )

        if not math.isfinite(gap) or gap < required:
            raise RuntimeError('Calculated finger/table clearance insufficient')

        print('Verify actual open jaws, cube, camera, entire swept path; keep people clear; use reduced slider.')
        if not pick_cycle and input('Type LOWER_TO_A to authorize descent only: ').strip() != 'LOWER_TO_A':
            print('Descent cancelled.'); return
        with self.lock:
            if self.depth_snapshot is not None:
                raise RuntimeError('Detection changed; no descent')
        latest, qd, status = ex.read_rtde(ip)
        ready(status)
        if qd is None or max(map(abs,qd)) > math.radians(.2) or max(abs(x-y) for x,y in zip(latest,raw)) > math.radians(.1):
            raise RuntimeError('Robot moved since descent planning')
        self.phase_a._guard_a(a,manual=False)
        self.phase_a._execute_segment(ip,item)
        actual,qd,status = ex.read_rtde(ip)
        ready(status)
        if qd is None or max(map(abs,qd)) > math.radians(.2):
            raise RuntimeError('Descent finished but robot stationary state unverified')
        delta,mm,deg = self.depth_fk_error(planning_positions(actual),a)
        print('A actual model TCP minus target [mm]:',[round(v,4) for v in delta])
        print(f'A ENDPOINT: {mm:.4f}mm / {deg:.4f}deg; model accuracy ' + ('PASS' if mm<=.5 and deg<=.2 else 'OUTSIDE TARGET'))
        if pick_cycle:
            if mm > .5 or deg > .2:
                raise RuntimeError('A endpoint audit failed')
            self.depth_pick_finish(ip, a, pre, pick_cycle=pick_cycle)
        else:
            print('Stopped after A command. No close, no lift. Verify physical fit.')


    def depth_pick_finish(self, ip, a, pre, pick_cycle=False):
        c = self.calibration
        raw, qd, status = ex.read_rtde(ip)
        ready(status)

        if qd is None or max(map(abs, qd)) > math.radians(.2):
            raise RuntimeError('Robot not stationary at A')

        start = planning_positions(raw)
        delta, mm, deg = self.depth_fk_error(start, a)

        if mm > .5 or deg > .2:
            raise RuntimeError('Actual A endpoint outside tolerance')

        # Plan the return to the original PRE-A before closing.
        traj, endpoint = self.phase_a._cart_plan(
            start, pre, 'DEPTH LIFT TO PRE-A'
        )

        _, mm, deg = self.depth_fk_error(endpoint, pre)

        if mm > .5 or deg > .2:
            raise RuntimeError('Lift endpoint outside tolerance')

        jt = traj.joint_trajectory
        idx = [list(jt.joint_names).index(j) for j in JOINTS]

        previous_z = a.pose.position.z + delta[2]/1000.

        for point in jt.points:
            joints = [point.positions[k] for k in idx]
            e, _, angle = self.depth_fk_error(joints, pre)

            pose = copy.deepcopy(pre)
            pose.pose.position.x += e[0]/1000.
            pose.pose.position.y += e[1]/1000.
            pose.pose.position.z += e[2]/1000.

            self.phase_a._guard_a(pose, manual=False)

            if (
                math.hypot(e[0], e[1]) > .5
                or angle > .2
                or pose.pose.position.z < previous_z - .0001
                or e[2] > .5
            ):
                raise RuntimeError('Invalid vertical lift trajectory')

            previous_z = pose.pose.position.z

        item = self.phase_a._compile(
            [('DEPTH LIFT TO PRE-A', traj)],
            raw, ip, time_scale=1.0
        )[0]

        if not item['frames']:
            raise RuntimeError('Empty lift trajectory')

        print('LIFT PLAN READY')

        if not pick_cycle and input('Type CLOSE_GRIPPER to confirm contact and close: ').strip() != 'CLOSE_GRIPPER':
            print('Cancelled. Robot remains at A.')
            return

        live, qd, status = ex.read_rtde(ip)
        ready(status)

        if (
            qd is None
            or max(map(abs, qd)) > math.radians(.2)
            or max(abs(x-y) for x,y in zip(live,raw)) > math.radians(.1)
        ):
            raise RuntimeError('Robot moved since lift planning')

        if 'STOPPED' not in dashboard(ip, 'programState').upper():
            raise RuntimeError('CB3 program must be stopped')

        # Existing GUI gripper output mapping.
        send_script(
            ip,
            'def ur3e_close_gripper():\n'
            '  set_tool_digital_out(0, False)\n'
            '  set_tool_digital_out(1, True)\n'
            'end\n'
        )

        time.sleep(1.0)
        print('GRIPPER CLOSE COMMAND SENT')

        if not pick_cycle and input('Type LIFT_WITH_OBJECT after verifying grip: ').strip() != 'LIFT_WITH_OBJECT':
            print('Lift cancelled. Robot remains at A.')
            return

        live, qd, status = ex.read_rtde(ip)
        ready(status)

        if (
            qd is None
            or max(map(abs, qd)) > math.radians(.2)
            or max(abs(x-y) for x,y in zip(live,raw)) > math.radians(.1)
        ):
            raise RuntimeError('Robot moved before lift')

        if 'STOPPED' not in dashboard(ip, 'programState').upper():
            raise RuntimeError('CB3 program must be stopped')

        self.phase_a._execute_segment(ip, item)

        actual, qd, status = ex.read_rtde(ip)
        ready(status)

        _, mm, deg = self.depth_fk_error(
            planning_positions(actual), pre
        )

        if (
            qd is None
            or max(map(abs, qd)) > math.radians(.2)
            or mm > .5 or deg > .2
        ):
            raise RuntimeError('Final PRE-A audit failed')

        print('=================================')
        print('PLAN A COMPLETE')
        print('Robot stopped at PRE-A')
        print('Gripper close command sent; physical grip not verified')
        print(f'Endpoint error: {mm:.4f}mm / {deg:.4f}deg')
        print('=================================')


    def depth_execute_cached_cycle(self, ip, lower, lift, a, pre):
        def audit(target, expected, label):
            raw, qd, status = ex.read_rtde(ip)
            ready(status)

            if qd is None or max(map(abs, qd)) > math.radians(.2):
                raise RuntimeError(label + ': robot not stationary')

            if max(abs(x-y) for x,y in zip(raw, expected)) > math.radians(.1):
                raise RuntimeError(label + ': cached joint state mismatch')

            delta, mm, deg = self.depth_fk_error(
                planning_positions(raw), target
            )

            if mm > .5 or deg > .2:
                raise RuntimeError(label + ': endpoint audit failed')

            return delta

        with self.lock:
            if self.depth_snapshot is not None:
                raise RuntimeError('Detection changed before descent')

        delta = audit(pre, lower['path'][0], 'PRE-A')

        c = self.calibration
        gap = (
            pre.pose.position.z*1000.
            + delta[2]
            - c.finger_below_mm
            - c.table_mm
        )

        required = (
            c.depth_descent_mm
            + max(5.0, c.min_finger_clearance_mm)
            + 2.0
        )

        if not math.isfinite(gap) or gap < required:
            raise RuntimeError('Actual PRE-A clearance insufficient')

        self.phase_a._guard_a(a, manual=False)

        print('EXECUTE CACHED LOWER')
        self.phase_a._execute_segment(ip, lower)

        audit(a, lift['path'][0], 'A')

        if 'STOPPED' not in dashboard(ip, 'programState').upper():
            raise RuntimeError('CB3 program still active')

        send_script(
            ip,
            'def ur3e_close_gripper():\\n'
            '  set_tool_digital_out(0, False)\\n'
            '  set_tool_digital_out(1, True)\\n'
            'end\\n'
        )

        time.sleep(1.0)

        audit(a, lift['path'][0], 'Before lift')

        if 'STOPPED' not in dashboard(ip, 'programState').upper():
            raise RuntimeError('Gripper program still active')

        print('EXECUTE CACHED LIFT')
        self.phase_a._execute_segment(ip, lift)

        audit(pre, lift['path'][-1], 'Final PRE-A')

        print('=================================')
        print('PLAN A COMPLETE')
        print('Robot stopped at PRE-A')
        print('Gripper close command sent; grip not verified')
        print('=================================')


    def pick_preview(self):
        return self.phase_a.preview()


    def pick_prepare_prea(self):
        if self.legacy_clearance_m is None:
            raise RuntimeError('PRE-A-only route requires explicit xyz X Y Z clearance_mm')
        n=self.plan();self.preflight_real()
        print('PRE-A-only plan ready:',n,'waypoints; no A/CLOSE/LIFT')


    def execute_real(self):
        """Physically execute only after explicit per-run text confirmation."""
        import ur3e_real_executor as ex
        import ur3e_servoj_stream as stream
        ip, frames, path, stages, target_xyz = self.preflight_real()
        print('\nPHYSICAL MOTION WARNING: approach-only trial, gripper I/O disabled.')
        print('Verify collision-free workspace, gripper/table clearance, and emergency stop.')
        print('Observe the CB3 pendant throughout. Stop immediately if motion is unexpected.')
        approval = input('Type MOVE_UR3_TO_APPROACH to authorize REAL motion: ').strip()
        if approval != 'MOVE_UR3_TO_APPROACH':
            print('Cancelled. Motion commands sent: 0')
            return
        # Revalidate live state after operator confirmation and before initiating stream.
        live, qd, status = ex.read_rtde(ip)
        if qd is None or max(abs(v) for v in qd) > math.radians(0.2):
            raise RuntimeError('Robot moved while waiting for confirmation')
        if max(abs(a-b) for a,b in zip(live,path[0])) > math.radians(0.5):
            raise RuntimeError('Robot start changed since preflight, aborting')
        stream.execute(
            ip, frames, path, stages,
            stream.jetson_source_ip(ip), 50051, 0.1, 300,
            start_tolerance_deg=0.5,
            confirmation='MOVE_UR3_TO_APPROACH',
            completion_label='MANUAL GRASP APPROACH COMPLETE',
            gripper_enabled=False, gui_confirmed=True)
        q, qd, status = ex.read_rtde(ip)
        errors = [math.degrees(a-b) for a,b in zip(q,path[-1])]
        print('\n=== ACTUAL CB3 JOINT ERRORS [deg] ===')
        for j, val in enumerate(errors, 1):
            print(f'J{j}: {val:+.4f} deg')
        print(f'Max abs error: {max(map(abs,errors)):.4f} deg')
        try:
            tr = self.tf_buffer.lookup_transform('base_link','grasp_tcp',rclpy.time.Time())
            t = tr.transform.translation
            achieved = [t.x,t.y,t.z]
            delta = [(v-ref)*1000 for v,ref in zip(achieved,target_xyz)]
            print('MODELED grasp_tcp /base_link [mm]:',*[f'{x*1000:+.2f}' for x in achieved])
            print('MODELED TCP vs TARGET [mm]:',*[f'{x:+.2f}' for x in delta])
            print('NOTE: modeled TCP error is NOT physical camera/hand-eye calibration error.')
        except Exception as err:
            print('TF/FK TCP comparison unavailable:', err)
        with self.lock:
            self.last_plan = None
            self.last_plan_raw_start = None
        print('Route consumed. Re-detect and re-plan before any next movement.')



class PhaseA(PhaseAPlanner):
    def __init__(self,node):
        self.node=node
        self.a_pose=None
        self.prepared=None
        self.estimated=None
        self.state='IDLE'
        self.cartesian=node.create_client(GetCartesianPath,'/compute_cartesian_path')


    def invalidate(self):
        self.prepared=None
        self.estimated=None
        if self.state not in ('AT_PRE_A_HOLD_UNVERIFIED','INCOMPLETE'):
            self.state='IDLE'


    def set_a(self,x,y,z):
        if self.node.pose is None:raise RuntimeError('Enter xyz first')
        if not all(math.isfinite(v) for v in (x,y,z)):
            raise ValueError('A must contain finite values in mm')
        a=copy.deepcopy(self.node.pose)
        a.pose.position.x=x/1000.;a.pose.position.y=y/1000.;a.pose.position.z=z/1000.
        self._guard_a(a,manual=True)
        self.a_pose=a
        self.invalidate()
        print('MANUALLY ENTERED A TCP:',fmt(a))
        print('Operator must verify finger/table collision clearance before execution.')


    def preview(self):
        print('PHASE A: CURRENT -> HOME -> PRE-A -> A -> CLOSE -> PRE-A -> STOP')
        return self.estimate_a()


    def _execute_segment(self,ip,item):
        if not item['frames']: return
        stream.execute(ip,item['frames'],item['path'],item['stages'],
                       stream.jetson_source_ip(ip),50051,.1,300,
                       start_tolerance_deg=.5,confirmation='PHASE_A_OPERATOR_CONFIRMED',
                       completion_label=item['label']+' COMPLETE',
                       gripper_enabled=False,gui_confirmed=True)


    def execute(self):
        pack=self.prepared
        if not pack or self.state!='READY':
            raise RuntimeError('Run pick prepare first; no valid phase A')
        if time.monotonic()-pack['created']>120:
            self.invalidate();raise RuntimeError('Phase A plan expired (>120s), replan')
        live,qd,status=ex.read_rtde(pack['ip'])
        ready(status)
        if qd is None or max(abs(v) for v in qd)>math.radians(.2):
            raise RuntimeError('Robot is moving')
        if max(abs(a-b) for a,b in zip(live,pack['raw_start']))>math.radians(.5):
            raise RuntimeError('Robot moved since plan; re-plan')
        print('\nREAL ROBOT PHASE A: CURRENT -> HOME -> PRE-A -> A -> CLOSE -> PRE-A')
        print('A TCP:',fmt(pack['a']))
        print('Potential physical collision with table is NOT certified by URDF/MoveIt.')
        print('Keep all people clear, pendant STOP ready; inspect table clearance.')
        if input('Type AUTHORIZE_PHASE_A to begin supervised real motion: ').strip()!='AUTHORIZE_PHASE_A':
            print('Cancelled; no physical command sent.');return
        self.state='INCOMPLETE'
        try:
            for index,item in enumerate(pack['products']):
                label=item['label']
                if label=='LOWER TO A':
                    if input('Type LOWER_TO_A after verifying path clearance: ').strip()!='LOWER_TO_A':
                        raise RuntimeError('Lowering cancelled. Robot stays where it is.')
                if label=='LIFT TO PRE-A':
                    if input('Type LIFT_WITH_OBJECT after verifying gripper physically holds cube: ').strip()!='LIFT_WITH_OBJECT':
                        raise RuntimeError('Lift cancelled. Robot stays at A.')
                self._execute_segment(pack['ip'],item)
                if label=='LOWER TO A':
                    # The same tool output mapping as GUI: TO0 OFF; TO1 ON.
                    live,qd,status=ex.read_rtde(pack['ip']);ready(status)
                    if qd is None or max(abs(v) for v in qd)>math.radians(.2):
                        raise RuntimeError('Not stationary at A: cannot close gripper')
                    if 'STOPPED' not in dashboard(pack['ip'],'programState').upper():
                        raise RuntimeError('CB3 still running URScript: cannot send standalone gripper I/O')
                    print('At A: gripper close command TO0=False, TO1=True (no jaw feedback).')
                    if input('Type CLOSE_GRIPPER to command gripper: ').strip()!='CLOSE_GRIPPER':
                        raise RuntimeError('Gripper close cancelled; robot stays at A.')
                    send_script(pack['ip'],'def ur3e_close_gripper():\n  set_tool_digital_out(0, False)\n  set_tool_digital_out(1, True)\nend\n')
                    time.sleep(1.0)
            self.state='AT_PRE_A_HOLD_UNVERIFIED'
            print('PHASE A complete: stopped at PRE-A. Object grip NOT sensor-confirmed. B NOT MOVED.')
            self.prepared=None
        except BaseException:
            print('PHASE A interrupted; do not assume object is held. Inspect robot before retrying.')
            raise


