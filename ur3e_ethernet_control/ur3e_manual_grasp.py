#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "manual_grasp_modules"))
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


from manual_grasp_modules.ur3e_grasp_calibration import GraspCalibration, image_left_in_base, rotate_pose_base_z
from manual_grasp_modules.ur3e_grasp_planner import JOINTS, GraspPlannerMixin, joint_state, fmt, check_traj, end_q
from manual_grasp_modules.ur3e_grasp_cycle import GraspCycleMixin, PhaseA

class ManualGrasp(GraspPlannerMixin, GraspCycleMixin, Node):
    def __init__(self):
        super().__init__('ur3e_manual_grasp')
        self.latest = None
        self.latest_time = 0.
        self.latest_capture_stamp = None
        self.depth_snapshot = None
        self.joints = None  # planning-only equivalents
        self.raw_joints = None  # RTDE physical multi-turn angles, read-only
        self.joint_time = 0.
        self.calibration = GraspCalibration.load()
        self.capture = None  # (base point, camera image-left direction, optional TF stamp)
        self.target = None
        self.legacy_clearance_m = None
        self.pose = None
        self.valid_ik = None
        self.last_plan = None
        self.last_plan_time = 0.0
        self.last_plan_raw_start = None
        self.phase_a = PhaseA(self)
        self.lock = threading.RLock()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(PointStamped, '/ur3e_vision/object_point_base', self.got_point, 10)
        self.create_subscription(String, '/ur3e_vision/detection', self.got_depth_geometry, 10)
        self.create_subscription(JointState, '/ur3/real_joint_states', self.got_joints, 10)
        self.prompt = self.create_publisher(String, '/ur3e_vision/object_prompt', 10)
        self.target_pub = self.create_publisher(PoseStamped, '/ur3e_manual_grasp/target_pose', 10)
        self.markers = self.create_publisher(MarkerArray, '/ur3e_manual_grasp/markers', 10)
        self.plan_pub = self.create_publisher(DisplayTrajectory, '/display_planned_path', 10)
        self.ik = self.create_client(GetPositionIK, '/compute_ik')
        self.fk = self.create_client(GetPositionFK, '/compute_fk')
        self.planner = self.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.create_timer(0.5, self.publish_target)


    def got_point(self, msg):
        if msg.header.frame_id != 'base_link':
            self.get_logger().warning('Ignored point not in base_link')
            return
        point=(msg.point.x,msg.point.y,msg.point.z)
        if not all(math.isfinite(v) for v in point):return

        # Snapshot the direction together with the detected BASE point. No later
        # historical TF lookup, no timeout for a stationary cube.
        direction=None
        try:
            from rclpy.time import Time
            tr=self.tf_buffer.lookup_transform('base_link','camera_color_optical_frame',
                                               Time.from_msg(msg.header.stamp))
            direction=image_left_in_base(tr.transform.rotation)
        except Exception:
            # Safe fallback ONLY while robot is stationary. The base point is
            # already valid and the robot's eye-in-hand camera is not moving.
            with self.lock:
                recent_joints=self.joint_time and time.monotonic()-self.joint_time<1.0
                velocities=getattr(self,'joint_velocities',None)
                stationary=recent_joints and velocities is not None and max(abs(v) for v in velocities)<math.radians(.1)
            if stationary:
                try:
                    tr=self.tf_buffer.lookup_transform('base_link','camera_color_optical_frame',rclpy.time.Time())
                    direction=image_left_in_base(tr.transform.rotation)
                except Exception:pass
        with self.lock:
            self.latest=point
            self.latest_time=time.monotonic()
            self.latest_capture_stamp=msg.header.stamp
            self.capture=(point,direction)
        if direction is None:
            self.get_logger().warning('Cube XYZ saved; image-left TF unavailable. Lateral correction will be blocked.')


    def got_depth_geometry(self, msg):
        # Read-only snapshot. Never feed the legacy surface-point execution path.
        with self.lock:
            self.depth_snapshot = None
            try:
                d = json.loads(msg.data)
                g = d.get('rgbd_geometry') or {}
                if (d.get('recognition_valid') is not True or
                    d.get('depth_geometry_valid') is not True or
                    g.get('base_frame') != 'base_link' or
                    g.get('base_tf_status') != 'ok' or
                    g.get('geometry_quality') != 'candidate_good' or
                    g.get('quality_flags')):
                    return
                self.depth_snapshot = (d, time.monotonic())
            except (ValueError, TypeError, AttributeError):
                return


    def got_joints(self,msg):
        d=dict(zip(msg.name,msg.position))
        v=dict(zip(msg.name,msg.velocity)) if len(msg.velocity)==len(msg.name) else {}
        if all(j in d and math.isfinite(d[j]) for j in JOINTS):
            with self.lock:
                self.raw_joints=[d[j] for j in JOINTS]
                self.joints=planning_positions(self.raw_joints)
                self.joint_velocities=[v[j] for j in JOINTS] if all(j in v and math.isfinite(v[j]) for j in JOINTS) else None
                self.joint_time=time.monotonic()


    def live_joints(self):
        with self.lock:
            if self.joints is None or time.monotonic()-self.joint_time>2.0:
                raise RuntimeError('RTDE joint_states missing or stale (>2s)')
            return self.joints[:]


    def current_orientation(self):
        tr=self.tf_buffer.lookup_transform('base_link','grasp_tcp',rclpy.time.Time())
        q=tr.transform.rotation
        return q.x,q.y,q.z,q.w


    def set_target(self,point_mm,clearance_mm=None):
        if len(point_mm)!=3 or any(not math.isfinite(v) for v in point_mm):
            raise ValueError('XYZ requires three finite millimeter values')
        if clearance_mm is not None and not 50<=clearance_mm<=200:
            raise ValueError('Legacy PRE-A-only clearance must be 50..200mm')
        self.target=tuple(v/1000. for v in point_mm)
        self.legacy_clearance_m=None if clearance_mm is None else clearance_mm/1000.
        self.pose=None
        self.valid_ik=None
        self.last_plan=None
        self.last_plan_raw_start=None
        self.phase_a.a_pose=None
        self.phase_a.invalidate()
        return self.make_pose()


    def calib_status(self):
        self.calibration.describe()


    def set_calib(self,arg):
        if arg=='status':return self.calib_status()
        if arg!='reload':raise ValueError('calib status | calib reload (edit grasp_calibration.yaml)')
        self.calibration=GraspCalibration.load()
        self.phase_a.a_pose=None
        self.phase_a.invalidate()
        self.calib_status()


    def make_pose(self):
        # A surface marker is NOT a grasp target. The optional explicit clearance
        # retains the old PRE-A-only manual test path, separately from Phase A.
        self.live_joints()
        if self.target is None:raise RuntimeError('No cube XYZ')
        p=PoseStamped();p.header.frame_id='base_link'
        p.header.stamp=self.get_clock().now().to_msg()
        p.pose.position.x,p.pose.position.y,p.pose.position.z=self.target
        p.pose.position.z+=self.legacy_clearance_m or 0.0
        (p.pose.orientation.x,p.pose.orientation.y,p.pose.orientation.z,
         p.pose.orientation.w)=self.current_orientation()
        if self.legacy_clearance_m is not None and not (0.05<p.pose.position.z<1.):
            raise ValueError('Legacy approach target outside safe Z range')
        self.pose=p
        return p


    def publish_target(self):
        with self.lock:
            p=self.pose
        if p is None or self.legacy_clearance_m is None:
            return
        p.header.stamp=self.get_clock().now().to_msg()
        self.target_pub.publish(p)
        ma=MarkerArray()
        m=Marker()
        m.header=p.header
        m.ns='manual_grasp_target'
        m.id=0
        m.type=Marker.ARROW
        m.action=Marker.ADD
        m.pose=p.pose
        m.scale.x=0.11
        m.scale.y=0.012
        m.scale.z=0.012
        m.color.r=0.0
        m.color.g=0.8
        m.color.b=1.0
        m.color.a=1.0
        ma.markers.append(m)
        self.markers.publish(ma)


    def call_service(self,client,request,timeout=20.):
        if not client.wait_for_service(timeout_sec=3.):
            raise RuntimeError('Service unavailable: '+client.srv_name)
        future=client.call_async(request)
        start=time.monotonic()
        while not future.done() and time.monotonic()-start<timeout:
            time.sleep(0.05)
        if not future.done():
            raise RuntimeError('Service timed out: '+client.srv_name)
        if future.exception():
            raise RuntimeError(str(future.exception()))
        return future.result()



def main():
    rclpy.init()
    node=ManualGrasp()
    executor=MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    t=threading.Thread(target=executor.spin,daemon=True)
    t.start()
    print('\nUR3 MANUAL GRASP | PHASE A SUPERVISED | tool I/O on confirmed contact stage')
    print('Commands: detect <name> | latest | xyz X Y Z | calib status/reload | pick preview/estimate | pick a X Y Z | pick prepare/execute/status | ik/plan/preflight/execute (LEGACY PRE-A ONLY, explicit clearance) | status | quit')
    print('XYZ in mm = visible surface point. For Phase A, PRE-A = A + YAML height; no default 100mm.')
    print('Depth: depth preview | depth ik | depth plan | depth run (supervised PRE-A then guarded A; no tool I/O)')
    try:
        while rclpy.ok():
            parts=input('grasp> ').strip().split()
            if not parts: continue
            cmd=parts[0].lower()
            try:
                if cmd in ('quit','exit'): break
                if cmd=='detect':
                    if len(parts)<2: raise ValueError('detect a green cube')
                    m=String(); m.data=' '.join(parts[1:]); node.prompt.publish(m)
                    print('Prompt sent; wait for detector then use latest')
                elif cmd=='depth':
                    if len(parts)!=2 or parts[1] not in ('preview','ik','plan','run'):
                        raise ValueError('depth preview | depth ik | depth plan | depth run')
                    node.depth_preview(check_ik=parts[1] in ('ik','plan','run'), plan_preview=parts[1] in ('plan','run'), run=parts[1]=='run')
                elif cmd=='latest':
                    with node.lock: pt,age=node.latest, time.monotonic()-node.latest_time
                    if pt is None: print('No object point received')
                    else: print('Visible surface XYZ [mm]:',*[round(x*1000,2) for x in pt],f'age={age:.1f}s (NOT geometric center)')
                elif cmd=='xyz':
                    if len(parts) not in (4,5):raise ValueError('xyz X Y Z [clearance_mm]')
                    p=node.set_target([float(v) for v in parts[1:4]],float(parts[4]) if len(parts)==5 else None)
                    print('Surface selected [m]:',*node.target)
                    print('Next: pick estimate (no nominal 100mm clearance used)')
                elif cmd=='calib':
                    if len(parts)!=2: raise ValueError('calib status | reload')
                    node.set_calib(parts[1])
                elif cmd=='pick':
                    if len(parts)<2:
                        raise ValueError('pick preview | pick estimate | pick a X Y Z | pick prepare | pick execute | pick status')
                    sub=parts[1].lower()
                    if sub=='preview' and len(parts)==2:
                        node.phase_a.preview()
                    elif sub=='estimate' and len(parts)==2:
                        node.phase_a.estimate_a()
                    elif sub=='a' and len(parts)==5:
                        node.phase_a.set_a(*(float(x) for x in parts[2:]))
                    elif sub=='prepare' and len(parts)==2:
                        node.phase_a.prepare()
                    elif sub=='status' and len(parts)==2:
                        print('Phase A state:',node.phase_a.state)
                        print('Manual A supplied:',node.phase_a.a_pose is not None)
                        print('Auto A candidate:',node.phase_a.estimated is not None)
                        print('Plan prepared:',node.phase_a.prepared is not None)
                        print('Phase B disabled; no movement to B without a future user selection.')
                        print('Grip not sensor-confirmed; operator observation required.')
                    elif sub in ('execute','run','grasp') and len(parts)==2:
                        node.phase_a.execute()
                    else:
                        raise ValueError('pick preview | pick estimate | pick a X Y Z | pick prepare | pick execute | pick status')
                elif cmd=='ik':
                    q=node.check_ik()
                    print('Collision-aware IK candidate [deg]:',*[round(math.degrees(x),2) for x in q])
                elif cmd=='test':
                    if len(parts) != 2 or parts[1].lower() not in ('c1','c2','c3','c4'):
                        raise ValueError('Usage: test c1 | test c2 | test c3 | test c4')

                    node.depth_preview(
                        check_ik=True,
                        plan_preview=True,
                        run=True,
                        pick_cycle=False,
                        force_candidate=int(parts[1][1])
                    )
                elif cmd=='plan' and parts[1:]==['a']:
                    node.depth_preview(
                        check_ik=True,
                        plan_preview=True,
                        run=True,
                        pick_cycle=True
                    )
                elif cmd=='plan':
                    n=node.plan();print(f'MoveIt plan: {n} points. NO physical execution. Next: preflight -> execute (manual confirmation).')
                elif cmd=='preflight':
                    node.preflight_real()
                elif cmd=='execute':
                    node.execute_real()
                elif cmd=='status':
                    q=node.live_joints()
                    with node.lock: raw = list(node.raw_joints) if node.raw_joints is not None else []
                    print('RTDE RAW joints [deg]:', *[round(math.degrees(x),2) for x in raw])
                    print('MoveIt planning equivalents [deg]:',*[round(math.degrees(x),2) for x in q])
                    print('Has target:',node.pose is not None)
                else: print('Unknown command')
            except Exception as e:
                print('ERROR:',e)
    except (KeyboardInterrupt,EOFError):pass
    finally:
        executor.shutdown(timeout_sec=3.0)
        t.join(timeout=3.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__': main()
