#!/usr/bin/env python3
"""UR3e simulation motion client (ROS 2 Humble, MoveIt 2).

Uses the existing ur_manipulator group, grasp_tcp tip, and MoveIt services.
No URScript, direct Ethernet commands, URDF edits or gripper motor commands.
"""
import argparse
import copy
import math
import sys
import time
import xml.etree.ElementTree as ET

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Quaternion
from controller_manager_msgs.srv import ListHardwareComponents, ListControllers
from rcl_interfaces.srv import GetParameters
from moveit_msgs.srv import (GetPositionFK, GetPositionIK, GetMotionPlan,
                             GetCartesianPath, GetStateValidity,
                             GetPlanningScene, ApplyPlanningScene)
from moveit_msgs.msg import (Constraints, JointConstraint, PlanningSceneComponents,
                             CollisionObject)
from moveit_msgs.action import ExecuteTrajectory

NAMES = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
         'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
FRAME = 'base_link'
TCP = 'grasp_tcp'
GROUP = 'ur_manipulator'
TEST_PREFIXES = ('ur3e_scan_', 'ur3e_test_', 'ur3e_probe_', 'ur3e_auto_')


def finite(*vals):
    if not all(math.isfinite(v) for v in vals):
        raise ValueError('Non-finite coordinate/angle is not allowed')


def quat_mul(a, b):
    return Quaternion(x=a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
                      y=a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
                      z=a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,
                      w=a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z)


def axis_quat(axis, radians):
    s = math.sin(radians / 2.0)
    c = math.cos(radians / 2.0)
    xyz = {'x': (s, 0.0, 0.0), 'y': (0.0, s, 0.0),
           'z': (0.0, 0.0, s)}[axis]
    return Quaternion(x=xyz[0], y=xyz[1], z=xyz[2], w=c)


def rpy_quat(roll, pitch, yaw):
    # Fixed-frame XYZ (Rz(yaw) * Ry(pitch) * Rx(roll)); input radians.
    return quat_mul(axis_quat('z', yaw), quat_mul(
        axis_quat('y', pitch), axis_quat('x', roll)))


def pos_error(a, b):
    return math.sqrt(sum((getattr(a.position, k) - getattr(b.position, k))**2
                         for k in ('x', 'y', 'z')))


def rot_error(a, b):
    qa, qb = a.orientation, b.orientation
    na = math.sqrt(sum(getattr(qa, k)**2 for k in ('x','y','z','w')))
    nb = math.sqrt(sum(getattr(qb, k)**2 for k in ('x','y','z','w')))
    if na < 1e-9 or nb < 1e-9:
        return float('inf')
    dot = abs(sum(getattr(qa, k)*getattr(qb, k)
                  for k in ('x','y','z','w'))/(na*nb))
    return math.degrees(2*math.acos(min(1.0, max(0.0, dot))))


class Motion:
    def __init__(self):
        self._ros_context = rclpy.context.Context()
        rclpy.init(context=self._ros_context)
        self.node = rclpy.create_node(
            'ur3e_motion_cli',
            context=self._ros_context
        )
        self.q = {}
        self.last_state_time = 0.0
        self.sub = self.node.create_subscription(
            JointState, '/joint_states', self._on_joint, qos_profile_sensor_data)
        self.clients = {}
        self._executor = SingleThreadedExecutor(context=self._ros_context)
        self._executor.add_node(self.node)

    def close(self):
        try:
            self._executor.remove_node(self.node)
            self._executor.shutdown()
        finally:
            self.node.destroy_node()
            if self._ros_context.ok():
                self._ros_context.shutdown()

    def _on_joint(self, msg):
        values = dict(zip(msg.name, msg.position))
        if all(n in values for n in NAMES) and all(math.isfinite(values[n]) for n in NAMES):
            self.q = {n: float(values[n]) for n in NAMES}
            self.last_state_time = time.monotonic()

    def spin(self, seconds=0.2):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self._executor.spin_once(
                timeout_sec=max(0.0, min(0.1, end-time.monotonic()))
            )

    def joint_state(self):
        end = time.monotonic() + 10
        while (len(self.q) != 6 or time.monotonic() - self.last_state_time > 0.7):
            if time.monotonic() > end:
                raise RuntimeError('No fresh /joint_states for all 6 joints')
            self.spin(0.1)
        return self.q.copy()

    def client(self, srv_type, name):
        if name not in self.clients:
            c = self.node.create_client(srv_type, name)
            if not c.wait_for_service(timeout_sec=10):
                raise RuntimeError('Missing ROS service: ' + name)
            self.clients[name] = c
        return self.clients[name]

    def call(self, srv_type, name, req, timeout=20):
        fut = self.client(srv_type, name).call_async(req)
        self._executor.spin_until_future_complete(fut, timeout_sec=timeout)
        if not fut.done() or fut.result() is None:
            raise RuntimeError(f'{name}: failed or timed out')
        return fut.result()

    @staticmethod
    def fill(robot_state, q):
        robot_state.is_diff = False
        robot_state.joint_state.name = list(NAMES)
        robot_state.joint_state.position = [q[n] for n in NAMES]

    def fk(self, q):
        req = GetPositionFK.Request()
        req.header.frame_id = FRAME
        req.fk_link_names = [TCP]
        self.fill(req.robot_state, q)
        res = self.call(GetPositionFK, '/compute_fk', req)
        if res.error_code.val != 1 or not res.pose_stamped:
            raise RuntimeError('MoveIt FK failed')
        return res.pose_stamped[0].pose

    def check_state(self, q):
        req = GetStateValidity.Request()
        req.group_name = GROUP
        self.fill(req.robot_state, q)
        res = self.call(GetStateValidity, '/check_state_validity', req)
        if not res.valid:
            contacts = [(c.contact_body_1, c.contact_body_2)
                        for c in res.contacts[:5]]
            raise RuntimeError(f'Robot state invalid/collision: {contacts}')

    def world_test_objects(self):
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        scene = self.call(GetPlanningScene, '/get_planning_scene', req).scene
        return [o.id for o in scene.world.collision_objects
                if o.id.startswith(TEST_PREFIXES)]

    def cleanup_tests(self):
        ids = self.world_test_objects()
        if not ids:
            print('No old ur3e test boxes in Planning Scene')
            return
        for item in ids:
            obj = CollisionObject()
            obj.header.frame_id = FRAME
            obj.id = item
            obj.operation = CollisionObject.REMOVE
            req = ApplyPlanningScene.Request()
            req.scene.is_diff = True
            req.scene.robot_state.is_diff = True
            req.scene.world.collision_objects = [obj]
            res = self.call(ApplyPlanningScene, '/apply_planning_scene', req)
            if not res.success:
                raise RuntimeError('Failed to remove: '+item)
            print('Removed:', item)
        remaining = self.world_test_objects()
        if remaining:
            raise RuntimeError('Still present: '+repr(remaining))
        print('Planning Scene cleanup verified')

    def ik(self, q, target):
        req = GetPositionIK.Request()
        ik = req.ik_request
        ik.group_name = GROUP
        ik.ik_link_name = TCP
        ik.avoid_collisions = True
        ik.timeout.sec = 5
        self.fill(ik.robot_state, q)
        ik.pose_stamped.header.frame_id = FRAME
        ik.pose_stamped.pose = target
        res = self.call(GetPositionIK, '/compute_ik', req, timeout=12)
        if res.error_code.val != 1:
            raise RuntimeError(f'IK failed: code={res.error_code.val}. '
                               'Choose a reachable pose/avoid singularity')
        vals = dict(zip(res.solution.joint_state.name,
                        res.solution.joint_state.position))
        if any(n not in vals for n in NAMES):
            raise RuntimeError('IK did not return all 6 joints')
        solution = {n: vals[n] for n in NAMES}
        self.check_state(solution)
        achieved = self.fk(solution)
        if pos_error(achieved, target) > .002 or rot_error(achieved, target) > 2:
            raise RuntimeError('IK/FK pose inconsistency')
        return solution

    def joint_plan(self, current, goal):
        self.check_state(current)
        self.check_state(goal)
        if max(abs(goal[n]-current[n]) for n in NAMES) > math.radians(90):
            raise RuntimeError('Joint change > 90 deg in one command; split motion')
        req = GetMotionPlan.Request()
        mp = req.motion_plan_request
        mp.group_name = GROUP
        mp.pipeline_id = 'ompl'
        mp.allowed_planning_time = 8.0
        mp.num_planning_attempts = 8
        mp.max_velocity_scaling_factor = .10
        mp.max_acceleration_scaling_factor = .10
        self.fill(mp.start_state, current)
        constraints = Constraints()
        for n in NAMES:
            jc = JointConstraint()
            jc.joint_name = n
            jc.position = float(goal[n])
            jc.tolerance_above = .003
            jc.tolerance_below = .003
            jc.weight = 1.0
            constraints.joint_constraints.append(jc)
        mp.goal_constraints = [constraints]
        res = self.call(GetMotionPlan, '/plan_kinematic_path', req,
                        timeout=18).motion_plan_response
        if res.error_code.val != 1:
            raise RuntimeError(f'OMPL planning failed: {res.error_code.val}')
        return res.trajectory

    def cart_plan(self, start, poses, max_step=.002):
        self.check_state(start)
        if not poses:
            raise RuntimeError('No waypoints')
        req = GetCartesianPath.Request()
        req.header.frame_id = FRAME
        req.group_name = GROUP
        req.link_name = TCP
        self.fill(req.start_state, start)
        req.waypoints = poses
        req.max_step = max_step     # 2 mm normally; gentler angular sampling for pivot
        req.jump_threshold = 0.0     # manual joint-step validation below
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = .10
        req.max_acceleration_scaling_factor = .10
        res = self.call(GetCartesianPath, '/compute_cartesian_path', req,
                        timeout=40)
        print(f'Cartesian completion: {res.fraction*100:.2f}%')
        if res.error_code.val != 1 or res.fraction < .999:
            raise RuntimeError('Cartesian path incomplete; nothing executed')
        return res.solution

    def validate(self, traj, start, endpoint_pose=None, cart=False):
        jt = traj.joint_trajectory
        if set(jt.joint_names) != set(NAMES) or len(jt.points) < 2:
            raise RuntimeError('Invalid joint trajectory')
        states = [dict(zip(jt.joint_names, p.positions)) for p in jt.points]
        if any(len(s)!=6 or not all(math.isfinite(s[n]) for n in NAMES)
               for s in states):
            raise RuntimeError('Invalid trajectory positions')
        if any(abs(states[0][n]-start[n]) > .02 for n in NAMES):
            raise RuntimeError('Planned start != actual start')
        maxstep = max(abs(states[i][n]-states[i-1][n])
                      for i in range(1, len(states)) for n in NAMES)
        maxdelta = max(abs(q[n]-start[n]) for q in states for n in NAMES)
        limit_step = math.radians(1 if cart else 15)
        limit_total = math.radians(35 if cart else 90)
        if maxstep > limit_step or maxdelta > limit_total:
            raise RuntimeError(f'Joint jump/change exceeds guard: '
                               f'{math.degrees(maxstep):.3f}/'
                               f'{math.degrees(maxdelta):.3f} deg')
        times = [p.time_from_start.sec + p.time_from_start.nanosec*1e-9
                 for p in jt.points]
        if times[-1] <= 0 or times[-1] > 120 or any(
                b <= a for a, b in zip(times, times[1:])):
            raise RuntimeError('Trajectory time invalid')
        if endpoint_pose is not None:
            end_pose = self.fk(states[-1])
            if pos_error(end_pose, endpoint_pose) > .002 or rot_error(end_pose, endpoint_pose) > 2:
                raise RuntimeError('Planned TCP endpoint mismatch')
        print(f'PLAN OK | {len(jt.points)} points | {times[-1]:.2f}s | '
              f'max joint step {math.degrees(maxstep):.3f} deg')
        return times[-1]

    def assert_gazebo_controller(self):
        # Fail closed: verify ROS 2 Humble hardware against the Gazebo URDF.
        # Some Humble builds do not expose the plugin name in this service.
        hw = self.call(ListHardwareComponents,
                       '/controller_manager/list_hardware_components',
                       ListHardwareComponents.Request(), timeout=10)
        components = list(getattr(hw, 'component', []))
        if len(components) != 1 or components[0].name != 'UR3eSystem':
            raise RuntimeError('Unexpected hardware components: ' +
                               repr([c.name for c in components]))
        component = components[0]
        if getattr(component.state, 'id', 0) != 3:
            raise RuntimeError('UR3eSystem hardware is not ACTIVE')

        req = GetParameters.Request()
        req.names = ['robot_description']
        description = self.call(GetParameters,
                                '/robot_state_publisher/get_parameters',
                                req, timeout=10)
        if len(description.values) != 1 or not description.values[0].string_value:
            raise RuntimeError('Missing robot_description from Gazebo launch')
        try:
            root = ET.fromstring(description.values[0].string_value)
        except ET.ParseError as exc:
            raise RuntimeError('Invalid robot_description XML') from exc
        configs = [(x.attrib.get('name', ''),
                    (x.findtext('./hardware/plugin') or '').strip())
                   for x in root.findall('.//ros2_control')]
        expected = ('UR3eSystem', 'gz_ros2_control/GazeboSimSystem')
        if configs != [expected]:
            raise RuntimeError('Expected Gazebo hardware in robot_description, found: '
                               + repr(configs))
        reported = (getattr(component, 'plugin_name', '') or
                    getattr(component, 'class_type', '') or '').strip()
        if reported and reported != expected[1]:
            raise RuntimeError('Running hardware plugin differs from URDF: '+repr(reported))
        interfaces = {i.name for i in component.command_interfaces
                      if getattr(i, 'is_available', False)}
        required = {n + '/position' for n in NAMES}
        if not required.issubset(interfaces):
            raise RuntimeError('Missing active UR3e position interfaces: '
                               + repr(sorted(required - interfaces)))

        controllers = self.call(ListControllers,
                                '/controller_manager/list_controllers',
                                ListControllers.Request(), timeout=10)
        active = {c.name for c in controllers.controller if c.state == 'active'}
        if 'joint_trajectory_controller' not in active:
            raise RuntimeError('joint_trajectory_controller is not active')
        print('Gazebo verified: UR3eSystem / gz_ros2_control/GazeboSimSystem '
              '(robot_description + ros2_control + active controller)')

    def execute(self, traj, start, duration, yes):
        if not yes:
            print('PLAN-ONLY: no robot movement (append --execute --sim-only)')
            return False
        self.assert_gazebo_controller()
        stale = self.world_test_objects()
        if stale:
            raise RuntimeError('Old test obstacle(s) present: '+repr(stale)+
                               '. Run cleanup-test first')
        self.spin(.4)
        latest = self.joint_state()
        if any(abs(latest[n]-start[n]) > .02 for n in NAMES):
            raise RuntimeError('Robot moved since planning; re-plan')
        action = ActionClient(self.node, ExecuteTrajectory, '/execute_trajectory')
        if not action.wait_for_server(timeout_sec=10):
            raise RuntimeError('MoveIt execute action unavailable')
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = traj
        f = action.send_goal_async(goal)
        self._executor.spin_until_future_complete(f, timeout_sec=10)
        if not f.done() or f.result() is None or not f.result().accepted:
            raise RuntimeError('Execute action not accepted')
        handle = f.result()
        print('Executing in Gazebo...')
        result_future = handle.get_result_async()
        self._executor.spin_until_future_complete(result_future,
                                         timeout_sec=max(60., duration*4+15))
        if not result_future.done():
            print('Execution timeout; requesting cancellation')
            cancel = handle.cancel_goal_async()
            self._executor.spin_until_future_complete(cancel, timeout_sec=10)
            raise RuntimeError('Execute timeout; verify robot is stopped')
        result = result_future.result()
        if result is None or result.status != 4 or result.result.error_code.val != 1:
            raise RuntimeError('MoveIt execute failed: '+repr(result))
        self.spin(.7)
        print('EXECUTE OK')
        return True

    def report(self, target):
        q = self.joint_state()
        p = self.fk(q)
        pos = pos_error(p, target)*1000
        rot = rot_error(p, target)
        print('TCP actual [m]:', ', '.join(f'{getattr(p.position,k):.5f}'
                                              for k in ('x','y','z')))
        print(f'TCP endpoint error: {pos:.3f} mm, orientation: {rot:.4f} deg')


def make_poses(current, a):
    if a.mode == 'line':
        vals = [a.dx, a.dy, a.dz]
        finite(*vals)
        if not (0 < math.sqrt(sum(v*v for v in vals)) <= 60):
            raise ValueError('Line length must be 0-60 mm')
        target = copy.deepcopy(current)
        for key, delta in zip(('x','y','z'), vals):
            setattr(target.position, key, getattr(target.position,key)+delta/1000.)
        return [target]
    if a.mode == 'pivot':
        finite(a.angle)
        if not 0 < abs(a.angle) <= 45:
            raise ValueError('Pivot angle must be within +/-45 deg, nonzero')
        count = max(2, math.ceil(abs(a.angle)/3.))
        poses = []
        for k in range(1, count+1):
            p = copy.deepcopy(current)
            p.orientation = quat_mul(axis_quat(a.axis, math.radians(a.angle*k/count)),
                                     current.orientation)
            poses.append(p)
        return poses
    if a.mode == 'orbit':
        cz = current.position.z if a.cz is None else a.cz
        finite(a.cx, a.cy, cz, a.angle)
        if not 0 < abs(a.angle) <= 60:
            raise ValueError('Orbit angle must be within +/-60 deg, nonzero')
        center = (a.cx, a.cy, cz)
        offset = [getattr(current.position,k)-v
                  for k,v in zip(('x','y','z'), center)]
        ax = {'x':0, 'y':1, 'z':2}[a.axis]
        plane_r = math.sqrt(sum(offset[i]**2 for i in range(3) if i != ax))
        if not .01 <= plane_r <= .4:
            raise ValueError('Orbit radius around selected axis must be 10-400 mm')
        count = max(2, math.ceil(abs(a.angle)/3.))
        poses = []
        for k in range(1, count+1):
            th = math.radians(a.angle*k/count)
            c,s = math.cos(th), math.sin(th)
            ox, oy, oz = offset
            if a.axis == 'x':
                rot = (ox, c*oy-s*oz, s*oy+c*oz)
            elif a.axis == 'y':
                rot = (c*ox+s*oz, oy, -s*ox+c*oz)
            else:
                rot = (c*ox-s*oy, s*ox+c*oy, oz)
            p = copy.deepcopy(current)
            for key, v, off in zip(('x','y','z'), center, rot):
                setattr(p.position, key, v+off)
            if a.rotate_tool:
                p.orientation = quat_mul(axis_quat(a.axis, th), current.orientation)
            poses.append(p)
        return poses
    raise ValueError('Unknown Cartesian mode')


def main():
    parser = argparse.ArgumentParser(description='UR3e MoveIt simulation CLI; plan-only by default')
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('status', help='Current joint positions and grasp_tcp pose')
    sub.add_parser('cleanup-test', help='Remove ONLY old ur3e_* test obstacles')
    pose = sub.add_parser('grasp', aliases=['pose'],
                          help='Move grasp_tcp to absolute XYZ in base_link [m]')
    for axis in ('x','y','z'):
        pose.add_argument('--'+axis, type=float, required=True)
    for axis in ('roll','pitch','yaw'):
        pose.add_argument('--'+axis, type=float, help='Orientation in degrees; all 3 or none')
    line = sub.add_parser('line', help='Cartesian translation in base_link [mm]')
    for axis in ('dx','dy','dz'):
        line.add_argument('--'+axis, type=float, default=0.)
    pivot = sub.add_parser('pivot', help='Rotate tool about stationary grasp_tcp, world axis')
    pivot.add_argument('--axis', choices=('x','y','z'), default='z')
    pivot.add_argument('--angle', type=float, required=True, help='Signed degrees')
    orbit = sub.add_parser('orbit', help='TCP revolves around a center + axis in base_link [m]')
    orbit.add_argument('--cx', type=float, required=True)
    orbit.add_argument('--cy', type=float, required=True)
    orbit.add_argument('--cz', type=float, help='If omitted: current TCP Z')
    orbit.add_argument('--axis', choices=('x','y','z'), default='z')
    orbit.add_argument('--angle', type=float, required=True, help='Signed degrees')
    orbit.add_argument('--rotate-tool', action='store_true',
                       help='Rotate tool orientation with orbit (else keep orientation)')
    joints = sub.add_parser('joints', help='Absolute joint angles [deg]; omitted joints unchanged')
    for i in range(1,7):
        joints.add_argument('--j'+str(i), type=float)
    for p in (pose, line, pivot, orbit, joints):
        p.add_argument('--execute', action='store_true', help='Send approved trajectory to controller')
        p.add_argument('--sim-only', action='store_true', help='Acknowledge Gazebo-only use')
    a = parser.parse_args()
    m = Motion()
    try:
        if a.mode == 'cleanup-test':
            m.cleanup_tests()
            return
        start = m.joint_state()
        current = m.fk(start)
        print('Current TCP [base_link, m]:',
              f'{current.position.x:.5f}, {current.position.y:.5f}, {current.position.z:.5f}')
        if a.mode == 'status':
            for n in NAMES:
                print(f'{n:24s} {math.degrees(start[n]):+.3f} deg')
            m.check_state(start)
            print('Current state collision valid')
            return
        if a.execute and not a.sim_only:
            raise RuntimeError('Only Gazebo simulation execution supported. '
                               'Use --execute --sim-only; do NOT run with real hardware connected')
        if a.mode in ('pose', 'grasp'):
            finite(a.x, a.y, a.z)
            goal_pose = copy.deepcopy(current)
            goal_pose.position.x = a.x
            goal_pose.position.y = a.y
            goal_pose.position.z = a.z
            angles = (a.roll, a.pitch, a.yaw)
            if any(v is not None for v in angles):
                if not all(v is not None for v in angles):
                    raise ValueError('Specify roll, pitch and yaw together')
                finite(*angles)
                goal_pose.orientation = rpy_quat(*[math.radians(v) for v in angles])
            goal_joints = m.ik(start, goal_pose)
            traj = m.joint_plan(start, goal_joints)
            cart = False
        elif a.mode == 'joints':
            goal_joints = start.copy()
            edited = False
            for i,n in enumerate(NAMES,1):
                ang = getattr(a, 'j'+str(i))
                if ang is not None:
                    finite(ang)
                    edited = True
                    goal_joints[n] = math.radians(ang)
            if not edited:
                raise ValueError('Specify at least one --jN angle')
            traj = m.joint_plan(start, goal_joints)
            goal_pose = m.fk(goal_joints)
            cart = False
        else:
            poses = make_poses(current, a)
            traj = m.cart_plan(start, poses, max_step=.008 if a.mode=='pivot' else .002)
            goal_pose = poses[-1]
            cart = True
        duration = m.validate(traj, start, goal_pose, cart=cart)
        print('TCP target [base_link, m]:',
              f'{goal_pose.position.x:.5f}, {goal_pose.position.y:.5f}, {goal_pose.position.z:.5f}')
        executed = m.execute(traj, start, duration, a.execute)
        if executed:
            m.report(goal_pose)
    finally:
        m.close()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError) as exc:
        print('STOP:', exc, file=sys.stderr)
        sys.exit(2)

