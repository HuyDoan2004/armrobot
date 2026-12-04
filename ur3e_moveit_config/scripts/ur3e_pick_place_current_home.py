#!/usr/bin/env python3
"""UR3e MoveIt 2 (ROS 2 Humble): autonomous simulated pick/place.

    HOME -> PRE A -> A -> PRE A -> PRE B -> B -> PRE B -> HOME

The *task orchestration* lives here. Inverse kinematics, collision checking,
OMPL planning and collision-aware Cartesian trajectories are delegated to
MoveIt through the existing ``ur3e_motion.Motion`` API.

No gripping hardware or Gazebo object attachment is controlled. Pick/release
are simulated as pauses. Execution is restricted to a verified Gazebo backend.
"""

import argparse
import json
import copy
import math
import time
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ur3e_motion import Motion, NAMES, finite, pos_error, rpy_quat, TCP, FRAME
from moveit_msgs.msg import DisplayTrajectory, Constraints, JointConstraint
from moveit_msgs.srv import GetMotionPlan
from moveit_msgs.srv import GetPositionFK
from controller_manager_msgs.srv import ListHardwareComponents, ListControllers
from rcl_interfaces.srv import GetParameters
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy


# HOME is loaded from a captured RTDE snapshot. Never use a hardcoded HOME.
A_SEED_DEG = (-25, -90, 25, -90, 20, 0)
B_SEED_DEG = (25, -90, 25, -90, 20, 0)


def load_home(path):
    """Read HOME saved by GUI v9 or the older RTDE capture utility.

    Keep the untouched raw J6 reading in the saved GUI file; only the
    corresponding Gazebo joint orientation is wrapped to [-pi, pi].
    """
    data = json.loads(Path(path).expanduser().read_text(encoding='utf-8'))
    if list(data.get('joint_names', [])) != list(NAMES):
        raise RuntimeError(f'HOME joint mapping mismatch. Expected {NAMES}')
    if data.get('type') == 'ur3e_rtde_home_v1':
        q = data.get('sim_positions_rad')
        if not data.get('stationary_at_capture', False):
            raise RuntimeError('RTDE HOME was not captured while stationary')
    elif data.get('controller') == 'CB3' and 'joints_rad' in data:
        q = data.get('joints_rad')
        if isinstance(q, list) and len(q) == 6:
            q = list(q)
            q[5] = math.atan2(math.sin(q[5]), math.cos(q[5]))
    else:
        raise RuntimeError('Unsupported HOME JSON: save HOME with GUI v9')
    if not isinstance(q, list) or len(q) != 6 or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in q):
        raise RuntimeError('Invalid HOME positions')
    return {n: float(v) for n, v in zip(NAMES, q)}


def as_joints(degrees):
    return {name: math.radians(deg) for name, deg in zip(NAMES, degrees)}


def shifted_z(pose, dz):
    result = copy.deepcopy(pose)
    result.position.z += dz
    return result


def fmt_xyz(pose):
    p = pose.position
    return f"({p.x:+.5f}, {p.y:+.5f}, {p.z:+.5f}) m"


def last_joints(trajectory):
    jt = trajectory.joint_trajectory
    if not jt.points:
        raise RuntimeError("MoveIt returned an empty trajectory")
    q = dict(zip(jt.joint_names, jt.points[-1].positions))
    if not all(name in q for name in NAMES):
        raise RuntimeError("MoveIt trajectory is missing a robot joint")
    return {name: q[name] for name in NAMES}


def orientation_candidates(tip_axis):
    """Try world-down fingers first, then small wrist inclinations.

    Assumption: the indicated grasp_tcp LOCAL axis points towards the fingers.
    Use --tip-axis=-z if the actual gripper TCP geometry is reversed.
    """
    roll_base = math.pi if tip_axis == "+z" else 0.0
    yaws = (0, 90, -90, 180, 45, -45, 135, -135)
    for yaw in yaws:
        yield 0, yaw, rpy_quat(roll_base, 0.0, math.radians(yaw))
    for roll_offset, pitch_offset in (
        (10, 0), (-10, 0), (0, 10), (0, -10),
        (20, 0), (-20, 0), (0, 20), (0, -20),
    ):
        for yaw in (0, 90, -90, 180):
            yield max(abs(roll_offset), abs(pitch_offset)), yaw, rpy_quat(
                roll_base + math.radians(roll_offset),
                math.radians(pitch_offset),
                math.radians(yaw),
            )


def find_ik(motion, pose, seeds):
    errors = []
    for number, seed in enumerate(seeds, 1):
        try:
            return motion.ik(seed, pose)  # MoveIt /compute_ik, collision aware
        except RuntimeError as exc:
            errors.append(f"seed {number}: {exc}")
    raise RuntimeError("; ".join(errors))


def check_vertical_approach(motion, q_pre, pre_pose, contact_pose):
    """Require a fully collision-free down-and-back Cartesian motion."""
    descend = motion.cart_plan(q_pre, [contact_pose], max_step=0.002)
    motion.validate(descend, q_pre, contact_pose, cart=True)
    q_down = last_joints(descend)
    retreat = motion.cart_plan(q_down, [pre_pose], max_step=0.002)
    motion.validate(retreat, q_down, pre_pose, cart=True)


class PickPlaceMotion(Motion):
    """Reuse the shared MoveIt motion client, with task preview and sim guard."""

    def __init__(self, robot_description_service='/robot_state_publisher/get_parameters'):
        super().__init__()
        qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.preview_pub = self.node.create_publisher(
            DisplayTrajectory, "/display_planned_path", qos
        )

        # Preserve the existing project's parameter-service mechanism.
        # Do not modify timeouts or robot_description retrieval here.
        request = GetParameters.Request()
        request.names = ["robot_description"]
        reply = self.call(
            GetParameters,
            robot_description_service,
            request,
        )
        self.robot_xml = (
            reply.values[0].string_value if len(reply.values) == 1 else ""
        )
        if not self.robot_xml.strip():
            raise RuntimeError("Missing robot_description from Gazebo launch")
        self.model_name = ET.fromstring(self.robot_xml).get("name", "")

    def assert_gazebo_controller(self):
        """Fail closed; do not execute when Gazebo hardware is not verified."""
        root = ET.fromstring(self.robot_xml)
        declared = [
            (item.get("name", ""), (item.findtext("./hardware/plugin") or "").strip())
            for item in root.findall(".//ros2_control")
        ]
        gazebo_prefixes = (
            "gz_ros2_control/", "ign_ros2_control/", "gazebo_ros2_control/"
        )
        if len(declared) != 1 or not declared[0][1].startswith(gazebo_prefixes):
            raise RuntimeError(f"Gazebo ros2_control not confirmed in URDF: {declared}")
        expected_name, expected_plugin = declared[0]

        info = self.call(
            ListHardwareComponents,
            "/controller_manager/list_hardware_components",
            ListHardwareComponents.Request(),
        )
        parts = list(info.component)
        if len(parts) != 1 or parts[0].name != expected_name:
            raise RuntimeError(
                "Hardware component mismatch: " + repr([part.name for part in parts])
            )
        component = parts[0]
        if getattr(component.state, "id", 0) != 3:
            raise RuntimeError("Gazebo hardware component not ACTIVE")
        reported = (
            getattr(component, "plugin_name", "")
            or getattr(component, "class_type", "") or ""
        ).strip()
        if reported and reported != expected_plugin:
            raise RuntimeError(f"Hardware plugin mismatch: {reported}")
        available = {
            interface.name
            for interface in component.command_interfaces
            if getattr(interface, "is_available", False)
        }
        required = {joint + "/position" for joint in NAMES}
        if not required.issubset(available):
            raise RuntimeError(
                "Missing hardware position interfaces: "
                + repr(sorted(required - available))
            )
        controllers = self.call(
            ListControllers,
            "/controller_manager/list_controllers",
            ListControllers.Request(),
        )
        if not any(
            ctrl.name == "joint_trajectory_controller" and ctrl.state == "active"
            for ctrl in controllers.controller
        ):
            raise RuntimeError("joint_trajectory_controller is not active")
        # Do not gate simulation execution on a hard-coded ROS bridge node name:
        # ros_gz_bridge can be launched under a different ROS node name.
        # Gazebo hardware/plugin, active controller, and simulated /clock
        # are checked independently, without relying on node naming.
        # ROS 2 graph discovery is asynchronous. A freshly created client can
        # reach controller services before its local graph cache knows /clock.
        # Wait briefly for graph discovery instead of rejecting a valid Gazebo.
        clock_deadline = time.monotonic() + 8.0
        while not self.node.get_publishers_info_by_topic("/clock"):
            if time.monotonic() >= clock_deadline:
                raise RuntimeError(
                    "No Gazebo /clock publisher visible after 8 s; "
                    "check `ros2 topic info /clock -v`"
                )
            time.sleep(0.2)
        # In real_sync mode real_to_gazebo continuously commands this SAME
        # simulation controller. Never allow two competing command sources.
        mirror_topic = '/joint_trajectory_controller/joint_trajectory'
        if self.node.get_publishers_info_by_topic(mirror_topic):
            raise RuntimeError('RTDE->Gazebo mirror (or another trajectory publisher) '
                               'is active. Stop real_sync before simulation execution.')
        print(f"SIM GUARD OK: {expected_name} / {expected_plugin}", flush=True)

    def plan_joint_task(self, start, goal):
        """Replan on MoveIt invalid/postprocessed paths; never execute bad plans."""
        self.check_state(start)
        self.check_state(goal)
        failures = []
        for attempt, seconds in enumerate((8.0, 10.0, 12.0), 1):
            request = GetMotionPlan.Request()
            mp = request.motion_plan_request
            mp.group_name = "ur_manipulator"
            mp.pipeline_id = "ompl"
            mp.allowed_planning_time = seconds
            mp.num_planning_attempts = 8
            mp.max_velocity_scaling_factor = getattr(self, 'velocity_scaling', 0.10)
            mp.max_acceleration_scaling_factor = getattr(self, 'acceleration_scaling', 0.10)
            self.fill(mp.start_state, start)
            constraints = Constraints()
            for name in NAMES:
                joint = JointConstraint()
                joint.joint_name = name
                joint.position = float(goal[name])
                joint.tolerance_above = 0.003
                joint.tolerance_below = 0.003
                joint.weight = 1.0
                constraints.joint_constraints.append(joint)
            mp.goal_constraints = [constraints]
            response = self.call(
                GetMotionPlan, "/plan_kinematic_path", request,
                timeout=seconds + 12.0
            ).motion_plan_response
            code = response.error_code.val
            if code == 1:
                return response.trajectory
            failures.append(code)
            if code not in (-1, -2, -6):
                break
            print(f"OMPL returned {code} (attempt {attempt}/3); trying another plan",
                  flush=True)
        raise RuntimeError(
            "MoveIt rejected the joint route (codes=" + str(failures)
            + "). -2 means INVALID_MOTION_PLAN, not a successful safe path."
        )

    def validate_joint_task(self, trajectory, start, goal):
        """Check a MoveIt joint path without a distance-based 90-deg cap."""
        jt = trajectory.joint_trajectory
        if set(jt.joint_names) != set(NAMES) or len(jt.points) < 2:
            raise RuntimeError("Invalid MoveIt joint trajectory")

        states = [dict(zip(jt.joint_names, p.positions)) for p in jt.points]
        if any(len(p.positions) != len(NAMES) or not all(
            math.isfinite(q[name]) for name in NAMES
        ) for p, q in zip(jt.points, states)):
            raise RuntimeError("Non-finite/incomplete joint trajectory")

        if max(abs(states[0][name] - start[name]) for name in NAMES) > 0.02:
            raise RuntimeError("Trajectory start does not match robot state")

        max_step = max(
            abs(states[i][name] - states[i-1][name])
            for i in range(1, len(states)) for name in NAMES
        )
        # No arbitrary per-waypoint degree cap: MoveIt is responsible for
        # kinematic limits and time parameterization. Keep the value in logs.

        times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
                 for p in jt.points]
        if not all(math.isfinite(t) and t >= 0 for t in times):
            raise RuntimeError("Trajectory timestamps must be finite and nonnegative")
        if times[-1] <= 0:
            raise RuntimeError("Trajectory duration must be positive")
        for i, (earlier, later) in enumerate(zip(times, times[1:])):
            if later <= earlier:
                raise RuntimeError(
                    f"Non-increasing trajectory timestamps at points "
                    f"{i}/{i+1}: {earlier:.9f}s -> {later:.9f}s"
                )
        # Do not impose an arbitrary 120-second ceiling on a valid MoveIt path.

        error = max(abs(states[-1][name] - goal[name]) for name in NAMES)
        if error > math.radians(0.6):
            raise RuntimeError(
                f"MoveIt joint goal mismatch: {math.degrees(error):.3f} deg"
            )

        # MoveIt OMPL checks path collisions. Independently sample returned
        # waypoints against the active Planning Scene, including both ends.
        indices = sorted(set([0, len(states)-1] +
                             list(range(0, len(states), 6))))
        for i in indices:
            try:
                self.check_state(states[i])
            except RuntimeError as exc:
                raise RuntimeError(
                    f"MoveIt path invalid at point {i}/{len(states)-1}: {exc}"
                ) from exc

        print(f"PLAN OK | {len(states)} points | {times[-1]:.2f}s | "
              f"max joint step {math.degrees(max_step):.3f} deg")
        print(f"PLANNED JOINT ERROR: {math.degrees(error):.3f} deg")
        return times[-1]

    def preview(self, trajectory, start, hold_seconds):
        display = DisplayTrajectory()
        display.model_id = self.model_name
        self.fill(display.trajectory_start, start)
        display.trajectory = [trajectory]
        self.spin(0.2)
        self.preview_pub.publish(display)
        self.spin(0.1)
        self.preview_pub.publish(display)
        print(f"RVIZ PREVIEW: {hold_seconds:.1f}s", flush=True)
        self.spin(hold_seconds)



def verify_tip_frame(m):
    # FK at mounting face and finger tip; both are in base_link.
    req = GetPositionFK.Request()
    req.header.frame_id = FRAME
    req.fk_link_names = ["gripper_base", TCP]
    m.fill(req.robot_state, m.joint_state())
    response = m.call(GetPositionFK, "/compute_fk", req)
    poses = dict(zip(response.fk_link_names, response.pose_stamped))
    if response.error_code.val != 1 or not all(
        name in poses for name in ("gripper_base", TCP)
    ):
        raise RuntimeError("Cannot verify gripper_base -> grasp_tcp FK")
    d = pos_error(poses["gripper_base"].pose, poses[TCP].pose)
    print(f"GRIPPER TCP FK: {TCP}; mount-to-TCP={d*1000:.1f} mm (expected ~170 mm)")
    if not 0.10 <= d <= 0.25:
        raise RuntimeError("Unexpected TCP offset; inspect gripper.xacro")


def route_duration(traj):
    """Seconds from a fully time-parameterized MoveIt trajectory."""
    points = traj.joint_trajectory.points
    if not points:
        return float("inf")
    t = points[-1].time_from_start
    return t.sec + t.nanosec * 1e-9


def joint_route_metrics(trajectory):
    """Measure actual unwrapped joint movement, not TCP distance or duration.

    Angle values are deliberately NOT reduced modulo 2*pi: doing so would
    conceal a complete revolution in wrist or shoulder joints.
    """
    jt = trajectory.joint_trajectory
    if not jt.points or not all(name in jt.joint_names for name in NAMES):
        raise RuntimeError("Cannot measure incomplete joint trajectory")
    index = {name: jt.joint_names.index(name) for name in NAMES}
    travel = {name: 0.0 for name in NAMES}
    for previous, current in zip(jt.points, jt.points[1:]):
        for name in NAMES:
            before = previous.positions[index[name]]
            after = current.positions[index[name]]
            if not math.isfinite(before) or not math.isfinite(after):
                raise RuntimeError("Non-finite joint position in route")
            travel[name] += abs(after - before)
    return travel


def require_short_joint_route(trajectory, limit_deg, label):
    """Task preference: reject winding routes; retain all MoveIt safety checks.

    0 disables this application-specific restriction. It is NOT a UR joint
    limit; this guards against a planner choosing a full turn around the base.
    """
    travel = joint_route_metrics(trajectory)
    worst = max(travel, key=travel.get)
    worst_deg = math.degrees(travel[worst])
    total_deg = math.degrees(sum(travel.values()))
    print(f"{label}: JOINT TRAVEL maximum={worst_deg:.1f} deg "
          f"({worst}), sum={total_deg:.1f} deg", flush=True)
    if limit_deg > 0 and worst_deg > limit_deg:
        raise RuntimeError(
            f"{label}: excessive joint travel {worst}={worst_deg:.1f} deg "
            f"(preferred max {limit_deg:.1f} deg). "
            "Rejecting winding route; no execution."
        )
    return (worst_deg, total_deg)


def near_joints(a, b, tolerance_rad=0.005):
    return all(abs(a[j] - b[j]) <= tolerance_rad for j in NAMES)


def check_bridge_state(m, actual, planned_start):
    """Check interpolation of small differences before reusing a plan."""
    if not near_joints(actual, planned_start):
        return False
    try:
        for i in range(6):
            t = i / 5.0
            m.check_state({
                name: actual[name] + (planned_start[name] - actual[name]) * t
                for name in NAMES
            })
    except RuntimeError:
        return False
    return True


def feasible_cartesian(m, q_pre, pre, contact):
    down = m.cart_plan(q_pre, [contact], max_step=0.002)
    m.validate(down, q_pre, contact, cart=True)
    q_contact = last_joints(down)
    up = m.cart_plan(q_contact, [pre], max_step=0.002)
    m.validate(up, q_contact, pre, cart=True)
    return last_joints(up)


def nearest_equivalent_ik(m, q_ik, reference, target_pose):
    """Prefer an equivalent 2*pi joint representation near the current state.

    Validate joint limits/collisions through Planning Scene, and verify FK to
    ensure the requested *full vertical pose* remains unchanged. Never blindly
    wrap a bounded joint or bypass MoveIt constraints.
    """
    q = dict(q_ik)
    for name in NAMES:
        original = float(q_ik[name])
        options = sorted(
            (original + 2.0 * math.pi * k for k in range(-2, 3)),
            key=lambda value: abs(value - reference[name]),
        )
        for value in options:
            candidate = dict(q)
            candidate[name] = value
            try:
                m.check_state(candidate)
            except RuntimeError:
                continue
            q = candidate
            break

    # Cartesian position and quaternion orientation (including yaw) must
    # still match the IK target; normalization is not a new orientation mode.
    fk = m.fk(q)
    distance = pos_error(fk, target_pose)
    p, t = fk.orientation, target_pose.orientation
    dot = abs(p.x*t.x + p.y*t.y + p.z*t.z + p.w*t.w)
    dot = max(0.0, min(1.0, dot))
    angular_error = 2.0 * math.acos(dot)
    if distance > 0.005 or angular_error > math.radians(2.0):
        raise RuntimeError(
            f"Equivalent IK failed full TCP pose check: "
            f"position={distance*1000:.2f}mm, rotation={math.degrees(angular_error):.2f}deg"
        )
    m.check_state(q)
    return q


def prepare_targets(m, args, home_start):
    """Look ahead through the WHOLE HOME->A->B->HOME task before choosing A.

    Every candidate preserves world-vertical grasp_tcp orientation. MoveIt
    verifies collision-free transit and complete Cartesian lower/retreat.
    Among verified combinations select low joint travel (not only duration).
    This is best-of-sampled-candidates, not a globally shortest-path guarantee.
    """
    home = m.home_joints.copy()
    seed_a = as_joints(A_SEED_DEG)
    seed_b = as_joints(B_SEED_DEG)
    lift = args.lift_mm / 1000.0
    m.check_state(home_start)
    if args.demo:
        a = shifted_z(m.fk(seed_a), -lift)
        b = shifted_z(m.fk(seed_b), -lift)
    else:
        a = copy.deepcopy(m.fk(seed_a))
        b = copy.deepcopy(m.fk(seed_b))
        for pose, coordinates in ((a, args.a), (b, args.b)):
            for axis, value in zip(("x", "y", "z"), coordinates):
                setattr(pose.position, axis, value)

    print("\n========== PICK/PLACE TARGETS ==========", flush=True)
    print("PICK A:", fmt_xyz(a), flush=True)
    print("PLACE B:", fmt_xyz(b), flush=True)
    print(f"A-B DISTANCE: {pos_error(a, b)*1000:.1f} mm", flush=True)
    print(f"VERTICAL APPROACH: {args.lift_mm:.1f} mm", flush=True)
    print("JOINT ROUTE OPTIMIZER: full-cycle A+B search; vertical TCP preserved", flush=True)

    def enumerate_approaches(raw, label, start_state, seeds, need_return):
        results = []
        errors = []
        tried = 0
        seen = []
        for tilt, yaw, quat in orientation_candidates(args.tip_axis):
            if tilt != 0 and not args.allow_tilt:
                continue
            if tried >= args.candidate_limit:
                break
            contact = copy.deepcopy(raw)
            contact.orientation = copy.deepcopy(quat)
            pre = shifted_z(contact, lift)
            for seed in seeds:
                if tried >= args.candidate_limit:
                    break
                tried += 1
                try:
                    q_pre = m.ik(seed, pre)
                    q_pre = nearest_equivalent_ik(m, q_pre, start_state, pre)
                    if any(near_joints(q_pre, old, tolerance_rad=0.02)
                           for old in seen):
                        continue
                    seen.append(q_pre)
                    if args.max_joint_travel_deg > 0:
                        far = max(math.degrees(abs(q_pre[j] - start_state[j]))
                                  for j in NAMES)
                        if far > args.max_joint_travel_deg:
                            raise RuntimeError(
                                f"IK requires {far:.1f}deg on one joint "
                                f"(limit {args.max_joint_travel_deg:.1f}deg)")

                    route = m.plan_joint_task(start_state, q_pre)
                    leg_time = m.validate_joint_task(route, start_state, q_pre)
                    leg_max, leg_total = require_short_joint_route(
                        route, args.max_joint_travel_deg, label + " TRANSIT")

                    down = m.cart_plan(q_pre, [contact], max_step=0.002)
                    m.validate(down, q_pre, contact, cart=True)
                    down_max, down_total = require_short_joint_route(
                        down, args.max_joint_travel_deg, label + " LOWER")
                    q_down = last_joints(down)
                    up = m.cart_plan(q_down, [pre], max_step=0.002)
                    m.validate(up, q_down, pre, cart=True)
                    up_max, up_total = require_short_joint_route(
                        up, args.max_joint_travel_deg, label + " RETREAT")
                    q_retreat = last_joints(up)

                    if need_return:
                        back = m.plan_joint_task(q_retreat, home)
                        back_time = m.validate_joint_task(back, q_retreat, home)
                        back_max, back_total = require_short_joint_route(
                            back, args.max_joint_travel_deg, label + " RETURN")
                    else:
                        back = None
                        back_time = 0.0
                        back_max = back_total = 0.0

                    maximum = max(leg_max, down_max, up_max, back_max)
                    joint_sum = leg_total + down_total + up_total + back_total
                    candidate = dict(
                        score=(tilt, joint_sum, maximum, leg_time + back_time),
                        q_pre=q_pre, contact=contact, pre=pre,
                        retreat=q_retreat, route=route, back=back,
                        tilt=tilt, yaw=yaw, duration=leg_time+back_time,
                        joint_sum=joint_sum, maximum=maximum,
                    )
                    results.append(candidate)
                    print(f"{label}: VALID yaw={yaw}, tilt={tilt}, "
                          f"total-joint={joint_sum:.1f}deg, "
                          f"max-stage-joint={maximum:.1f}deg", flush=True)
                except RuntimeError as exc:
                    errors.append(f"yaw={yaw}, tilt={tilt}: {str(exc)[:175]}")
        results.sort(key=lambda x: x['score'])
        if not results:
            print(f"{label}: no valid short approach among {tried} IK attempts")
            for message in errors[-8:]:
                print(" -", message)
        return results, errors

    # Do not commit to A solely on its HOME->A cost. A configuration with a
    # tiny advantage at A may make B unreachable or cause a full revolution.
    a_options, a_errors = enumerate_approaches(
        a, "PICK A", home_start,
        [home_start, seed_a, home, seed_b], False)
    if not a_options:
        raise RuntimeError("PICK A: no collision-free vertical approach")

    selected = None
    best_score = None
    failed_b = []
    for i, ac in enumerate(a_options[:args.a_shortlist], 1):
        print(f"\n=== A CANDIDATE {i}/{min(len(a_options), args.a_shortlist)} "
              f"(yaw={ac['yaw']}, A joint-sum={ac['joint_sum']:.1f}deg) ===", flush=True)
        b_options, b_errors = enumerate_approaches(
            b, "PLACE B", ac['retreat'],
            [ac['retreat'], ac['q_pre'], seed_b, home], True)
        if not b_options:
            failed_b.extend(b_errors[-3:])
            continue
        for bc in b_options:
            # Keep vertical attitude as the PRIMARY requirement. Minimize
            # sum of actual per-joint trajectory travel over the entire cycle;
            # use worst per-stage travel and timing as tie-breakers.
            score = (
                ac['tilt'] + bc['tilt'],
                ac['joint_sum'] + bc['joint_sum'],
                max(ac['maximum'], bc['maximum']),
                ac['duration'] + bc['duration'],
            )
            if best_score is None or score < best_score:
                selected = (ac, bc)
                best_score = score
                print(f"FULL-CYCLE BEST: A yaw={ac['yaw']}, B yaw={bc['yaw']}, "
                      f"joint-sum={score[1]:.1f}deg, "
                      f"max-stage={score[2]:.1f}deg", flush=True)

    if selected is None:
        for message in failed_b[-8:]:
            print(" -", message)
        raise RuntimeError(
            "PLACE B: no complete short collision-free vertical HOME->A->B->HOME "
            "route among sampled A/B solutions. Not executing. "
            "Try --candidate-limit 24 --a-shortlist 6 for a broader search."
        )

    ac, bc = selected
    print(f"\nPICK A: SELECTED yaw={ac['yaw']} tilt={ac['tilt']}")
    print(f"PLACE B: SELECTED yaw={bc['yaw']} tilt={bc['tilt']}")
    print(f"FULL CYCLE JOINT SUM: {best_score[1]:.1f} deg; "
          f"worst-stage joint: {best_score[2]:.1f} deg", flush=True)
    print("PRE A:", fmt_xyz(ac['pre']))
    print("PRE B:", fmt_xyz(bc['pre']))
    print("GRASP/RELEASE: simulated pauses; fixed STL gripper cannot close")
    return (home, ac['q_pre'], bc['q_pre'], ac['contact'], bc['contact'],
            ac['pre'], bc['pre'], ac['route'], bc['route'], bc['back'])




def plan_phase_a_only(start, home, pre_a_pose, contact_a_pose,
                      joint_plan, ik_solve, cartesian_plan):
    """Reuse the original MoveIt task sequence for PICK A, stopping at PRE-A.

    Each callback uses the caller's REAL MoveIt planning services; no Gazebo
    execution is invoked. Return ordered, precomputed RobotTrajectories for
    real ServoJ preflight. No B plan or HOME return is generated.
    """
    stages = []
    trajectory, current = joint_plan(start, home, 'CURRENT -> HOME')
    stages.append(('CURRENT -> HOME', trajectory))

    pre_a_joints = ik_solve(pre_a_pose, current)
    trajectory, current = joint_plan(current, pre_a_joints, 'HOME -> PRE-A')
    stages.append(('HOME -> PRE-A', trajectory))

    trajectory, current = cartesian_plan(current, contact_a_pose, 'LOWER TO A')
    stages.append(('LOWER TO A', trajectory))

    trajectory, current = cartesian_plan(current, pre_a_pose, 'LIFT TO PRE-A')
    stages.append(('LIFT TO PRE-A', trajectory))
    return stages

def plan_stage(m, start, goal_joints, endpoint, cartesian, label, args,
               preplanned=None):
    """Plan once, preview RViz, execute in Gazebo only after validation."""
    print(f"\n========== {label} ==========", flush=True)
    if not cartesian and near_joints(start, goal_joints, tolerance_rad=0.002):
        print("Already at target; skipping")
        return start

    reuse = False
    if cartesian:
        trajectory = m.cart_plan(start, [endpoint], max_step=0.002)
        duration = m.validate(trajectory, start, endpoint, cart=True)
    else:
        if preplanned is not None:
            first = dict(zip(preplanned.joint_trajectory.joint_names,
                             preplanned.joint_trajectory.points[0].positions))
            if all(n in first for n in NAMES):
                reuse = check_bridge_state(m, start, first)
        if reuse:
            trajectory = preplanned
            print("Using previously validated MoveIt route", flush=True)
        else:
            trajectory = m.plan_joint_task(start, goal_joints)
        duration = m.validate_joint_task(trajectory, start, goal_joints)

    require_short_joint_route(trajectory, args.max_joint_travel_deg, label)

    preview_seconds = (duration + 0.5 if args.preview_seconds < 0
                       else args.preview_seconds)
    m.preview(trajectory, start, preview_seconds)
    if not args.execute:
        print("PLAN ONLY: Gazebo unchanged", flush=True)
        return last_joints(trajectory)

    # Real execution is allowed only for a verified Gazebo controller.
    # The shared Motion.execute also verifies the live trajectory start.
    m.execute(trajectory, start, duration, yes=True)
    actual = m.joint_state()
    m.check_state(actual)
    if cartesian:
        mm = 1000 * pos_error(m.fk(actual), endpoint)
        print(f"ACTUAL TCP ERROR: {mm:.2f} mm", flush=True)
        if mm > 5:
            raise RuntimeError(f"{label}: fingertip error {mm:.2f} mm")
    else:
        error = math.degrees(max(abs(actual[n] - goal_joints[n])
                                 for n in NAMES))
        print(f"ACTUAL JOINT ERROR: {error:.3f} deg", flush=True)
        if error > 1.0:
            raise RuntimeError(f"{label}: joint endpoint mismatch")
    return actual


def move_joints(m, start, target, label, args, preplanned=None):
    """Whole joint route planned by MoveIt OMPL (no unsafe linear blending)."""
    return plan_stage(m, start, target, m.fk(target), False,
                      label, args, preplanned=preplanned)


def parse_arguments():
    p = argparse.ArgumentParser(
        description="UR3e MoveIt simulation Pick/Place with RTDE-captured HOME"
    )
    p.add_argument('--home-file', default=str(
        Path.home() / 'ur3e_ws/src/ur3e_ethernet_control/config/home.json'),
        help='HOME JSON saved from GUI v9 (or previous RTDE snapshot)')
    p.add_argument("--demo", action="store_true", help="A/B from FK seeds")
    p.add_argument("--a", nargs=3, type=float, metavar=("X", "Y", "Z"),
                   help="Pick grasp_tcp XYZ in base_link [m]")
    p.add_argument("--b", nargs=3, type=float, metavar=("X", "Y", "Z"),
                   help="Place grasp_tcp XYZ in base_link [m]")
    p.add_argument("--lift-mm", type=float, default=50.0)
    p.add_argument("--tip-axis", choices=("+z", "-z"), default="+z")
    p.add_argument("--allow-tilt", action="store_true",
                   help="Allow 10-20 degree tool tilt if vertical IK fails; off by default")
    p.add_argument("--cycles", type=int, default=1, help="0 = repeat forever")
    p.add_argument("--candidate-limit", type=int, default=12,
                   help="Maximum IK candidate attempts for each point")
    p.add_argument("--a-shortlist", type=int, default=4,
                   help="How many valid A configurations to test against B (default 4)")
    p.add_argument("--max-joint-travel-deg", type=float, default=170.0,
                   help="Maximum total travel of any single joint PER stage; "
                        "0 disables this route preference (default 170 deg)")
    p.add_argument("--good-route-seconds", type=float, default=30.0,
                   help="Stop searching when a top-down route is this short")
    p.add_argument("--preview-seconds", type=float, default=-1.0,
                   help="-1 = show whole trajectory")
    p.add_argument("--hold-seconds", type=float, default=0.7)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--sim-only", action="store_true")
    a = p.parse_args()
    if a.demo and (a.a is not None or a.b is not None):
        p.error("Choose --demo OR --a ... --b ...")
    if not a.demo and (a.a is None or a.b is None):
        p.error("Both --a and --b are required unless using --demo")
    if not a.demo:
        finite(*(a.a + a.b))
    finite(a.lift_mm, a.preview_seconds, a.hold_seconds,
           a.good_route_seconds, a.max_joint_travel_deg)
    if a.lift_mm <= 0:
        p.error("--lift-mm must be positive")
    if a.cycles < 0 or a.candidate_limit < 1 or a.a_shortlist < 1:
        p.error("Invalid --cycles or --candidate-limit")
    if a.max_joint_travel_deg < 0:
        p.error("--max-joint-travel-deg must be nonnegative")
    if a.good_route_seconds <= 0:
        p.error("--good-route-seconds must be positive")
    if a.preview_seconds < -1:
        p.error("Invalid --preview-seconds")
    if a.hold_seconds < 0:
        p.error("Invalid --hold-seconds")
    if a.execute and not a.sim_only:
        p.error("Execution requires --execute --sim-only")
    if a.cycles == 0 and not a.execute:
        p.error("Continuous mode requires --execute --sim-only")
    return a


def main():
    args = parse_arguments()
    if not Path(args.home_file).expanduser().is_file():
        raise RuntimeError('HOME missing. Click SAVE CURRENT POSITION AS HOME in GUI v9: '
                           + args.home_file)
    m = PickPlaceMotion()
    try:
        m.home_joints = load_home(args.home_file)
        print('HOME (RTDE snapshot; Gazebo equivalent):',
              {n: round(math.degrees(v), 3) for n,v in m.home_joints.items()}, flush=True)
        verify_tip_frame(m)
        if args.execute:
            m.assert_gazebo_controller()
            stale = m.world_test_objects()
            if stale:
                raise RuntimeError("Old test obstacles in scene: " + repr(stale))

        home = m.home_joints.copy()
        m.check_state(home)
        cycle = 0
        simulated_start = m.joint_state()
        while args.cycles == 0 or cycle < args.cycles:
            cycle += 1
            print(f"\n######## CYCLE {cycle} ########", flush=True)
            start = m.joint_state() if args.execute else simulated_start
            start = move_joints(m, start, home, "GO HOME", args)
            # Preflight A/B from the actual state returned by GO HOME,
            # not from a hypothetical exact nominal HOME joint vector.
            (home, qa, qb, contact_a, contact_b, pre_a, pre_b,
             route_a, route_b, route_home) = prepare_targets(m, args, start)

            start = move_joints(m, start, qa,
                                "HOME -> PRE-GRASP A", args,
                                preplanned=route_a)
            start = plan_stage(m, start, None, contact_a, True,
                               "LOWER TO A", args)
            print("PICK A: simulated grip", flush=True)
            m.spin(args.hold_seconds)
            start = plan_stage(m, start, None, pre_a, True,
                               "LIFT FROM A", args)
            start = move_joints(m, start, qb, "TRANSFER A -> B", args,
                                preplanned=route_b)
            start = plan_stage(m, start, None, contact_b, True,
                               "LOWER TO B", args)
            print("PLACE B: simulated release", flush=True)
            m.spin(args.hold_seconds)
            start = plan_stage(m, start, None, pre_b, True,
                               "RETREAT FROM B", args)
            start = move_joints(m, start, home, "RETURN HOME", args,
                                preplanned=route_home)
            simulated_start = start
            print(f"CYCLE {cycle} COMPLETE", flush=True)
            print("Only motion/pauses are simulated; no object is attached.")
    finally:
        m.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nINTERRUPTED. Confirm robot has stopped in Gazebo.", file=sys.stderr)
        sys.exit(130)
    except (RuntimeError, ValueError) as error:
        print("STOP:", error, file=sys.stderr)
        sys.exit(2)

