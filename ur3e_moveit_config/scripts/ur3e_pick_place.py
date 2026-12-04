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
import copy
import math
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


# Tested planning seeds; these are *simulation demo presets*, not UR factory Home.
HOME_DEG = (0, -90, 25, -90, 20, 0)
A_SEED_DEG = (-25, -90, 25, -90, 20, 0)
B_SEED_DEG = (25, -90, 25, -90, 20, 0)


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

    def __init__(self):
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
            "/ur3e_real_robot_state_publisher/get_parameters",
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
        nodes = {name for name, _ in self.node.get_node_names_and_namespaces()}
        if not ({"parameter_bridge", "ros_gz_bridge"} & nodes):
            raise RuntimeError("Gazebo ROS bridge not found")
        if not self.node.get_publishers_info_by_topic("/clock"):
            raise RuntimeError("No Gazebo /clock publisher")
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
            mp.max_velocity_scaling_factor = 0.10
            mp.max_acceleration_scaling_factor = 0.10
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
        if any(len(q) != len(NAMES) or not all(
            math.isfinite(q[name]) for name in NAMES
        ) for q in states):
            raise RuntimeError("Non-finite/incomplete joint trajectory")

        if max(abs(states[0][name] - start[name]) for name in NAMES) > 0.02:
            raise RuntimeError("Trajectory start does not match robot state")

        max_step = max(
            abs(states[i][name] - states[i-1][name])
            for i in range(1, len(states)) for name in NAMES
        )
        if max_step > math.radians(15):
            raise RuntimeError(
                f"Joint trajectory jump {math.degrees(max_step):.2f} deg"
            )

        times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
                 for p in jt.points]
        if (
            not all(math.isfinite(t) for t in times)
            or times[-1] <= 0
            or times[-1] > 120
            or any(b <= a for a, b in zip(times, times[1:]))
        ):
            raise RuntimeError("Invalid joint trajectory timing")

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


def check_pregrasp_margin(m, q, degrees=0.35):
    """Reject IK solutions where minor joint tracking error causes contact."""
    m.check_state(q)
    epsilon = math.radians(degrees)
    for name in NAMES:
        for sign in (-1, 1):
            perturbed = q.copy()
            perturbed[name] += sign * epsilon
            try:
                m.check_state(perturbed)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Pre-grasp clearance too small at {name} "
                    f"({sign*degrees:+.2f} deg): {exc}"
                ) from exc


def route_duration(traj):
    """Seconds from a fully time-parameterized MoveIt trajectory."""
    points = traj.joint_trajectory.points
    if not points:
        return float("inf")
    t = points[-1].time_from_start
    return t.sec + t.nanosec * 1e-9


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


def prepare_targets(m, args, home_start):
    """Search IK alternatives; prefer short fully valid MoveIt routes.

    The real/simulated robot must first reach HOME. This function then uses
    that actual joint state for every route, so the precheck start matches
    the later execution start instead of assuming an ideal nominal HOME.
    """
    home = as_joints(HOME_DEG)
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

    def choose(raw, label, start_state, seeds, require_home_route):
        best = None
        errors = []
        tried = 0
        for tilt, yaw, quat in orientation_candidates(args.tip_axis):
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
                    check_pregrasp_margin(m, q_pre)
                    retreat_state = feasible_cartesian(m, q_pre, pre, contact)
                    route = m.plan_joint_task(start_state, q_pre)
                    leg_time = m.validate_joint_task(route, start_state, q_pre)
                    if require_home_route:
                        back = m.plan_joint_task(retreat_state, home)
                        back_time = m.validate_joint_task(back, retreat_state, home)
                    else:
                        back = None
                        back_time = 0.0
                    # Prefer low tool tilt, then shorter verified MoveIt time.
                    score = leg_time + back_time + tilt * 0.4
                    if best is None or score < best[0]:
                        best = (score, q_pre, contact, pre,
                                retreat_state, route, back, tilt, yaw,
                                leg_time, back_time)
                        print(f"{label}: candidate tilt={tilt}, yaw={yaw}; "
                              f"route {leg_time:.1f}s"
                              + (f", return {back_time:.1f}s" if back is not None else ""),
                              flush=True)
                except RuntimeError as exc:
                    errors.append(f"yaw={yaw}, tilt={tilt}: {str(exc)[:125]}")
            if best is not None and tilt == 0 and best[9] < args.good_route_seconds:
                break

        if best is None:
            print(f"{label}: no valid approach among {tried} IK attempts")
            for message in errors[-5:]:
                print(" -", message)
            raise RuntimeError(
                f"{label}: No collision-free complete approach/route for this XYZ. "
                "Try another A/B or higher lift; collision checks remain enabled."
            )
        (_, q_pre, contact, pre, q_retreat, route, back,
         tilt, yaw, dt, rt) = best
        print(f"{label}: SELECTED tilt={tilt} deg yaw={yaw} deg | "
              f"transit={dt:.1f}s" +
              (f" return={rt:.1f}s" if back is not None else ""), flush=True)
        return (q_pre, contact, pre, q_retreat, route, back)

    # A starts exactly from the state returned by GO HOME in this cycle.
    (qa, contact_a, pre_a, retreat_a, route_a, _) = choose(
        a, "PICK A", home_start,
        [home_start, seed_a, home, seed_b], False
    )
    # B is checked from the endpoint of A's planned Cartesian retreat.
    (qb, contact_b, pre_b, retreat_b, route_b, route_home) = choose(
        b, "PLACE B", retreat_a,
        [retreat_a, seed_b, qa, home], True
    )
    print("PRE A:", fmt_xyz(pre_a))
    print("PRE B:", fmt_xyz(pre_b))
    print("GRASP/RELEASE: simulated pauses; fixed STL gripper cannot close")
    return (home, qa, qb, contact_a, contact_b, pre_a, pre_b,
            route_a, route_b, route_home)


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
        description="UR3e MoveIt autonomous simulation Pick/Place"
    )
    p.add_argument("--demo", action="store_true", help="A/B from FK seeds")
    p.add_argument("--a", nargs=3, type=float, metavar=("X", "Y", "Z"),
                   help="Pick grasp_tcp XYZ in base_link [m]")
    p.add_argument("--b", nargs=3, type=float, metavar=("X", "Y", "Z"),
                   help="Place grasp_tcp XYZ in base_link [m]")
    p.add_argument("--lift-mm", type=float, default=50.0)
    p.add_argument("--tip-axis", choices=("+z", "-z"), default="+z")
    p.add_argument("--cycles", type=int, default=1, help="0 = repeat forever")
    p.add_argument("--candidate-limit", type=int, default=12,
                   help="Maximum IK candidate attempts for each point")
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
    finite(a.lift_mm, a.preview_seconds, a.hold_seconds, a.good_route_seconds)
    if not 0 < a.lift_mm <= 60:
        p.error("--lift-mm must be within (0,60]")
    if a.cycles < 0 or not 1 <= a.candidate_limit <= 32:
        p.error("Invalid --cycles or --candidate-limit")
    if a.good_route_seconds <= 0:
        p.error("--good-route-seconds must be positive")
    if not -1 <= a.preview_seconds <= 120:
        p.error("Invalid --preview-seconds")
    if not 0 <= a.hold_seconds <= 30:
        p.error("Invalid --hold-seconds")
    if a.execute and not a.sim_only:
        p.error("Execution requires --execute --sim-only")
    if a.cycles == 0 and not a.execute:
        p.error("Continuous mode requires --execute --sim-only")
    return a


def main():
    args = parse_arguments()
    m = PickPlaceMotion()
    try:
        verify_tip_frame(m)
        if args.execute:
            m.assert_gazebo_controller()
            stale = m.world_test_objects()
            if stale:
                raise RuntimeError("Old test obstacles in scene: " + repr(stale))

        home = as_joints(HOME_DEG)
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

