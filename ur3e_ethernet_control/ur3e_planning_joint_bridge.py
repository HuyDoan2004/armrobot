#!/usr/bin/env python3
"""READ-ONLY RTDE joint angles -> equivalent MoveIt planning coordinates.

Publishes a new, separate JointState stream for MoveIt. Never changes RTDE
messages, hardware controller states, robot TF or commands the robot.
"""
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

JOINTS = (
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
)


def planning_angle(raw, force_canonical=False):
    """SO(2)-equivalent radian value for planning, NEVER a CB3 drive command.

    Keep angles already inside URDF's observed [-2pi,+2pi] bounds unchanged,
    except J6 which uses the canonical branch by explicit project convention.
    """
    raw = float(raw)
    if not math.isfinite(raw):
        raise ValueError('Nonfinite RTDE joint angle')
    if not force_canonical and -2 * math.pi <= raw <= 2 * math.pi:
        return raw
    return math.atan2(math.sin(raw), math.cos(raw))


def planning_positions(raw_positions):
    if len(raw_positions) != 6:
        raise ValueError('Expected six joint positions')
    return [planning_angle(q, force_canonical=(i == 5))
            for i, q in enumerate(raw_positions)]


class PlanningJointBridge(Node):
    def __init__(self):
        super().__init__('ur3e_planning_joint_bridge')
        self.publisher = self.create_publisher(JointState, '/ur3/planning_joint_states', 20)
        self.create_subscription(JointState, '/ur3/real_joint_states', self.on_raw, 20)
        self.counter = 0
        self.get_logger().info('READ ONLY: /ur3/real_joint_states -> /ur3/planning_joint_states (mod 2pi). '
                               'Physical RTDE and real robot TF remain unchanged.')

    def on_raw(self, msg):
        data = dict(zip(msg.name, msg.position))
        if not all(j in data for j in JOINTS):
            self.get_logger().warning('Missing required joints in RTDE sample', throttle_duration_sec=5.)
            return
        try:
            raw = [float(data[j]) for j in JOINTS]
            normalized = planning_positions(raw)
        except (TypeError, ValueError):
            self.get_logger().warning('Invalid RTDE joint values', throttle_duration_sec=5.)
            return
        # Pass through joint ordering and timestamp; optional velocity is unchanged
        # because adding integer revolutions does not alter angular velocity.
        output = JointState()
        output.header = msg.header
        output.name = list(JOINTS)
        output.position = normalized
        if len(msg.velocity) == len(msg.name):
            velocity = dict(zip(msg.name, msg.velocity))
            output.velocity = [float(velocity[j]) for j in JOINTS]
        if len(msg.effort) == len(msg.name):
            effort = dict(zip(msg.name, msg.effort))
            output.effort = [float(effort[j]) for j in JOINTS]
        self.publisher.publish(output)
        self.counter += 1
        if self.counter == 1:
            changed = [(j, round(math.degrees(a), 2), round(math.degrees(b), 2))
                       for j, a, b in zip(JOINTS, raw, normalized)
                       if abs(a - b) > 1.0]
            if changed:
                self.get_logger().info('Planning-only equivalents (joint, RAW_deg, PLAN_deg): %s' % changed)


def main():
    rclpy.init()
    node = PlanningJointBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

