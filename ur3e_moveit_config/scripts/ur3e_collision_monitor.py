#!/usr/bin/env python3
"""Live collision highlighting in RViz for the existing UR3e MoveIt 2 model.

Uses the same MoveIt Planning Scene as /move_group, current Gazebo joint states,
and moveit_rviz_plugin/RobotState's DisplayRobotState.highlight_links feature.
This is visualization/diagnostics only, NOT a realtime collision safety stop.
"""
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from moveit_msgs.msg import DisplayRobotState, ObjectColor
from moveit_msgs.srv import GetStateValidity
from std_msgs.msg import ColorRGBA, String

NAMES = (
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
)


class UR3eCollisionMonitor(Node):
    def __init__(self):
        super().__init__('ur3e_collision_monitor')
        self.declare_parameter('rate_hz', 5.0)
        self.declare_parameter('state_timeout', 1.5)
        rate = float(self.get_parameter('rate_hz').value)
        if not math.isfinite(rate) or not 0.5 <= rate <= 20.0:
            raise ValueError('rate_hz must be between 0.5 and 20')
        self.state_timeout = float(self.get_parameter('state_timeout').value)
        self.q = None
        self.last_received = 0.0
        self.in_flight = None
        self.sent_at = 0.0
        self.last_status = None
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.on_joint, qos_profile_sensor_data
        )
        self.client = self.create_client(GetStateValidity, '/check_state_validity')
        # RobotState RViz plugin uses reliable subscription (ServicesQoS).
        self.robot_pub = self.create_publisher(
            DisplayRobotState, '/ur3e/collision_robot_state', 10
        )
        self.status_pub = self.create_publisher(String, '/ur3e/collision_status', 10)
        self.timer = self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(
            'UR3e collision monitor active: /joint_states -> /check_state_validity '
            '-> /ur3e/collision_robot_state (RViz highlights).'
        )

    def on_joint(self, msg):
        values = dict(zip(msg.name, msg.position))
        if all(n in values and math.isfinite(values[n]) for n in NAMES):
            self.q = tuple(float(values[n]) for n in NAMES)
            self.last_received = time.monotonic()

    def announce(self, s):
        self.status_pub.publish(String(data=s))
        if s != self.last_status:
            if s.startswith('COLLISION') or s.startswith('INVALID'):
                self.get_logger().warn(s)
            elif s.startswith('ERROR'):
                self.get_logger().error(s)
            else:
                self.get_logger().info(s)
            self.last_status = s

    def render(self, joint_positions, colliding_links=(), hide=False):
        display = DisplayRobotState()
        display.state.is_diff = False
        if joint_positions is not None:
            display.state.joint_state.name = list(NAMES)
            display.state.joint_state.position = list(joint_positions)
        display.hide = bool(hide)
        for name in sorted(set(colliding_links)):
            highlight = ObjectColor()
            highlight.id = name
            highlight.color = ColorRGBA(r=1.0, g=0.02, b=0.02, a=1.0)
            display.highlight_links.append(highlight)
        self.robot_pub.publish(display)

    def tick(self):
        now = time.monotonic()
        if self.q is None or now - self.last_received > self.state_timeout:
            # Never show a stale robot pose as current.
            self.render(self.q)
            self.announce('ERROR: no fresh /joint_states; collision status UNKNOWN')
            return

        if not self.client.service_is_ready():
            self.render(self.q)
            self.announce('ERROR: /check_state_validity unavailable')
            return

        if self.in_flight is not None:
            if now - self.sent_at > 3.0:
                # Timed-out request will be processed by its callback when/if it returns.
                self.render(self.q)
                self.announce('ERROR: collision service slow; status UNKNOWN')
            return

        q_snapshot = self.q
        request = GetStateValidity.Request()
        request.group_name = 'ur_manipulator'
        request.robot_state.is_diff = False
        request.robot_state.joint_state.name = list(NAMES)
        request.robot_state.joint_state.position = list(q_snapshot)

        self.sent_at = now
        future = self.client.call_async(request)
        self.in_flight = future
        future.add_done_callback(lambda f: self.on_result(f, q_snapshot))

    def on_result(self, future, query_state):
        self.in_flight = None
        try:
            result = future.result()
            if result is None:
                raise RuntimeError('empty service result')
        except Exception as exc:
            self.render(self.q)
            self.announce('ERROR: collision service: ' + str(exc))
            return

        # Discard delayed collision flags for a significantly different pose.
        if self.q is None or any(abs(a - b) > 0.02 for a, b in zip(self.q, query_state)):
            return
        if time.monotonic() - self.last_received > self.state_timeout:
            self.render(self.q)
            self.announce('ERROR: stale /joint_states; status UNKNOWN')
            return

        if result.valid:
            self.render(query_state)
            self.announce('CLEAR: MoveIt state valid')
            return

        links = set()
        pairs = set()
        for c in result.contacts:
            name1, name2 = c.contact_body_1, c.contact_body_2
            pairs.add(tuple(sorted((name1, name2))))
            if c.body_type_1 == 0:  # ContactInformation.ROBOT_LINK
                links.add(name1)
            if c.body_type_2 == 0:
                links.add(name2)

        self.render(query_state, links)
        if pairs:
            label = '; '.join(' <-> '.join(p) for p in sorted(pairs)[:8])
            self.announce('COLLISION: ' + label)
        else:
            self.announce('INVALID: no contact pairs (joint bounds or constraints?)')


def main():
    rclpy.init()
    node = UR3eCollisionMonitor()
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
