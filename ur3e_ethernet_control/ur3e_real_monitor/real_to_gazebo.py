#!/usr/bin/env python3
"""Mirror *real* UR CB3 RTDE JointState into a Gazebo-only ROS 2 trajectory controller.

Does not issue any commands to the real robot. Start only while the Gazebo
trajectory controller is running and the simulated Pick & Place is stopped.
"""
import argparse
import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

JOINTS = (
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
)


def wrap_pi(value):
    return (value + math.pi) % (2.0 * math.pi) - math.pi


class RealToGazebo(Node):
    def __init__(self, args):
        super().__init__('ur3e_real_to_gazebo')
        self.args = args
        self.last_pos = None
        self.last_receive = 0.0
        self.previous_pos = None
        self.last_warn = 0.0
        self.pub = self.create_publisher(JointTrajectory, args.controller_topic, 10)
        self.sub = self.create_subscription(JointState, args.real_topic, self.on_joint, 10)
        self.timer = self.create_timer(1.0 / args.hz, self.tick)
        self.get_logger().info(
            f'REAL -> GAZEBO ONLY: {args.real_topic} -> {args.controller_topic} '
            f'({args.hz:g} Hz). J6 wrapped only on Gazebo copy. '
            f'MoveIt/Gazebo Pick & Place must NOT command the same controller concurrently.')

    def on_joint(self, msg):
        lookup = dict(zip(msg.name, msg.position))
        if not all(j in lookup for j in JOINTS):
            self.warn('Joint names in RTDE message do not match UR3e joints')
            return
        pos = [float(lookup[j]) for j in JOINTS]
        if not all(math.isfinite(p) for p in pos):
            self.warn('Nonfinite RTDE position; ignoring')
            return
        if all(abs(p) < 1e-9 for p in pos):
            self.warn('All six RTDE joints are zero; waiting for valid powered-on state')
            return
        # The real CB3 may report Wrist 3 > 360 degrees. Keep RTDE untouched,
        # display its equivalent orientation in Gazebo without 10+ turns.
        if self.args.wrap_j6:
            pos[5] = wrap_pi(pos[5])
        # Basic telemetry sanity guard: a 1-frame jump is not a physical motion.
        if self.previous_pos is not None:
            delta = [abs(wrap_pi(pos[i] - self.previous_pos[i])) if i == 5 and self.args.wrap_j6
                     else abs(pos[i] - self.previous_pos[i]) for i in range(6)]
            if max(delta) > math.radians(self.args.max_jump_deg):
                self.warn(f'Unexpected RTDE jump {max(delta)*180/math.pi:.1f} deg; ignoring sample')
                return
        self.previous_pos = pos
        self.last_pos = pos
        self.last_receive = time.monotonic()

    def warn(self, msg):
        if time.monotonic() - self.last_warn > 3.0:
            self.get_logger().warn(msg)
            self.last_warn = time.monotonic()

    def tick(self):
        if self.last_pos is None or time.monotonic() - self.last_receive > self.args.timeout:
            self.warn('Waiting for fresh real joint states; no Gazebo commands sent')
            return
        if self.pub.get_subscription_count() == 0:
            self.warn(f'No Gazebo trajectory controller subscriber on {self.args.controller_topic}')
            return
        traj = JointTrajectory()
        traj.joint_names = list(JOINTS)
        # stamp=0: trajectory starts on reception, independent of Gazebo sim clock.
        point = JointTrajectoryPoint()
        point.positions = list(self.last_pos)
        millis = int(self.args.duration * 1000)
        point.time_from_start = Duration(sec=millis // 1000, nanosec=(millis % 1000) * 1_000_000)
        traj.points = [point]
        self.pub.publish(traj)


def main():
    parser = argparse.ArgumentParser(description='Mirror real CB3 RTDE positions into Gazebo trajectory controller only')
    parser.add_argument('--real-topic', default='/ur3/real_joint_states')
    parser.add_argument('--controller-topic', default='/joint_trajectory_controller/joint_trajectory')
    parser.add_argument('--hz', type=float, default=10.0)
    parser.add_argument('--duration', type=float, default=0.15, help='Seconds from now for each Gazebo target')
    parser.add_argument('--timeout', type=float, default=0.5, help='Stop updating Gazebo when RTDE stale')
    parser.add_argument('--max-jump-deg', type=float, default=90.0)
    parser.add_argument('--no-wrap-j6', dest='wrap_j6', action='store_false', help='Do not wrap J6 for Gazebo; only if Gazebo supports multi-turn')
    args = parser.parse_args()
    if args.hz <= 0 or args.duration <= 0 or args.timeout <= 0 or args.max_jump_deg <= 0:
        parser.error('hz, duration, timeout and max-jump-deg must be positive')
    rclpy.init()
    node = RealToGazebo(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
