#!/usr/bin/env python3
"""Log actual TCP trajectory from ROS TF, not commanded/MoveIt trajectory."""
import argparse
import math
from collections import deque

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener, TransformException


class TCPPathMonitor(Node):
    def __init__(self, fixed_frame, tcp_frame, max_points, min_distance):
        super().__init__('ur3e_real_tcp_path')
        self.fixed_frame = fixed_frame
        self.tcp_frame = tcp_frame
        self.path_points = deque(maxlen=max_points)
        self.min_distance = min_distance
        self.last_joint_time = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(JointState, '/ur3/real_joint_states', self._on_joint, 10)
        self.pub = self.create_publisher(Path, '/ur3/real_tcp_path', 10)
        self.timer = self.create_timer(0.1, self._sample)
        self.get_logger().info(f'Read-only TCP trail: {fixed_frame} -> {tcp_frame}, /ur3/real_tcp_path')

    def _on_joint(self, msg):
        if len(msg.name) >= 6 and len(msg.position) >= 6 and all(math.isfinite(p) for p in msg.position[:6]):
            self.last_joint_time = self.get_clock().now()

    def _sample(self):
        now = self.get_clock().now()
        if self.last_joint_time is None or (now - self.last_joint_time).nanoseconds > 1_000_000_000:
            return  # Do not extend the path using stale data after bridge disconnects.
        try:
            tf = self.tf_buffer.lookup_transform(self.fixed_frame, self.tcp_frame, rclpy.time.Time())
        except TransformException:
            return
        xyz = tf.transform.translation
        if not all(math.isfinite(v) for v in (xyz.x, xyz.y, xyz.z)):
            return
        if self.path_points:
            prev = self.path_points[-1].pose.position
            d2 = (xyz.x - prev.x)**2 + (xyz.y - prev.y)**2 + (xyz.z - prev.z)**2
            if d2 < self.min_distance**2:
                return
        pose = PoseStamped()
        pose.header.frame_id = self.fixed_frame
        pose.header.stamp = now.to_msg()
        pose.pose.position.x = xyz.x
        pose.pose.position.y = xyz.y
        pose.pose.position.z = xyz.z
        pose.pose.orientation = tf.transform.rotation
        self.path_points.append(pose)
        path = Path()
        path.header.frame_id = self.fixed_frame
        path.header.stamp = now.to_msg()
        path.poses = list(self.path_points)
        self.pub.publish(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixed-frame', required=True)
    parser.add_argument('--tcp-frame', required=True)
    parser.add_argument('--max-points', type=int, default=4000)
    parser.add_argument('--min-distance', type=float, default=0.002)
    args = parser.parse_args()
    rclpy.init()
    node = TCPPathMonitor(args.fixed_frame, args.tcp_frame, args.max_points, args.min_distance)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
