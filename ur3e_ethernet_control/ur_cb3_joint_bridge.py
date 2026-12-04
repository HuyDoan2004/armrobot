#!/usr/bin/env python3
"""Read-only Universal Robots CB3 RTDE -> separate ROS 2 JointState stream.

Does not command motion. Does not replace Gazebo's /joint_states.
Requires ur3e_rtde.py (existing working RTDE v2 client) next to this file.
"""
import argparse
import math
import threading
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from ur3e_rtde import RTDEClient

JOINTS = (
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
)


class URCB3JointBridge(Node):
    def __init__(self, ip, frequency, topic):
        super().__init__('ur_cb3_joint_bridge')
        self.ip = ip
        self.frequency = frequency
        self.publisher = self.create_publisher(JointState, topic, 10)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest = None
        self._sequence = 0
        self._published_sequence = -1
        self._last_warning = 0.0
        self.worker = threading.Thread(target=self._read_rtde, daemon=True)
        self.worker.start()
        self.timer = self.create_timer(1.0 / frequency, self._publish_latest)
        self.get_logger().info(
            f'READ ONLY: CB3 {ip}:30004 -> {topic} at up to {frequency:g} Hz; '
            'Gazebo /joint_states unchanged.'
        )

    def _read_rtde(self):
        while not self._stop.is_set():
            try:
                with RTDEClient(self.ip, frequency=self.frequency, timeout=3.0) as client:
                    version = client.start()
                    if version[0] != 3:
                        raise RuntimeError(f'Expected UR CB3 firmware, got {version}')
                    self.get_logger().info(f'RTDE connected: firmware {version}')
                    for sample in client.samples(count=0):
                        if self._stop.is_set():
                            return
                        q = sample['actual_q']
                        qd = sample['actual_qd']
                        if len(q) != 6 or len(qd) != 6:
                            raise RuntimeError('Unexpected joint count')
                        if not all(math.isfinite(v) for v in q + qd):
                            raise RuntimeError('Non-finite joint values')
                        with self._lock:
                            self._latest = (list(q), list(qd), time.monotonic())
                            self._sequence += 1
            except Exception as exc:
                if not self._stop.is_set():
                    self.get_logger().error(f'RTDE disconnected: {exc}; retry in 2 s')
                    self._stop.wait(2.0)

    def _publish_latest(self):
        with self._lock:
            sample = self._latest
            seq = self._sequence
        if sample is None or seq == self._published_sequence:
            return
        q, qd, received = sample
        # Never keep publishing a stale robot pose as though it were live.
        if time.monotonic() - received > 0.25:
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINTS)
        msg.position = q  # raw, unwrapped controller radians: do NOT modulo 2*pi
        msg.velocity = qd
        self.publisher.publish(msg)
        self._published_sequence = seq

    def shutdown(self):
        self._stop.set()
        self.worker.join(timeout=3.5)


def main():
    parser = argparse.ArgumentParser(description='CB3 RTDE read-only ROS 2 joint bridge')
    parser.add_argument('--ip', default='192.168.50.10')
    parser.add_argument('--hz', type=float, default=25.0)
    parser.add_argument('--topic', default='/ur3/real_joint_states')
    args, ros_args = parser.parse_known_args()
    if not 1 <= args.hz <= 125:
        parser.error('CB3 sampling frequency must be in [1, 125] Hz')
    rclpy.init(args=ros_args)
    node = URCB3JointBridge(args.ip, args.hz, args.topic)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
