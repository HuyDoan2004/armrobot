#!/usr/bin/env python3
"""Passive UR3e controller tracking-error logger (ROS 2 Humble).

Does not command or modify robot motion. Logs desired vs actual joint
positions from JointTrajectoryControllerState during an externally run cycle.
"""
import argparse
import csv
import math
import os
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from control_msgs.msg import JointTrajectoryControllerState

JOINTS = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]
RAD_TO_DEG = 180.0 / math.pi

class Monitor(Node):
    def __init__(self, path, topic):
        super().__init__('ur3e_accuracy_monitor')
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_file = self.path.open('w', newline='', buffering=1)
        fields = ['wall_time_s', 'ros_time_s']
        for j in JOINTS:
            fields += [f'{j}_desired_deg', f'{j}_actual_deg', f'{j}_error_deg']
        fields += ['max_abs_error_deg', 'rms_error_deg']
        self.writer = csv.DictWriter(self.csv_file, fieldnames=fields)
        self.writer.writeheader()
        self.count = 0
        self.sumsq = {j: 0.0 for j in JOINTS}
        self.maxerr = {j: 0.0 for j in JOINTS}
        self.start = time.monotonic()
        self.sub = self.create_subscription(JointTrajectoryControllerState, topic, self.callback, 20)
        self.get_logger().info(f'Logging: {topic} -> {self.path}')
        self.get_logger().info('Start Pick & Place in another terminal. Ctrl+C here after it finishes.')

    def callback(self, msg):
        names = list(msg.joint_names)
        if any(j not in names for j in JOINTS):
            return
        d = list(msg.desired.positions)
        a = list(msg.actual.positions)
        if len(d) < len(names) or len(a) < len(names):
            return
        stamp = msg.header.stamp
        row = {'wall_time_s': f'{time.time():.6f}',
               'ros_time_s': f'{stamp.sec + stamp.nanosec * 1e-9:.9f}'}
        errors = []
        for j in JOINTS:
            i = names.index(j)
            desired = d[i] * RAD_TO_DEG
            actual = a[i] * RAD_TO_DEG
            err = (a[i] - d[i]) * RAD_TO_DEG
            if not all(math.isfinite(v) for v in (desired, actual, err)):
                return
            row[f'{j}_desired_deg'] = f'{desired:.8f}'
            row[f'{j}_actual_deg'] = f'{actual:.8f}'
            row[f'{j}_error_deg'] = f'{err:.8f}'
            errors.append(err)
            self.sumsq[j] += err * err
            self.maxerr[j] = max(self.maxerr[j], abs(err))
        row['max_abs_error_deg'] = f'{max(map(abs, errors)):.8f}'
        row['rms_error_deg'] = f'{math.sqrt(sum(e * e for e in errors) / len(errors)):.8f}'
        self.writer.writerow(row)
        self.count += 1

    def finish(self):
        self.csv_file.close()
        print(f'\nCSV: {self.path} | samples: {self.count}')
        if not self.count:
            print('No controller_state samples. Check topic name and ROS_DOMAIN_ID.')
            return
        print('JOINT TRACKING ERROR (desired vs actual; all collected samples):')
        for j in JOINTS:
            print(f'  {j}: RMSE={math.sqrt(self.sumsq[j] / self.count):.4f} deg, '
                  f'MAX={self.maxerr[j]:.4f} deg')
        print('Note: These are tracking errors, not TCP pose error or final target error.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='logs/pick_place_accuracy/joint_tracking.csv')
    parser.add_argument('--topic', default='/joint_trajectory_controller/controller_state')
    args = parser.parse_args()
    rclpy.init()
    monitor = Monitor(args.output, args.topic)
    try:
        rclpy.spin(monitor)
    except KeyboardInterrupt:
        pass
    finally:
        monitor.finish()
        monitor.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()

