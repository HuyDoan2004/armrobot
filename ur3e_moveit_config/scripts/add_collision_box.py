#!/usr/bin/env python3
"""Add/remove a demo obstacle to MoveIt PlanningScene (NOT Gazebo physics).
Usage:
  python3 scripts/add_collision_box.py --x 0.30 --y 0.0 --z 0.15 --sx 0.10 --sy 0.10 --sz 0.20
  python3 scripts/add_collision_box.py --remove
"""
import argparse
import sys
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--remove', action='store_true')
    p.add_argument('--id', default='demo_obstacle')
    p.add_argument('--frame', default='base_link')
    for field, default in [('x', 0.30), ('y', 0.0), ('z', 0.15),
                           ('sx', 0.10), ('sy', 0.10), ('sz', 0.20)]:
        p.add_argument('--' + field, type=float, default=default)
    args = p.parse_args()
    if min(args.sx, args.sy, args.sz) <= 0:
        p.error('Box dimensions must be positive')

    rclpy.init()
    node = Node('ur3e_collision_box_demo')
    client = node.create_client(ApplyPlanningScene, '/apply_planning_scene')
    if not client.wait_for_service(timeout_sec=10):
        node.get_logger().error('MoveIt /apply_planning_scene unavailable. Start MoveIt first.')
        node.destroy_node(); rclpy.shutdown(); return 1

    co = CollisionObject()
    co.header.frame_id = args.frame
    co.id = args.id
    if args.remove:
        co.operation = CollisionObject.REMOVE
    else:
        cube = SolidPrimitive()
        cube.type = SolidPrimitive.BOX
        cube.dimensions = [args.sx, args.sy, args.sz]
        pos = Pose()
        pos.orientation.w = 1.0
        pos.position.x = args.x
        pos.position.y = args.y
        pos.position.z = args.z
        co.primitives.append(cube)
        co.primitive_poses.append(pos)
        co.operation = CollisionObject.ADD

    scene = PlanningScene()
    scene.is_diff = True
    scene.world.collision_objects.append(co)
    request = ApplyPlanningScene.Request()
    request.scene = scene
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=10)
    if not future.done() or future.result() is None:
        node.get_logger().error('No response from MoveIt')
        code = 1
    else:
        response = future.result()
        code = 0 if response.success else 1
        node.get_logger().info(('SUCCESS' if response.success else 'FAILED') +
                               (' remove' if args.remove else ' add') + f' {args.id}')
    node.destroy_node(); rclpy.shutdown()
    return code

if __name__ == '__main__':
    sys.exit(main())
