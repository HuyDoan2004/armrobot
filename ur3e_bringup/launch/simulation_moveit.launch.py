#!/usr/bin/env python3
"""Launch Gazebo + MoveIt 2 + exactly one MoveIt RViz, simulation only.

Uses existing project launch files without changing controllers, URDF or GUI.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution


def generate_launch_description():
    gazebo_launch = PathJoinSubstitution([
        FindPackageShare('ur3e_gazebo'), 'launch', 'simulation.launch.py'
    ])
    moveit_launch = PathJoinSubstitution([
        FindPackageShare('ur3e_moveit_config'), 'launch', 'moveit.launch.py'
    ])

    # Gazebo resolves model://ur3e_gripper_description/meshes/gripper_static.stl
    # relative to the parent directory containing the gripper ROS package.
    gripper_share = get_package_share_directory('ur3e_gripper_description')
    gripper_parent = os.path.dirname(gripper_share)
    previous_paths = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    resource_paths = os.pathsep.join(
        p for p in [gripper_parent, previous_paths] if p
    )

    return LaunchDescription([
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', resource_paths),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gazebo_launch),
            launch_arguments={
                'gui': 'true',
                'mode': 'gz',
                'rviz': 'false',  # Do not start the plain Gazebo RViz.
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(moveit_launch),
            launch_arguments={
                'launch_rviz': 'true',  # One RViz with MoveIt MotionPlanning.
            }.items(),
        ),
    ])

