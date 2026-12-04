#!/usr/bin/env python3
"""MoveIt planning-only for live UR CB3 RTDE state.

Run alongside the EXISTING real_sync.launch.py. This launch:
- starts only move_group (no duplicate Gazebo/GUI/bridges)
- subscribes to /ur3/planning_joint_states, not RAW or simulated /joint_states
- does NOT expose trajectory execution from MoveIt
- does NOT command the physical robot or Gazebo controller

It is an integration step, NOT a real-robot trajectory executor.
"""
from pathlib import Path
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import Command, FindExecutable
from launch_ros.parameter_descriptions import ParameterValue


def load_yaml(path):
    with open(path, encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def generate_launch_description():
    pkg = Path(get_package_share_directory('ur3e_moveit_config'))
    description = (Path(get_package_share_directory('ur3e_description'))
                   / 'urdf' / 'ur3e.urdf.xacro')

    urdf = {
        'robot_description': ParameterValue(Command([
            FindExecutable(name='xacro'), ' ', str(description),
            ' ur_type:=ur3 sim_mode:=view with_gripper:=true',
        ]), value_type=str),
    }
    srdf = {
        'robot_description_semantic':
            (pkg / 'config' / 'ur3e_workcell.srdf').read_text(encoding='utf-8')
    }
    kinematics = {
        'robot_description_kinematics': load_yaml(pkg / 'config' / 'kinematics.yaml')
    }
    limits = {
        'robot_description_planning': load_yaml(pkg / 'config' / 'joint_limits.yaml')
    }
    ompl_config = load_yaml(pkg / 'config' / 'ompl_planning.yaml')
    ompl = {
        'planning_pipelines': ['ompl'],
        'default_planning_pipeline': 'ompl',
        'ompl': {
            'planning_plugin': 'ompl_interface/OMPLPlanner',
            'request_adapters': (
                'default_planner_request_adapters/AddTimeOptimalParameterization '
                'default_planner_request_adapters/FixWorkspaceBounds '
                'default_planner_request_adapters/FixStartStateBounds '
                'default_planner_request_adapters/FixStartStateCollision '
                'default_planner_request_adapters/FixStartStatePathConstraints'
            ),
            'start_state_max_bounds_error': 0.1,
            **ompl_config,
        },
    }
    scene = {
        'publish_planning_scene': True,
        'publish_geometry_updates': True,
        'publish_state_updates': True,
        'publish_transforms_updates': True,
        'publish_robot_description_semantic': True,
    }
    # Deliberately disable MoveIt execution: the existing Gazebo trajectory
    # controller is reserved for the RTDE->Gazebo mirror.
    safety = {
        'allow_trajectory_execution': False,
        'moveit_manage_controllers': False,
        'use_sim_time': False,
    }
    move_group = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        output='screen',
        parameters=[urdf, srdf, kinematics, limits, ompl, scene, safety],
        remappings=[('/joint_states', '/ur3/planning_joint_states')],
    )
    return LaunchDescription([move_group])

