#!/usr/bin/env python3
"""UR CB3 live RViz monitor, read-only. ROS 2 Humble.

Uses existing xacro and /ur3/real_joint_states. Does not launch MoveIt, Gazebo,
or command robot movement.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, LogInfo, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _parse_frames(urdf):
    tree = ET.fromstring(urdf)
    links = {elem.attrib['name'] for elem in tree.findall('link')}
    child_links = {elem.find('child').attrib['link'] for elem in tree.findall('joint') if elem.find('child') is not None}
    parents = {elem.find('parent').attrib['link'] for elem in tree.findall('joint') if elem.find('parent') is not None}
    roots = sorted(links - child_links)
    if len(roots) != 1:
        raise RuntimeError(f'URDF must have exactly one root link, found: {roots}')
    root = roots[0]
    leaves = links - parents
    for name in ('tool0', 'tcp', 'tcp_link', 'ee_link', 'flange', 'wrist_3_link'):
        if name in links:
            tip = name
            break
    else:
        tip = sorted(leaves)[0] if leaves else root
    return root, tip, links


def _rviz_config(root_frame, topic):
    # Minimal stock RViz config; generated per URDF root frame.
    return {
        'Panels': [
            {'Class': 'rviz_common/Displays', 'Name': 'Displays',
             'Property Tree Widget': {'Expanded': ['/Global Options1', '/RobotModel1', '/TCP Trail1']}}
        ],
        'Visualization Manager': {
            'Class': '',
            'Global Options': {
                'Background Color': '48; 48; 48',
                'Fixed Frame': root_frame,
                'Frame Rate': 30,
            },
            'Displays': [
                {'Class': 'rviz_default_plugins/Grid', 'Name': 'Grid', 'Enabled': True,
                 'Cell Size': 0.1, 'Plane': 'XY', 'Plane Cell Count': 20,
                 'Color': '160; 160; 164', 'Alpha': 0.35, 'Reference Frame': '<Fixed Frame>'},
                {'Class': 'rviz_default_plugins/RobotModel', 'Name': 'RobotModel', 'Enabled': True,
                 'Visual Enabled': True, 'Collision Enabled': False, 'Alpha': 1.0,
                 'Description Source': 'Topic',
                 'Description Topic': {'Value': '/robot_description', 'Reliability Policy': 'Reliable',
                                       'Durability Policy': 'Transient Local', 'History Policy': 'Keep Last', 'Depth': 1}},
                {'Class': 'rviz_default_plugins/Path', 'Name': 'TCP Trail', 'Enabled': True,
                 'Topic': {'Value': topic, 'Reliability Policy': 'Reliable',
                           'Durability Policy': 'Volatile', 'History Policy': 'Keep Last', 'Depth': 10},
                 'Line Style': 'Lines', 'Line Width': 0.012, 'Color': '255; 190; 35', 'Alpha': 1.0,
                 'Buffer Length': 1},
                {'Class': 'rviz_default_plugins/TF', 'Name': 'TF', 'Enabled': False},
            ],
            'Tools': [{'Class': 'rviz_default_plugins/Interact'},
                      {'Class': 'rviz_default_plugins/MoveCamera'},
                      {'Class': 'rviz_default_plugins/Select'}],
            'Views': {'Current': {'Class': 'rviz_default_plugins/Orbit', 'Distance': 1.5,
                                  'Focal Point': '0; 0; 0.2', 'Pitch': 0.55, 'Yaw': 0.75}},
        },
        'Window Geometry': {'Width': 1200, 'Height': 850}
    }


def _setup(context, *args, **kwargs):
    xacro_file = LaunchConfiguration('xacro_file').perform(context)
    if not os.path.isfile(xacro_file):
        raise RuntimeError(f'Xacro file does not exist: {xacro_file}')
    completed = subprocess.run(['xacro', xacro_file], capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f'Could not expand current xacro:\n{completed.stderr}')
    robot_description = completed.stdout
    root, inferred_tip, links = _parse_frames(robot_description)

    requested_tip = LaunchConfiguration('tcp_frame').perform(context).strip()
    tip = requested_tip or inferred_tip
    if tip not in links:
        raise RuntimeError(f'tcp_frame={tip} not found in xacro links. Example links: {sorted(links)[-25:]}')

    trail_file = str(Path(__file__).with_name('tcp_path_monitor.py'))
    if not os.path.isfile(trail_file):
        raise RuntimeError(f'Missing TCP monitor beside launch file: {trail_file}')
    trail_topic = '/ur3/real_tcp_path'
    config = _rviz_config(root, trail_topic)
    config_path = os.path.join(tempfile.gettempdir(), 'ur3e_real_monitor.rviz')
    with open(config_path, 'w', encoding='utf8') as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

    return [
        LogInfo(msg=f'Live UR monitor: URDF={xacro_file}, fixed_frame={root}, TCP={tip}, joint_states=/ur3/real_joint_states'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             name='ur3e_real_state_publisher', output='screen',
             parameters=[{'robot_description': robot_description, 'use_sim_time': False}],
             remappings=[('/joint_states', '/ur3/real_joint_states')]),
        LogInfo(msg='Read-only monitor; no joint controllers started.'),
        ExecuteProcess(
            cmd=['python3', trail_file, '--fixed-frame', root, '--tcp-frame', tip],
            name='ur3e_tcp_path_monitor', output='screen'),
        Node(package='rviz2', executable='rviz2', name='ur3e_real_rviz',
             arguments=['-d', config_path], output='screen'),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('xacro_file', default_value=str(Path.home() / 'ur3e_ws/src/ur3e_description/urdf/ur3e.urdf.xacro')),
        DeclareLaunchArgument('tcp_frame', default_value='',
                              description='Optional exact TCP link. Default: auto-detect tool0/tcp/ee_link/etc.'),
        OpaqueFunction(function=_setup),
    ])
