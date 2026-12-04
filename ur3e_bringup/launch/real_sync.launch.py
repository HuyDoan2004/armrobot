#!/usr/bin/env python3
"""Start the existing CB3 GUI + RTDE -> Gazebo/RViz monitor in one ROS 2 launch.

No physical robot motion is commanded by this launch.
Do not run the simulated Pick & Place controller at the same time.
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    GroupAction,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, Command, FindExecutable
from launch_ros.actions import Node, SetRemap
from launch_ros.parameter_descriptions import ParameterValue



# Reject overlapping local sessions before starting any children.
# Never kill a process automatically: its ownership or purpose may differ.
def _conflicting_process(args, scripts, camera, camera_tf, vision, planning, grasp, viewer, gazebo):
    if not args:
        return False
    exe = Path(args[0]).name
    # Match executable/script arguments, not arbitrary substrings in shell commands.
    if exe.startswith('python'):
        entry = Path(args[1]).name if len(args) > 1 else ''
        script = Path(args[1]).resolve() if len(args) > 1 else None
        if script in {scripts / name for name in (
            'ur_cb3_control_gui.py', 'ur_cb3_joint_bridge.py',
            'ur3e_planning_joint_bridge.py',
            'ur3e_one_command/real_sync_manager.py',
        )}:
            return True
        if gazebo and script == scripts / 'ur3e_real_monitor/real_to_gazebo.py':
            return True
        if vision and entry == 'detector' and 'ur3e_vision' in args[1]:
            return True
        if grasp and entry == 'grasp_calibration.py' and 'ur3e_vision' in args[1]:
            return True
    else:
        entry = exe
    if entry == 'ros2' and 'launch' in args:
        if 'ur3e_bringup' in args and 'real_sync.launch.py' in args:
            return True
        if camera and 'realsense2_camera' in args and 'rs_launch.py' in args:
            return True
        if vision and 'ur3e_vision' in args and 'vision.launch.py' in args:
            return True
        if planning and 'real_moveit_planning.launch.py' in args:
            return True
    if exe == 'robot_state_publisher' and any(
            a == '__node:=ur3e_real_robot_state_publisher' for a in args):
        return True
    if camera and exe == 'realsense2_camera_node':
        return True
    if camera_tf and (exe == 'static_transform_publisher' or
                      (entry == 'ros2' and 'static_transform_publisher' in args)):
        if 'wrist_3_link' in args and 'camera_link' in args:
            return True
    if planning and exe == 'move_group':
        return True
    if viewer and (exe == 'rqt_image_view' or
                   (exe.startswith('python') and entry == 'rqt_image_view')):
        return True
    return False


def _check_existing_processes(scripts, **options):
    conflicts = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            args = [a.decode(errors='replace') for a in
                    (entry / 'cmdline').read_bytes().split(b'\0') if a]
            if _conflicting_process(args, scripts, **options):
                conflicts.append((entry.name, ' '.join(args)))
        except (OSError, ValueError):
            continue
    if conflicts:
        details = '\n'.join(f'PID {pid}: {cmd}' for pid, cmd in conflicts)
        raise RuntimeError('Existing local UR3/ROS processes detected. '
                           'Stop the conflicting session normally before restarting. '
                           'No process was terminated automatically.\n' + details)


def _create_actions(context, *args, **kwargs):
    ws = Path.home() / 'ur3e_ws'
    scripts = ws / 'src' / 'ur3e_ethernet_control'
    monitor = scripts / 'ur3e_real_monitor'

    gui = scripts / 'ur_cb3_control_gui.py'
    rtde = scripts / 'ur_cb3_joint_bridge.py'
    mirror = monitor / 'real_to_gazebo.py'
    ip = LaunchConfiguration('robot_ip').perform(context)
    hz = LaunchConfiguration('rtde_hz').perform(context)
    def enabled(name):
        return LaunchConfiguration(name).perform(context).lower() in ('1','true','yes','on')

    use_gazebo = enabled('enable_gazebo')
    _check_existing_processes(
        scripts.resolve(), camera=enabled('enable_camera'),
        camera_tf=enabled('enable_camera_tf'), vision=enabled('enable_vision'),
        planning=enabled('enable_moveit_planning'), grasp=enabled('enable_grasp_preview'),
        viewer=enabled('enable_camera_viewer'), gazebo=use_gazebo,
    )
    for file in (gui, rtde):
        if not file.is_file():
            raise RuntimeError(f'Missing required file: {file}')

    actions = []
    # Include child launches in the same launch service; scope local settings.
    if enabled('enable_camera'):
        rs_launch = Path(get_package_share_directory('realsense2_camera')) / 'launch' / 'rs_launch.py'
        actions.append(GroupAction(actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(rs_launch)),
            launch_arguments={
                'enable_color': 'true', 'enable_depth': 'true',
                'align_depth.enable': 'true', 'enable_sync': 'true',
                'rgb_camera.color_profile': '1280x720x30',
                'depth_module.depth_profile': '640x480x30',
                'align_depth.frames_queue_size': '2',
            }.items(),
        )]))
    if enabled('enable_camera_tf'):
        actions.append(Node(
            package='tf2_ros', executable='static_transform_publisher',
            output='screen', arguments=[
            '--x','-0.035718836983',
            '--y','-0.011282152002',
            '--z','0.067251302356',
            '--qx','0.263000508801',
            '--qy','-0.653722597599',
            '--qz','0.264482793796',
            '--qw','0.658427178620',
            '--frame-id','wrist_3_link','--child-frame-id','camera_link',
            ],
        ))
    if enabled('enable_vision'):
        ai = Path.home() / 'Documents' / 'AI_jetson'
        ai_entries = [str(ai/n) for n in ('nanoowl','nanosam','torch2trt')]
        py_path = os.pathsep.join(ai_entries + [os.environ.get('PYTHONPATH','')])
        vision_launch = Path(get_package_share_directory('ur3e_vision')) / 'launch' / 'vision.launch.py'
        actions.append(GroupAction(actions=[
            SetEnvironmentVariable('PYTHONPATH', py_path),
            IncludeLaunchDescription(PythonLaunchDescriptionSource(str(vision_launch))),
        ]))
    if enabled('enable_grasp_preview'):
        grasp = ws / 'src' / 'ur3e_vision' / 'ur3e_vision' / 'grasp_calibration.py'
        if not grasp.is_file():
            raise RuntimeError('Missing grasp_calibration.py: '+str(grasp))
        actions.append(ExecuteProcess(cmd=[
            'python3',str(grasp),'--ros-args',
            '-p','jaw_axis_tcp:=x','-p','mount_offset_deg:=-45.0',
        ], name='ur3e_grasp_calibration', output='screen'))
    if enabled('enable_moveit_planning'):
        planning = Path(get_package_share_directory('ur3e_bringup')) / 'launch' / 'real_moveit_planning.launch.py'
        if not planning.is_file():
            raise RuntimeError('Install provided real_moveit_planning.launch.py at '+str(planning))
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(str(planning))))
    # Camera viewer does not send any robot commands.
    if enabled('enable_camera_viewer'):
        actions.append(Node(package='rqt_image_view', executable='rqt_image_view',
                            output='screen'))
    # Publish planning-only SO(2) equivalents. Raw RTDE and physical TF stay unchanged.
    planning_bridge = scripts / 'ur3e_planning_joint_bridge.py'
    if not planning_bridge.is_file():
        raise RuntimeError('Missing planning bridge: ' + str(planning_bridge))
    planning_bridge_process = ExecuteProcess(
        cmd=['python3', str(planning_bridge)],
        name='ur3e_planning_joint_bridge', output='screen')

    # Authoritative real robot TF: RTDE /ur3/real_joint_states, wall-clock stamps.
    robot_xacro = (Path(get_package_share_directory('ur3e_description')) /
                   'urdf' / 'ur3e.urdf.xacro')
    real_rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='ur3e_real_robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': ParameterValue(Command([
                FindExecutable(name='xacro'), ' ', str(robot_xacro),
                ' ur_type:=ur3 sim_mode:=view with_gripper:=true'
            ]), value_type=str),
            'use_sim_time': False,
        }],
        remappings=[('/joint_states', '/ur3/real_joint_states')],
    )

    # Real robot services remain independent of simulation.
    core = [
        ExecuteProcess(cmd=['python3', str(gui)], name='ur3e_cb3_gui', output='screen'),
        ExecuteProcess(
            cmd=['python3', str(rtde), '--ip', ip, '--hz', hz],
            name='ur3e_cb3_rtde_bridge', output='screen',
        ),
        real_rsp,
        planning_bridge_process,
    ]

    if use_gazebo:
        if not mirror.is_file():
            raise RuntimeError(f'Missing required file: {mirror}')
        gripper_share = Path(get_package_share_directory('ur3e_gripper_description'))
        share_parent = str(gripper_share.parent)
        previous = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
        entries = [share_parent] + [p for p in previous.split(os.pathsep) if p and p != share_parent]
        gazebo_launch = Path(get_package_share_directory('ur3e_gazebo')) / 'launch' / 'simulation.launch.py'
        if not gazebo_launch.is_file():
            raise RuntimeError(f'Gazebo launch not found: {gazebo_launch}')
        core.insert(0, SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.pathsep.join(entries)))
        core.append(GroupAction(actions=[
            SetRemap(src='/tf', dst='/gazebo/tf'),
            SetRemap(src='/tf_static', dst='/gazebo/tf_static'),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(gazebo_launch)),
                launch_arguments={'mode': LaunchConfiguration('mode')}.items(),
            ),
        ]))
        core.append(TimerAction(period=10.0, actions=[ExecuteProcess(
            cmd=['python3', str(mirror)], name='ur3e_real_to_gazebo', output='screen',
        )]))
        # Preserve the legacy RViz shutdown only in Gazebo mode.
        if enabled('enable_legacy_rviz_shutdown'):
            core.append(TimerAction(period=25.0, actions=[ExecuteProcess(
                cmd=['bash', '-c', 'pkill -TERM -x rviz2 || true'],
                name='ur3e_disable_rviz', output='screen',
            )]))

    return core + actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value='192.168.50.10', description='CB3 RTDE IP'),
        DeclareLaunchArgument('rtde_hz', default_value='25', description='RTDE bridge frequency'),
        DeclareLaunchArgument('mode', default_value='gz', description='Gazebo launch mode compatibility'),
        DeclareLaunchArgument('enable_gazebo', default_value='false', description='Start Gazebo and real-to-Gazebo mirror'),
        DeclareLaunchArgument('enable_legacy_rviz_shutdown', default_value='false', description='Opt in to legacy global RViz shutdown (Gazebo mode only)'),
        DeclareLaunchArgument('enable_camera', default_value='true'),
        DeclareLaunchArgument('enable_camera_tf', default_value='true'),
        DeclareLaunchArgument('enable_vision', default_value='true'),
        DeclareLaunchArgument('enable_grasp_preview', default_value='true'),
        DeclareLaunchArgument('enable_moveit_planning', default_value='true'),
        DeclareLaunchArgument('enable_camera_viewer', default_value='true'),
        OpaqueFunction(function=_create_actions),
    ])


