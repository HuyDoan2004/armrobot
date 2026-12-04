"""Launch Gazebo Sim + UR3e URDF + gz_ros2_control + RViz. No real hardware driver."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import PythonExpression
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    gui = LaunchConfiguration('gui')
    mode = LaunchConfiguration('mode')
    control_enabled = IfCondition(PythonExpression(["'", mode, "' == 'gz'"]))
    rviz = LaunchConfiguration('rviz')
    world = LaunchConfiguration('world')
    xacro = PathJoinSubstitution([FindPackageShare('ur3e_description'), 'urdf', 'ur3e.urdf.xacro'])
    controllers = PathJoinSubstitution([FindPackageShare('ur3e_control'), 'config', 'controllers.yaml'])
    rviz_cfg = PathJoinSubstitution([FindPackageShare('ur_description'), 'rviz', 'view_robot.rviz'])
    robot_description_content = Command([
        FindExecutable(name='xacro'), ' ', xacro,
        ' ur_type:=ur3 sim_mode:=', mode,
        ' simulation_controllers:=', controllers,
    ])
    robot_xml = ParameterValue(robot_description_content, value_type=str)
    gazebo_launch = PathJoinSubstitution([FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py'])

    gazebo_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch),
        launch_arguments={'gz_args': ['-r -v 4 ', world]}.items(),
        condition=IfCondition(gui),
    )
    gazebo_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch),
        launch_arguments={'gz_args': ['-s -r -v 4 ', world]}.items(),
        condition=UnlessCondition(gui),
    )
    rsp = Node(package='robot_state_publisher', executable='robot_state_publisher',
               parameters=[{'robot_description': robot_xml, 'use_sim_time': True}], output='screen')
    gz_spawn = Node(package='ros_gz_sim', executable='create',
                    arguments=['-string', robot_description_content, '-name', 'ur3e', '-allow_renaming', 'false'],
                    output='screen')
    clock = Node(package='ros_gz_bridge', executable='parameter_bridge',
                 arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
                 output='screen')
    joint_broadcaster = Node(package='controller_manager', executable='spawner',
                             arguments=['joint_state_broadcaster', '-c', '/controller_manager',
                                        '--controller-manager-timeout', '120'],
                             condition=control_enabled, output='screen')
    traj = Node(package='controller_manager', executable='spawner',
                arguments=['joint_trajectory_controller', '-c', '/controller_manager',
                           '--controller-manager-timeout', '120'],
                condition=control_enabled, output='screen')
    rviz_node = Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_cfg],
                     parameters=[{'use_sim_time': True}], condition=IfCondition(rviz), output='screen')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='Gazebo GUI'),
        DeclareLaunchArgument('mode', default_value='gz', description='gz: control, gz_view: visual-only diagnostic'),
        DeclareLaunchArgument('rviz', default_value='true', description='Start RViz'),
        DeclareLaunchArgument('world', default_value=PathJoinSubstitution([
            FindPackageShare('ur3e_gazebo'), 'worlds', 'lab.sdf'])),
        gazebo_gui, gazebo_headless, rsp, clock,
        TimerAction(period=5.0, actions=[gz_spawn]),
        joint_broadcaster, traj, rviz_node,
    ])
