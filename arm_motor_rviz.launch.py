from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_rviz = LaunchConfiguration('use_rviz')
    joint_name = LaunchConfiguration('joint_name')
    port = LaunchConfiguration('port')
    motor_id = LaunchConfiguration('motor_id')
    rviz_direction = LaunchConfiguration('rviz_direction')

    xacro_file = PathJoinSubstitution([
        FindPackageShare('my_azu'),
        'urdf',
        '6dof.urdf.xacro'
    ])

    robot_description = ParameterValue(
        Command([
            FindExecutable(name='xacro'),
            ' ',
            xacro_file
        ]),
        value_type=str
    )

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='arm',
        name='robot_state_publisher',
        output='screen',
        parameters=[
            {
                'robot_description': robot_description,
                'use_sim_time': False,
            }
        ]
    )

    arm_motor_node = Node(
        package='my_azu',
        executable='arm_motor_rviz_node',
        name='arm_motor_rviz_node',
        output='screen',
        parameters=[
            {
                'port': port,
                'baudrate': 115200,
                'motor_id': motor_id,
                'joint_name': joint_name,

                'j': 10,
                'a': 50,
                'v': 500,

                'current_delta': 2000.0,
                'move_timeout': 10.0,

                'rviz_direction': rviz_direction,
                'rviz_offset_deg': 0.0,
                'disable_on_exit': False,
            }
        ]
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2_arm_motor',
        output='screen',
        condition=IfCondition(use_rviz)
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('joint_name', default_value='Joint_3'),
        DeclareLaunchArgument('port', default_value='auto'),
        DeclareLaunchArgument('motor_id', default_value='2'),
        DeclareLaunchArgument('rviz_direction', default_value='1.0'),

        robot_state_publisher_node,
        arm_motor_node,
        rviz_node,
    ])