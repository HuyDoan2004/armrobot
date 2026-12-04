from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    xacro = PathJoinSubstitution([FindPackageShare('ur3e_description'), 'urdf', 'ur3e.urdf.xacro'])
    desc = ParameterValue(Command([FindExecutable(name='xacro'), ' ', xacro, ' sim_mode:=view']), value_type=str)
    rviz_cfg = PathJoinSubstitution([FindPackageShare('ur_description'), 'rviz', 'view_robot.rviz'])
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': desc}], output='screen'),
        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui', output='screen'),
        Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_cfg], output='screen'),
    ])
