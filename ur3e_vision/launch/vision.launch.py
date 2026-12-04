from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    share = get_package_share_directory('ur3e_vision')
    return LaunchDescription([
        Node(
            package='ur3e_vision',
            executable='detector',
            output='screen',
            emulate_tty=True,
            parameters=[os.path.join(share, 'config', 'vision.yaml')],
        ),
    ])

