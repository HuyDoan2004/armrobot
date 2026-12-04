from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare



# UR3E_GRIPPER_RESOURCE_PATH
# Make the gripper STL discoverable by Ignition/Gazebo.
import os as _ur3e_os
from pathlib import Path as _ur3e_Path
from ament_index_python.packages import (
    get_package_share_directory as _ur3e_get_share,
)

_ur3e_gripper_share = _ur3e_Path(
    _ur3e_get_share("ur3e_gripper_description")
)

_ur3e_resource_dirs = [
    str(_ur3e_Path.home() / "ur3e_ws" / "src"),
    str(_ur3e_gripper_share.parent),
]

for _ur3e_env_name in (
    "IGN_GAZEBO_RESOURCE_PATH",
    "GZ_SIM_RESOURCE_PATH",
):
    _ur3e_existing = _ur3e_os.environ.get(
        _ur3e_env_name, ""
    )

    _ur3e_paths = [
        path for path in _ur3e_resource_dirs
        if _ur3e_os.path.isdir(path)
    ]

    if _ur3e_existing:
        _ur3e_paths.append(_ur3e_existing)

    _ur3e_os.environ[_ur3e_env_name] = (
        _ur3e_os.pathsep.join(_ur3e_paths)
    )

# END UR3E_GRIPPER_RESOURCE_PATH


def generate_launch_description():
    target = PathJoinSubstitution([FindPackageShare('ur3e_gazebo'), 'launch', 'simulation.launch.py'])
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('mode', default_value='gz'),
        DeclareLaunchArgument('rviz', default_value='true'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(target), launch_arguments={
            'gui': LaunchConfiguration('gui'),
            'mode': LaunchConfiguration('mode'),
            'rviz': LaunchConfiguration('rviz'),
        }.items()),
    ])
