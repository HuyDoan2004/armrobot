"""MoveIt 2 configuration for the established UR3e simulation and RTDE mirror.

Default preserves simulation behavior. real_sync uses planning_only:=true to
prevent MoveIt action execution from competing with RTDE -> Gazebo mirror.
"""
from pathlib import Path
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _setup(context, *args, **kwargs):
    pkg = Path(get_package_share_directory("ur3e_moveit_config"))
    desc = Path(get_package_share_directory("ur3e_description")) / "urdf" / "ur3e.urdf.xacro"
    ur_rviz = pkg / "config" / "ur3e_live_collision.rviz"
    urdf = {"robot_description": ParameterValue(
        Command([FindExecutable(name="xacro"), " ", str(desc),
                 " ur_type:=ur3 sim_mode:=view with_gripper:=true"]), value_type=str)}
    srdf = {"robot_description_semantic": (pkg / "config" / "ur3e_workcell.srdf").read_text()}
    kinematics = {"robot_description_kinematics": _load_yaml(pkg / "config" / "kinematics.yaml")}
    limits = {"robot_description_planning": _load_yaml(pkg / "config" / "joint_limits.yaml")}
    ompl_params = _load_yaml(pkg / "config" / "ompl_planning.yaml")
    ompl = {"planning_plugin": "ompl_interface/OMPLPlanner",
            "request_adapters": (
                "default_planner_request_adapters/AddTimeOptimalParameterization "
                "default_planner_request_adapters/FixWorkspaceBounds "
                "default_planner_request_adapters/FixStartStateBounds "
                "default_planner_request_adapters/FixStartStateCollision "
                "default_planner_request_adapters/FixStartStatePathConstraints"),
            "start_state_max_bounds_error": 0.1, **ompl_params}
    planning = {"planning_pipelines": ["ompl"], "default_planning_pipeline": "ompl", "ompl": ompl}
    plan_only = LaunchConfiguration('planning_only').perform(context).lower() in ('true', '1', 'yes')
    execution = {
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_simple_controller_manager": _load_yaml(pkg / "config" / "controllers.yaml"),
        "moveit_manage_controllers": False,
        "allow_trajectory_execution": not plan_only,
        "trajectory_execution.allowed_execution_duration_scaling": 1.5,
        "trajectory_execution.allowed_goal_duration_margin": 1.0,
        "trajectory_execution.allowed_start_tolerance": 0.05,
        "trajectory_execution.execution_duration_monitoring": True,
    }
    scene = {"publish_planning_scene": True,
             "publish_geometry_updates": True, "publish_state_updates": True,
             "publish_transforms_updates": True,
             "publish_robot_description_semantic": True}
    config = [urdf, srdf, kinematics, limits, planning]
    # Gazebo shadow has sim-time joint states (driven by RTDE mirror).
    # Keep same clock domain as robot_state_publisher and Gazebo controller.
    clock = {"use_sim_time": True}
    move_group = Node(
        package="moveit_ros_move_group", executable="move_group",
        name="move_group", output="screen",
        parameters=config + [execution, scene, clock],
    )
    rviz = Node(
        package="rviz2", executable="rviz2", name="rviz2_moveit", output="screen",
        arguments=["-d", str(ur_rviz)], parameters=config + [clock],
        condition=IfCondition(LaunchConfiguration("launch_rviz")),
    )
    collision_monitor = Node(
        package="ur3e_moveit_config", executable="ur3e_collision_monitor.py",
        name="ur3e_collision_monitor", output="screen",
        parameters=[{"use_sim_time": True, "rate_hz": 5.0}],
        condition=IfCondition(LaunchConfiguration("launch_rviz")),
    )
    return [move_group, rviz, collision_monitor]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("launch_rviz", default_value="true"),
        DeclareLaunchArgument("planning_only", default_value="false"),
        OpaqueFunction(function=_setup),
    ])
