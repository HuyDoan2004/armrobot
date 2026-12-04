# UR CB3 — one-command real robot visualization

For the existing, working Jetson ROS 2 Humble workspace `~/ur3e_ws`.

Starts these **existing** components: `ur_cb3_control_gui.py` (GUI v9), `ur_cb3_joint_bridge.py` (RTDE), `ros2 launch ur3e_gazebo simulation.launch.py` (Gazebo + its existing RViz), and `ur3e_real_monitor/real_to_gazebo.py` (Gazebo follows real joints). It does not edit URDF, Gazebo configs, joint limits, or GUI. It doesn't issue physical robot motion commands. Power On and Brake Release are still manual in GUI.

The wrapper sets the working `GZ_SIM_RESOURCE_PATH` for `gripper_static.stl` automatically. It waits until the Gazebo `joint_trajectory_controller` is active before starting the mirror, to avoid startup races. It does **not** launch `real_robot_monitor.launch.py` in parallel (that would duplicate TF). It relies on the existing Gazebo launch starting RViz, as observed in your setup.

## Install

Extract this zip's two files to your existing project folder, e.g.:

```bash
mkdir -p ~/ur3e_ws/src/ur3e_ethernet_control/ur3e_one_command
unzip -o ~/Downloads/ur3e_one_command.zip -d ~/ur3e_ws/src/ur3e_ethernet_control/ur3e_one_command
chmod +x ~/ur3e_ws/src/ur3e_ethernet_control/ur3e_one_command/start_real_sync.sh
```

Close any old GUI, RTDE Bridge, Gazebo, RViz, and mirror sessions first. Launch once in the Jetson desktop terminal:

```bash
~/ur3e_ws/src/ur3e_ethernet_control/ur3e_one_command/start_real_sync.sh
```

Keep the terminal open. `Ctrl+C` stops processes started by this wrapper. It does not power off the real robot. For diagnostics:

```bash
tail -n 80 ~/ur3e_ws/log/real_sync/gazebo.log
tail -n 80 ~/ur3e_ws/log/real_sync/mirror.log
```

Gazebo and RViz use Gazebo's simulation joint states and robot state publisher; `/ur3/real_joint_states` is copied to the Gazebo controller. The TCP trail visualization from the separate RViz-only launch is **not** auto-launched in this mode; it can be added later without duplicate TF.

Important: Do not run MoveIt Execute or simulated Pick & Place while the real->Gazebo mirror is active; they would compete for the same simulator controller. No additional collision protection is added. If Gazebo's simulation launch no longer opens RViz in future, this wrapper will not start a standalone RViz automatically.
