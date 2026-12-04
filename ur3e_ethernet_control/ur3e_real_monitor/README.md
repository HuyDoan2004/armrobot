# UR CB3 live RViz monitor (ROS 2 Humble)

**Read-only.** No URScript, Dashboard commands, joint controllers, Gazebo or MoveIt startup. Reuses `~/ur3e_ws/src/ur3e_description/urdf/ur3e.urdf.xacro` unchanged and `/ur3/real_joint_states` from your existing RTDE bridge.

## Install

Stop any existing MoveIt/RViz/Gazebo launch before starting this separate visualization mode, to avoid duplicate TF/robot descriptions. Do NOT stop your RTDE bridge.

```bash
cd ~/ur3e_ws/src/ur3e_ethernet_control
mkdir -p real_monitor
unzip -o ~/Downloads/ur3e_real_monitor.zip -d real_monitor
python3 -m py_compile real_monitor/*.py
```

No colcon rebuild needed. The launch can be invoked by its file path.

## Run

Terminal 1 (RTDE bridge; keep running):

```bash
source ~/ur3e_ws/install/setup.bash
python3 ~/ur3e_ws/src/ur3e_ethernet_control/ur_cb3_joint_bridge.py --ip 192.168.50.10 --hz 25
```

Terminal 2 (visualization):

```bash
source ~/ur3e_ws/install/setup.bash
ros2 launch ~/ur3e_ws/src/ur3e_ethernet_control/real_monitor/real_robot_monitor.launch.py
```

The launch expands your existing xacro, uses its root link as RViz Fixed Frame, automatically chooses a TCP link by preference (`tool0`, `tcp`, `tcp_link`, `ee_link`, `flange`, `wrist_3_link`), and opens RViz with RobotModel + TCP Trail.

If you want a different tool link, override it:

```bash
ros2 launch ~/ur3e_ws/src/ur3e_ethernet_control/real_monitor/real_robot_monitor.launch.py tcp_frame:=tool0
```

## Quick checks (Terminal 3)

```bash
source ~/ur3e_ws/install/setup.bash
ros2 topic hz /ur3/real_joint_states
ros2 node list | grep ur3e_real
ros2 topic echo /ur3/real_tcp_path --once
```

The trail starts when the TCP moves at least 2 mm; there will be no Path topic message until the first valid transform is received. Jog small increments while observing the real robot and RViz. RViz is visualization only, not collision prevention.

If RViz is blank, check fixed frame and RobotModel Description Topic `/robot_description` and the launch terminal for xacro errors. Robot geometry appears only if its meshes resolve. The robot state publisher must have the expected six joint names (`shoulder_pan_joint`, `shoulder_lift_joint`, `elbow_joint`, `wrist_1_joint`, `wrist_2_joint`, `wrist_3_joint`).

Note: RTDE positions are radians. J6 may contain multiple revolutions; the monitor does not modify or normalize the encoder readings. If GUI and bridge disagree significantly, correct the RTDE bridge before trusting the display.

## Gazebo live mirroring (additional component)

The additional `real_to_gazebo.py` drives the **existing Gazebo joint_trajectory_controller only**, using positions from `/ur3/real_joint_states`. It never sends commands to the physical CB3. Do NOT run simulated Pick & Place or MoveIt Execute at the same time: these would compete for the same simulated controller.

1. Start the **existing working Gazebo simulation** with its `joint_trajectory_controller`. Do not launch the RViz-only monitor simultaneously if it duplicates robot_state_publisher/TF. Run GUI v9 and `ur_cb3_joint_bridge.py` as usual.
2. Confirm the actual Gazebo controller name and topic:

```bash
source ~/ur3e_ws/install/setup.bash
ros2 control list_controllers
ros2 topic list -t | grep joint_trajectory
ros2 topic info /joint_trajectory_controller/joint_trajectory -v
```

3. With the simulated controller active and without another trajectory sender, run:

```bash
python3 ~/ur3e_ws/src/ur3e_ethernet_control/real_monitor/real_to_gazebo.py
```

If the existing controller name is different, supply e.g. `--controller-topic /arm_controller/joint_trajectory`. In Gazebo, ensure the six joint names are `shoulder_pan_joint`, `shoulder_lift_joint`, `elbow_joint`, `wrist_1_joint`, `wrist_2_joint`, `wrist_3_joint`. If the controller uses other names or a non-trajectory interface, this component **will not work without an adapter for that interface**.

The bridge streams current REAL positions as short Gazebo trajectories (default 10 Hz, 0.15s per command). This is **approximate following**, not zero-latency encoder synchronization. J6 can report +3632° on CB3; for Gazebo copy only, its orientation is wrapped to [-180°,180°) to avoid commanding many revolutions. Real RTDE values are unchanged. Do not use `--no-wrap-j6` unless your Gazebo model/controller handles continuous multi-turn motion. No Gazebo collision checks are provided.

If Gazebo runs with `use_sim_time` and is paused, its trajectory controller will not advance. If Gazebo model does not move, inspect controller status/topic type and confirm the node prints no 'No Gazebo trajectory controller subscriber' warnings.

For following both RViz and Gazebo **at the same time**, use the Gazebo simulation's normal robot_state_publisher/TF and RViz configuration; do not launch a second publisher with overlapping TF. The read-only TCP trail node may be run separately if TF fixed frame and tip frame match.
