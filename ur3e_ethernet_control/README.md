# UR3e Ethernet — Phase 1

No modifications to existing `ur3e_motion.py` or `ur3e_pick_place.py`.

## Dependencies
Python 3 standard library only. Works separately from ROS 2 Humble.

## Install
Copy entire directory to `~/ur3e_ws/src/ur3e_ethernet_control/` (not yet a colcon package).

## Run

```bash
cd ~/ur3e_ws/src/ur3e_ethernet_control
python3 ur3e_ethernet.py --ip ROBOT_IP --probe
python3 ur3e_ethernet.py --ip ROBOT_IP --read --count 100 --hz 25
python3 ur3e_ethernet.py --ip ROBOT_IP --read --count 500 --hz 25 --csv ~/ur3e_ws/logs/ethernet/rtde.csv
python3 ur3e_urscript.py --joints-deg 0 -90 25 -90 20 0
```

The first command tests ports. The second and third negotiate the official RTDE v2 protocol and request **output-only** variables. The final command only prints a URScript example locally. **No motion commands are transmitted in Phase 1.**

## Scope
- 29999: Dashboard TCP reachable?
- 30001, 30002: URScript TCP reachable?
- 30004: RTDE v2 binary read-only protocol
- 11 outputs: timestamp, actual_q, actual_qd, target_q, target_qd, actual_TCP_pose, actual_TCP_speed, speed_scaling, robot_mode, safety_status, runtime_state.
- CSV: joint vectors are stored in rad/rad/s, TCP coordinates in m and TCP orientation in axis-angle rad (as received); velocity fields in SI units.

If RTDE v2 is unsupported, the client fails closed; do not bypass. If requested fields are unavailable in controller firmware, the client fails closed with a descriptive message. Controller may skip packets during load; RTDE is not a guaranteed hard-real-time transport. RTDE read-only output streams don't require motion privileges, but connecting to a real robot must be authorized by its operator.

Gazebo's `gz_ros2_control` controller **does not expose UR RTDE on port 30004**. Test Ethernet protocol against real UR3e controller or URSim, not the current bare Gazebo simulator.

Official docs:
- https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/rtde-guide.html
- https://docs.universal-robots.com/tutorials/urscript-tutorials/socket-communication.html
