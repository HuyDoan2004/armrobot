#!/usr/bin/env bash
# Single entrypoint for existing UR CB3 GUI + RTDE + Gazebo/RViz monitor.
set -Eeuo pipefail
WS="${UR3E_WS:-$HOME/ur3e_ws}"
if [[ ! -f "$WS/install/setup.bash" ]]; then
  echo "ERROR: Missing ROS workspace setup: $WS/install/setup.bash" >&2
  exit 1
fi
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1090
source "$WS/install/setup.bash"
export UR3E_WS="$WS"
# Gazebo's model://ur3e_gripper_description/... URLs need the package's parent share directory.
GRIPPER_PREFIX="$(ros2 pkg prefix ur3e_gripper_description)" || {
  echo 'ERROR: ur3e_gripper_description not found in ROS environment' >&2; exit 1;
}
export GZ_SIM_RESOURCE_PATH="$GRIPPER_PREFIX/share${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/real_sync_manager.py" "$@"
