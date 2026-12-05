#!/usr/bin/env bash
# Real-time 3DGS + ArUco marker from ROS 2 camera topics, so the RealSense can be shared
# with marker_detection / the robot. Start the camera driver first:
#   ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true \
#     rgb_camera.color_profile:=640x480x30 depth_module.depth_profile:=640x480x30
# Extra args go to main.py.
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || PY=../.venv/bin/python
[ -x "$PY" ] || { echo "No virtualenv found. Run: bash setup_ubuntu.sh"; exit 1; }
if [ -z "$ROS_DISTRO" ]; then
  [ -f /opt/ros/humble/setup.bash ] || { echo "ROS 2 Humble not found"; exit 1; }
  source /opt/ros/humble/setup.bash
fi
# workspace packages (twolink_msgs for robot_state, twolink_kinematics for the arm geometry)
[ -f ../install/setup.bash ] && source ../install/setup.bash
# rclpy is built for the system Python; the venv must use the same version (3.10 on 22.04)
"$PY" -c "import rclpy" 2>/dev/null || { echo "rclpy import failed: create .venv with the system python3 (3.10)"; exit 1; }
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
exec "$PY" main.py --source ros "$@"
