"""Start everything at once: RealSense driver, Gazebo/RViz, marker detection,
tracking, serial link to the robot and the 3DGS viewer (object_gs_ubuntu/run_ros.sh).

  ros2 launch twolink_gazebo all.launch.py
  ros2 launch twolink_gazebo all.launch.py use_serial:=false use_3dgs:=false
  ros2 launch twolink_gazebo all.launch.py scan_first:=false     # no initial 360 deg scan
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def default_object_gs_dir():
    # With `colcon build --symlink-install` this file is a symlink into the source tree,
    # so the repo root is two levels above the real file.
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    return os.path.join(repo, 'object_gs_ubuntu')


def generate_launch_description():
    use_gazebo = LaunchConfiguration('use_gazebo')
    use_serial = LaunchConfiguration('use_serial')
    use_3dgs = LaunchConfiguration('use_3dgs')
    object_gs_dir = LaunchConfiguration('object_gs_dir')
    scan_first = LaunchConfiguration('scan_first')

    args = [
        DeclareLaunchArgument('use_gazebo', default_value='true', choices=['true', 'false'],
                              description='Start Gazebo (RViz always starts)'),
        DeclareLaunchArgument('use_serial', default_value='true', choices=['true', 'false'],
                              description='Start serial_node (needs the real robot board)'),
        DeclareLaunchArgument('use_3dgs', default_value='true', choices=['true', 'false'],
                              description='Start the 3DGS viewer (object_gs_ubuntu/run_ros.sh)'),
        DeclareLaunchArgument('object_gs_dir', default_value=default_object_gs_dir(),
                              description='Path to object_gs_ubuntu'),
        DeclareLaunchArgument('scan_first', default_value='true', choices=['true', 'false'],
                              description='At start: straighten joint2, turn joint1 once, return to the '
                                          'initial arm shape, then track the marker'),
        DeclareLaunchArgument('scan_delay', default_value='20.0',
                              description='Seconds before the scan starts (time for 3DGS to load)'),
        DeclareLaunchArgument('scan_speed', default_value='0.15',
                              description='Joint1 speed during the scan [rad/s]'),
    ]

    # 1. Camera: the only process that opens the RealSense. Depth aligned to color for 3DGS.
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py'])),
        launch_arguments={
            'align_depth.enable': 'true',
            'rgb_camera.color_profile': '640x480x30',
            'depth_module.depth_profile': '640x480x30',
        }.items(),
    )

    # 2. Visualization: Gazebo + RViz
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('twolink_gazebo'), 'launch', 'gazebo.launch.py'])),
        launch_arguments={'use_gazebo': use_gazebo}.items(),
    )

    # 3-5. Detection -> tracking -> robot
    detection = Node(package='marker_detection', executable='detection_realsense', output='screen')
    tracking = Node(package='twolink_kinematics', executable='tracking_node', output='screen')
    serial = Node(package='twolink_control', executable='serial_node', output='screen',
                  condition=IfCondition(use_serial))
    # One full turn at start for the 3DGS map; tracking_node waits while scan_active is true.
    scan = Node(package='twolink_kinematics', executable='scan_node', output='screen',
                parameters=[{'start_delay': ParameterValue(LaunchConfiguration('scan_delay'), value_type=float),
                             'sweep_speed': ParameterValue(LaunchConfiguration('scan_speed'), value_type=float)}],
                condition=IfCondition(scan_first))

    # 6. 3DGS (not a ROS package; runs in its own venv). Delayed so the camera is up first.
    gs = TimerAction(period=5.0, actions=[ExecuteProcess(
        cmd=['bash', PathJoinSubstitution([object_gs_dir, 'run_ros.sh'])],
        cwd=object_gs_dir,
        output='screen',
        condition=IfCondition(use_3dgs),
    )])

    return LaunchDescription(args + [camera, gazebo, detection, tracking, serial, scan, gs])
