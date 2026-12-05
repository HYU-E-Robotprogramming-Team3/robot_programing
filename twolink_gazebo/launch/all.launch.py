"""카메라, 마커 인식, 추종, 로봇 시리얼 연결, Gazebo와 RViz를 한 번에 실행한다.

  ros2 launch twolink_gazebo all.launch.py
  ros2 launch twolink_gazebo all.launch.py use_serial:=false
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_gazebo = LaunchConfiguration('use_gazebo')
    use_serial = LaunchConfiguration('use_serial')

    args = [
        DeclareLaunchArgument('use_gazebo', default_value='true', choices=['true', 'false'],
                              description='Start Gazebo (RViz always starts)'),
        DeclareLaunchArgument('use_serial', default_value='true', choices=['true', 'false'],
                              description='Start serial_node (needs the real robot board)'),
    ]

    # 1. 카메라: 마커 거리는 마커 크기로 추정하므로 깊이 영상은 켜지 않는다.
    #    16:9 해상도를 써야 카메라의 원래 화각(약 69도)이 유지된다.
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('realsense2_camera'), 'launch', 'rs_launch.py'])),
        launch_arguments={
            'rgb_camera.color_profile': '960x540x60',
            'enable_depth': 'false',
        }.items(),
    )

    # 2. 시각화: Gazebo, RViz, marker_display, joint_publisher
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('twolink_gazebo'), 'launch', 'gazebo.launch.py'])),
        launch_arguments={'use_gazebo': use_gazebo}.items(),
    )

    # 3. 인식 -> 기구학·제어 -> 메인(로봇)
    detection = Node(package='marker_detection', executable='detection_realsense', output='screen')
    tracking = Node(package='twolink_kinematics', executable='tracking_node', output='screen')
    serial = Node(package='twolink_control', executable='serial_node', output='screen',
                  condition=IfCondition(use_serial))

    return LaunchDescription(args + [camera, gazebo, detection, tracking, serial])
