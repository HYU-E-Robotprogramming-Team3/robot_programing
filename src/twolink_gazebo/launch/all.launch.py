"""카메라, 마커 인식, 추종, 로봇 시리얼 연결, Gazebo와 RViz를 한 번에 실행한다.

  ros2 launch twolink_gazebo all.launch.py
  ros2 launch twolink_gazebo all.launch.py use_serial:=false
  ros2 launch twolink_gazebo all.launch.py max_joint_vel:=3.3
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


# 추종 노드에 넘길 수 있는 설정값과 기본값. 빈 값이면 tracker.py의 기본값을 쓴다.
# 실제 로봇에서 측정해 정한 값이다 (2026-12-09): 명령이 앞설 수 있는 한계와 관절 속도를 올리고,
# robot_state가 영상보다 0.03초 먼저 도착하는 것과 명령이 0.10초 뒤부터 반영되는 것을 보정한다.
# state_delay와 response_dead_time은 serial_node가 상태를 받은 즉시 발행할 때의 값이다.
TRACKER_ARGUMENTS = {
    'gain': '',
    'max_joint_vel': '4.0',
    'max_lead': '1.2',
    'lag_time': '',
    'state_delay': '-0.03',
    'response_dead_time': '0.10',
}


def launch_tracking_node(context):
    parameters = {}
    for name in TRACKER_ARGUMENTS:
        value = LaunchConfiguration(name).perform(context)
        if value:
            parameters[name] = float(value)
    return [Node(
        package='twolink_kinematics',
        executable='tracking_node',
        parameters=[parameters] if parameters else [],
        output='screen'
    )]


def generate_launch_description():
    use_gazebo = LaunchConfiguration('use_gazebo')
    use_serial = LaunchConfiguration('use_serial')

    args = [
        DeclareLaunchArgument('use_gazebo', default_value='true', choices=['true', 'false'],
                              description='Start Gazebo (RViz always starts)'),
        DeclareLaunchArgument('use_serial', default_value='true', choices=['true', 'false'],
                              description='Start serial_node (needs the real robot board)'),
        DeclareLaunchArgument('target_id', default_value='0',
                              description='ArUco marker id to follow (-1: the largest marker in view)'),
        *[DeclareLaunchArgument(
            name, default_value=default,
            description=f'Tracker setting {name} (empty: use the tracker default)')
          for name, default in TRACKER_ARGUMENTS.items()],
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
    #    정한 번호의 마커만 따라간다. 다른 마커나 배경의 무늬를 잘못 인식한 것을 따라가지 않게 하기 위해서다.
    detection = Node(package='marker_detection', executable='detection_realsense', output='screen',
                     parameters=[{'target_id': ParameterValue(LaunchConfiguration('target_id'),
                                                              value_type=int)}])
    tracking = OpaqueFunction(function=launch_tracking_node)
    serial = Node(package='twolink_control', executable='serial_node', output='screen',
                  condition=IfCondition(use_serial))

    return LaunchDescription(args + [camera, gazebo, detection, tracking, serial])
