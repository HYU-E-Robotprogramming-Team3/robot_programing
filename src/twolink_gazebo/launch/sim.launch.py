"""로봇과 카메라 없이 추종 로직을 확인하는 시뮬레이션 launch.

sim_robot이 로봇과 serial_node를, sim_marker가 카메라와 인식 노드를 대신한다.
추종 노드(tracking_node)와 시각화(Gazebo, RViz)는 실제 로봇을 쓸 때와 같은 것을 실행한다.
"""
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# 추종 노드에 넘길 수 있는 설정값. 인자를 주지 않으면 tracker.py의 기본값을 쓴다.
TRACKER_ARGUMENTS = ('facing_weight', 'centerline_tolerance', 'distance_tolerance',
                     'gain', 'max_joint_vel', 'max_lead', 'lag_time', 'state_delay')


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
    # 시뮬레이션의 des_value가 같은 네트워크의 실제 로봇에 전달되지 않도록 전용 도메인을 쓴다.
    domain_id_arg = DeclareLaunchArgument(
        'domain_id', default_value='99',
        description='ROS_DOMAIN_ID used only by the simulation')
    tracker_args = [
        DeclareLaunchArgument(
            name, default_value='',
            description=f'Tracker setting {name} (empty: use the tracker default)')
        for name in TRACKER_ARGUMENTS]

    # 마커 판은 sim_marker가 직접 옮기므로 aruco_display는 실행하지 않는다.
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('twolink_gazebo'),
                                  'launch', 'gazebo.launch.py'])
        ]),
        launch_arguments={'use_aruco_display': 'false'}.items()
    )

    sim_robot_node = Node(
        package='twolink_gazebo',
        executable='sim_robot.py',
        output='screen'
    )

    sim_marker_node = Node(
        package='twolink_gazebo',
        executable='sim_marker.py',
        output='screen'
    )

    return LaunchDescription([
        domain_id_arg,
        *tracker_args,
        SetEnvironmentVariable('ROS_DOMAIN_ID', LaunchConfiguration('domain_id')),
        gazebo_launch,
        sim_robot_node,
        sim_marker_node,
        OpaqueFunction(function=launch_tracking_node)
    ])
