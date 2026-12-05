"""로봇과 카메라 없이 추종 로직을 확인하는 시뮬레이션 launch.

sim_robot이 로봇과 serial_node를, sim_marker가 카메라와 인식 노드를 대신한다.
추종 노드(tracking_node)와 시각화(Gazebo, RViz)는 실제 로봇을 쓸 때와 같은 것을 실행한다.
"""
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # 시뮬레이션의 des_value가 같은 네트워크의 실제 로봇에 전달되지 않도록 전용 도메인을 쓴다.
    domain_id_arg = DeclareLaunchArgument(
        'domain_id', default_value='99',
        description='ROS_DOMAIN_ID used only by the simulation')
    # 기본값은 tracker.py의 TrackerConfig.facing_weight와 같게 둔다.
    facing_weight_arg = DeclareLaunchArgument(
        'facing_weight', default_value='4.0',
        description='Weight of the marker facing error in the tracker cost')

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

    tracking_node = Node(
        package='twolink_kinematics',
        executable='tracking_node',
        parameters=[{'facing_weight': ParameterValue(
            LaunchConfiguration('facing_weight'), value_type=float)}],
        output='screen'
    )

    return LaunchDescription([
        domain_id_arg,
        facing_weight_arg,
        SetEnvironmentVariable('ROS_DOMAIN_ID', LaunchConfiguration('domain_id')),
        gazebo_launch,
        sim_robot_node,
        sim_marker_node,
        tracking_node
    ])
