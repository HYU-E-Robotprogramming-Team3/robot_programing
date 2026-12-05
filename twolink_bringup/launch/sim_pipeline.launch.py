"""카메라와 로봇 없이 전체 흐름을 한 PC에서 시험하는 launch.

가짜 마커 -> 추종 노드 -> 가짜 로봇 -> 시각화용 joint_publisher 순서로 값이 흐른다.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_joint_publisher = LaunchConfiguration('use_joint_publisher')

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_joint_publisher', default_value='true',
            description='Run twolink_gazebo joint_publisher.py to feed joint_states'),

        # /aruco/marker 발행: 카메라와 인식 노드를 대신한다.
        Node(package='twolink_bringup', executable='fake_marker', output='screen'),

        # /aruco/marker와 robot_state를 받아 des_value를 발행한다.
        Node(package='twolink_kinematics', executable='tracking_node', output='screen'),

        # des_value를 받아 robot_state를 발행한다: 로봇과 serial_node를 대신한다.
        Node(package='twolink_bringup', executable='fake_robot', output='screen'),

        # 제공된 시각화 노드 (robot_state 구독). 매 주기 로그를 남기므로 경고 이상만 보이게 한다.
        Node(package='twolink_gazebo', executable='joint_publisher.py', output='screen',
             arguments=['--ros-args', '--log-level', 'warn'],
             condition=IfCondition(use_joint_publisher)),
    ])
