import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch.conditions import IfCondition
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch_ros.substitutions import FindPackageShare
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution

def generate_launch_description():
    # Declare launch argument for use_gazebo
    use_gazebo_arg = DeclareLaunchArgument(
        'use_gazebo',
        default_value='true',
        description='Flag to enable or disable Gazebo'
    )
    
    use_gazebo = LaunchConfiguration('use_gazebo')
    show_rotation_ranges = LaunchConfiguration('show_rotation_ranges')
    robot_name = 'twolinkbotO'

    # Gazebo world configuration
    world_file_name = 'table_world.world'
    world_path = PathJoinSubstitution([
        FindPackageShare('twolink_gazebo'),
        'worlds',
        world_file_name
    ])

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([FindPackageShare('gazebo_ros'),
                                  'launch', 'gazebo.launch.py'])
        ]),
        launch_arguments={'world': world_path}.items(),
        condition=IfCondition(use_gazebo)  # Execute only if use_gazebo is true
    )

    # Robot description
    robot_description = ParameterValue(Command([
        FindExecutable(name='xacro'), ' ',
        PathJoinSubstitution([
            FindPackageShare('twolink_gazebo'), 'urdf', 'twolinkbot.urdf.xacro'
        ]),
        ' show_rotation_ranges:=', show_rotation_ranges,
    ]), value_type=str)

    # Nodes
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}],
        output='screen',
    )

    robot_spawn_node = Node(
        package='gazebo_ros', 
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description',
                   '-entity', robot_name,
                    '-x', '0.4',
                    '-y', '0.05',
                    '-z', '1.015'],
        output='screen',
        condition=IfCondition(use_gazebo)  # Execute only if use_gazebo is true
    )

    aruco_display = Node(
        package='twolink_gazebo',
        executable='aruco_display.py',
        parameters=[{'robot_base': f'{robot_name}::base_link'}],
        condition=IfCondition(use_gazebo),
    )

    load_joint_trajectory_controller = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active',
             'joint_trajectory_controller'],
        output='screen',
        condition=IfCondition(use_gazebo)  # Execute only if use_gazebo is true
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare('twolink_gazebo'), 'config', 'rviz.rviz'])],
        output='screen'
    )

    # /aruco/marker와 robot_state를 받아 RViz에 마커와 카메라 위치를 표시한다.
    marker_display_node = Node(
        package='twolink_gazebo',
        executable='marker_display.py',
        output='screen'
    )

    # Return the LaunchDescription
    return LaunchDescription([
        use_gazebo_arg,
        DeclareLaunchArgument(
            'show_rotation_ranges', default_value='false', choices=['true', 'false'],
            description='Display the robot rotation range guides'
        ),
        gazebo_launch,
        robot_state_publisher_node,
        robot_spawn_node,
        aruco_display,
        load_joint_trajectory_controller,
        rviz_node,
        marker_display_node
    ])
