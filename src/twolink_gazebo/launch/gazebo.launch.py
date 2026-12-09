import os
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PythonExpression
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

    # 시뮬레이션(sim.launch.py)에서는 마커 판을 sim_marker가 옮기므로 false로 둔다.
    use_aruco_display_arg = DeclareLaunchArgument(
        'use_aruco_display',
        default_value='true',
        description='Move the Gazebo ArUco plate to the detected marker position'
    )
    use_aruco_display = LaunchConfiguration('use_aruco_display')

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

    # 카메라(D435) 모양은 realsense2_description 패키지의 메시를 쓴다.
    # 패키지가 없는 PC에서는 로봇 모델이 같은 크기의 상자로 카메라를 그린다.
    try:
        d435_mesh = os.path.join(
            get_package_share_directory('realsense2_description'), 'meshes', 'd435.dae')
    except PackageNotFoundError:
        d435_mesh = ''

    # Robot description
    robot_description = ParameterValue(Command([
        FindExecutable(name='xacro'), ' ',
        PathJoinSubstitution([
            FindPackageShare('twolink_gazebo'), 'urdf', 'twolinkbot.urdf.xacro'
        ]),
        ' d435_mesh:=', d435_mesh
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
                   '-entity', 'twolinkbotO',
                    '-x', '0.4',
                    '-y', '0.05',
                    '-z', '1.015'],
        output='screen',
        condition=IfCondition(use_gazebo)  # Execute only if use_gazebo is true
    )

    # 인식한 마커의 위치로 Gazebo의 ArUco 텍스처 판을 옮긴다.
    aruco_display_node = Node(
        package='twolink_gazebo',
        executable='aruco_display.py',
        parameters=[{'robot_base': 'twolinkbotO::base_link'}],
        condition=IfCondition(PythonExpression([
            "'", use_gazebo, "'.lower() in ('true', '1') and '",
            use_aruco_display, "'.lower() in ('true', '1')"]))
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

    # robot_state의 관절각을 Gazebo 컨트롤러와 RViz(joint_states)로 전달한다.
    # 이 노드는 100 Hz로 INFO 로그를 남기므로 경고 이상만 출력한다.
    joint_publisher_node = Node(
        package='twolink_gazebo',
        executable='joint_publisher.py',
        ros_arguments=['--log-level', 'warn'],
        output='screen'
    )

    # Return the LaunchDescription
    return LaunchDescription([
        use_gazebo_arg,
        use_aruco_display_arg,
        gazebo_launch,
        robot_state_publisher_node,
        robot_spawn_node,
        aruco_display_node,
        load_joint_trajectory_controller,
        rviz_node,
        marker_display_node,
        joint_publisher_node
    ])
