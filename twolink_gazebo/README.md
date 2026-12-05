-필수 패키지 설치

sudo apt update && sudo apt install -y \
  ros-humble-gazebo-ros2-control \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-ros2-controllers \
  ros-humble-joint-trajectory-controller \
  ros-humble-ros2controlcli

-실행

터미널1: ros2 launch twolink_gazebo gazebo.launch.py

터미널2: ros2 run twolink_gazebo joint_publisher.py

터미널3: ros2 run twolink_control serial_node

-테스트

터미널3: ros2 run twolink_gazebo dummy_data_publisher.py 

-시뮬레이션 (로봇과 카메라 없이 추종 로직 확인)

터미널1: ros2 launch twolink_gazebo sim.launch.py

"marker control" 창에서 마우스로 끌면 마커 이동, q / e 키로 마커 회전

시뮬레이션은 ROS_DOMAIN_ID=99에서 실행 (실제 로봇에 명령이 전달되지 않게 분리)
