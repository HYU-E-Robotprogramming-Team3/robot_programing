# robot_programing

twolink 로봇과 카메라로 ArUco 마커를 따라가는 ROS 2 Humble 비주얼 서보잉 프로젝트입니다.
목표 동작은 마커와 평행하게 정렬하고, 마커를 영상 중앙에 두고, 일정한 거리를 유지하는 것입니다.

## 구조

데이터는 한 방향으로 흐릅니다. 노드는 역할별로 나뉘어 있고, 역할 사이의 경계마다 메시지가 하나씩 정해져 있습니다.

```
카메라 ─→ [인식] ─(경계 1)─→ [기구학·제어] ─(경계 2)─→ [메인] ─→ 로봇
                                                        │
              [시각화] ←────────(경계 3)────────────────┘
```

| 역할 | 패키지 | 하는 일 |
|---|---|---|
| 인식 | `marker_detection` | 카메라 영상에서 마커를 찾아 자세를 계산합니다. |
| 기구학·제어 | `twolink_kinematics` | 마커 자세로 관절 목표를 계산합니다. |
| 메인 | `twolink_control` | 관절 목표를 로봇에 보내고, 로봇 상태를 받아 옵니다. |
| 시각화 | `twolink_gazebo` | 로봇 상태를 RViz와 Gazebo에 표시합니다. |
| 공통 | `twolink_msgs` | 역할 사이에 주고받는 메시지를 정의합니다. |
| 공통 | `twolink_bringup` | 실행 파일(launch)과, 카메라와 로봇을 대신하는 가짜 노드를 둡니다. |

## 토픽 명세

| 경계 | 토픽 | 타입 | 발행 | 구독 |
|---|---|---|---|---|
| 1 | `/aruco/marker` | `twolink_msgs/MarkerObservation` | 인식 | 기구학·제어 |
| 2 | `des_value` | `twolink_msgs/CMD` | 기구학·제어 | 메인 |
| 3 | `robot_state` | `twolink_msgs/XYpos` | 메인 | 시각화, 기구학·제어 |

카메라 영상은 카메라를 연결한 PC 안에서만 사용하고, 다른 PC로 보내지 않습니다.

### 경계 1: `MarkerObservation`

| 필드 | 타입 | 설명 |
|---|---|---|
| `header.stamp` | 시각 | 영상을 찍은 시각입니다. 영상 메시지의 값을 그대로 복사합니다. |
| `header.frame_id` | 문자열 | 카메라 좌표계 이름입니다. 영상 메시지의 값을 그대로 복사합니다. |
| `detected` | bool | 마커를 찾았는지 나타냅니다. |
| `id` | int32 | 마커 번호입니다. 마커를 찾지 못하면 -1입니다. |
| `pose` | `geometry_msgs/Pose` | 카메라 기준 마커 자세입니다. `detected`가 false이면 무시합니다. |

인식 노드는 마커를 찾지 못한 프레임에도 `detected=false`로 메시지를 발행합니다.
받는 쪽은 이 값으로 마커를 놓친 상황과 통신이 끊긴 상황을 구분합니다.

### 경계 2: `CMD`

| 필드 | 타입 | 설명 |
|---|---|---|
| `q1des`, `q2des` | float32 | 관절 1, 2의 목표 각도 [rad]입니다. |
| `xdes`, `ydes` | float32 | 사용하지 않습니다. 0으로 둡니다. |

`serial_node`는 관절 모드로 명령을 보내므로 로봇은 관절 목표만 따릅니다. 로봇과의 통신 주기는 10 Hz입니다.

### 경계 3: `XYpos`

| 필드 | 타입 | 설명 |
|---|---|---|
| `qpos1`, `qpos2` | float32 | 관절 1, 2의 현재 각도 [rad]입니다. |
| `qvel1`, `qvel2` | float32 | 관절 1, 2의 현재 각속도 [rad/s]입니다. |
| `xpos`, `ypos`, `xvel`, `yvel` | float32 | 로봇 보드가 보내는 직교 좌표 위치와 속도입니다. |

## 공통 규칙

- 길이는 m, 각도는 rad를 사용합니다.
- 카메라 좌표계는 카메라가 바라보는 방향이 z, 영상의 오른쪽이 x, 영상의 아래쪽이 y입니다.
- 토픽 이름과 타입은 이 문서의 표를 따릅니다. 표에 없는 토픽을 역할 사이에 새로 쓰려면 먼저 이 문서에 추가합니다.

## 메시지를 수정하는 절차

1. `twolink_msgs/msg/` 안의 파일을 수정하고, 이 문서의 표도 함께 고칩니다.
2. 변경 내용을 커밋해서 팀원 모두가 같은 커밋을 받습니다.
3. 모든 PC에서 `twolink_msgs`를 다시 빌드합니다.

PC마다 메시지 정의가 다르면 서로 통신할 수 없습니다.

## 빌드

저장소 폴더를 그대로 작업공간으로 사용합니다.

(환경 불필요: 우분투 시스템 셸)
```bash
cd ~/workspace/projects/hyu/robot_programing
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

새 터미널을 열 때마다 마지막 줄의 `source install/setup.bash`를 다시 실행합니다.

## 카메라와 로봇 없이 실행하기

가짜 마커와 가짜 로봇을 써서 전체 흐름을 한 PC에서 시험할 수 있습니다.

(환경 불필요: 우분투 시스템 셸, 빌드 후 `source install/setup.bash`를 실행한 터미널)
```bash
ros2 launch twolink_bringup sim_pipeline.launch.py
```

| 노드 | 대신하는 것 | 구독 | 발행 |
|---|---|---|---|
| `fake_marker` | 카메라와 인식 노드 | `robot_state` | `/aruco/marker` (30 Hz) |
| `tracking_node` | (실제 추종 노드) | `/aruco/marker`, `robot_state` | `des_value` (10 Hz) |
| `fake_robot` | 로봇과 `serial_node` | `des_value` | `robot_state` (10 Hz) |
| `joint_publisher.py` | (실제 시각화 노드) | `robot_state` | `joint_states` |

가짜 마커는 로봇 앞 0.45 m 지점에서 좌우로 0.15 m씩 움직입니다.
다른 터미널에서 `ros2 topic echo /robot_state`를 실행하면 `qpos2`가 마커를 따라 바뀌는 것을 볼 수 있습니다.

`fake_robot`은 `serial_node`와 같은 토픽을 사용하므로, 실제 로봇을 연결했을 때는 함께 실행하지 않습니다.

자기 역할의 노드만 실제 노드로 바꾸고 나머지는 가짜 노드로 두면, 다른 사람의 작업을 기다리지 않고 개발할 수 있습니다.

## 테스트

(환경 불필요: 우분투 시스템 셸, 빌드 후 `source install/setup.bash`를 실행한 터미널)
```bash
python3 -m pytest twolink_kinematics/test twolink_bringup/test
```

## 여러 PC에서 실행할 때

- 모든 PC를 같은 네트워크에 연결합니다.
- 모든 PC의 `ROS_DOMAIN_ID`를 같은 값으로 맞춥니다.
- 모든 PC에서 같은 커밋을 받아 빌드합니다.
