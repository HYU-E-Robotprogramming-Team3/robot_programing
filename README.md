# robot_programing

- 2관절 로봇팔과 카메라로 ArUco 마커를 따라가는 ROS 2 Humble 비주얼 서보잉 프로젝트
- 목표: 카메라가 마커와 평행하게 정렬, 마커가 카메라 중앙 위치, 일정한 거리를 유지

## 구조

- 노드별 역할 분배구조 채용
- 컴퓨터 노드간 메시지 고정 설정

```

카메라 ─→ [인식] ─(/aruco/marker)─→ [기구학·제어] ─(des_value)─→ [메인] ─→ 로봇
            │                               ↑                      │
            │ (/aruco/marker)               └─────(robot_state)────┤
            ↓                                                      │
         [시각화] ←──────────────(robot_state)─────────────────────┘
```

| 역할 | 패키지 | 하는 일 |
|---|---|---|
| 인식 | `marker_detection` | 카메라 영상에서 마커 검출, 자세 계산 |
| 기구학·제어 | `twolink_kinematics` | 마커 자세로 관절 목표 계산 |
| 메인 | `twolink_control` | 관절 목표를 로봇에 전달, 로봇 상태 수신 |
| 시각화 | `twolink_gazebo` | 마커 인식 결과와 로봇 상태를 RViz, Gazebo에 표시 |
| 공통 | `twolink_msgs` | 역할 사이에 주고받는 메시지 정의 |

## 토픽 명세

| 토픽 | 타입 | 발행 | 구독 |
|---|---|---|---|
| `/aruco/marker` | `twolink_msgs/MarkerObservation` | 인식 | 기구학·제어, 시각화 |
| `des_value` | `twolink_msgs/CMD` | 기구학·제어 | 메인 |
| `robot_state` | `twolink_msgs/XYpos` | 메인 | 기구학·제어, 시각화 |
| `scan_active` | `std_msgs/Bool` (마지막 값 유지) | 기구학·제어 (`scan_node`) | 기구학·제어 (`tracking_node`) |

- `scan_node`: 시작할 때 관절2를 펴고 관절1을 한 바퀴 돌린 뒤 처음 팔 모양으로 복귀 (3DGS 맵용). 도는 동안 `des_value`를 직접 보내고 `scan_active=true`로 `tracking_node`를 멈춤

- 시각화 노드의 입력: 인식 노드의 `/aruco/marker`, 메인 노드의 `robot_state`
- 카메라 영상은 카메라를 연결한 PC 안에서만 사용, 다른 PC로 전송하지 않음

### `/aruco/marker`: `MarkerObservation`

| 필드 | 타입 | 설명 |
|---|---|---|
| `header.stamp` | 시각 | 영상을 찍은 시각. 영상 메시지의 값을 그대로 복사 |
| `header.frame_id` | 문자열 | 카메라 좌표계 이름. 영상 메시지의 값을 그대로 복사 |
| `detected` | bool | 마커 검출 여부 |
| `id` | int32 | 마커 번호. 검출 실패 시 -1 |
| `pose` | `geometry_msgs/Pose` | 카메라 기준 마커 자세. `detected`가 false이면 무시 |

- 마커를 찾지 못한 프레임에도 `detected=false`로 발행
- 받는 쪽은 이 값으로 마커를 놓친 상황과 통신이 끊긴 상황을 구분

### `des_value`: `CMD`

| 필드 | 타입 | 설명 |
|---|---|---|
| `q1des`, `q2des` | float32 | 관절 1, 2의 목표 각도 [rad] |
| `xdes`, `ydes` | float32 | 사용하지 않음. 0으로 설정 |

- `serial_node`가 관절 모드로 명령을 보내므로 로봇은 관절 목표만 추종
- 로봇과의 통신 주기: 10 Hz

### `robot_state`: `XYpos`

| 필드 | 타입 | 설명 |
|---|---|---|
| `qpos1`, `qpos2` | float32 | 관절 1, 2의 현재 각도 [rad] |
| `qvel1`, `qvel2` | float32 | 관절 1, 2의 현재 각속도 [rad/s] |
| `xpos`, `ypos`, `xvel`, `yvel` | float32 | 로봇 보드가 보내는 직교 좌표 위치와 속도 |

## 공통 규칙

- 단위: 길이는 m, 각도는 rad
- 카메라 좌표계: 카메라가 바라보는 방향이 z, 영상의 오른쪽이 x, 영상의 아래쪽이 y
- 토픽 이름과 타입은 이 문서의 표를 따름
- 표에 없는 토픽을 역할 사이에 새로 쓰려면 먼저 이 문서에 추가

## 작업 방식

- `main`: 빌드와 실행이 되는 상태를 유지, 직접 push하지 않음
- 역할마다 `main`에서 기능 브랜치를 만들어 작업
- 기능 브랜치에서는 자기 패키지 폴더만 수정

| 역할 | 브랜치 | 수정하는 폴더 |
|---|---|---|
| 인식 | `feat/marker_detection` | `marker_detection/` |
| 기구학·제어 | `feat/twolink_kinematics` | `twolink_kinematics/` |
| 메인 | `feat/twolink_control` | `twolink_control/` |
| 시각화 | `feat/twolink_gazebo` | `twolink_gazebo/` |

- 공통 파일(`twolink_msgs/`, `README.md`): 팀에 먼저 알린 뒤 별도 브랜치에서 수정, 기능 브랜치보다 먼저 `main`에 반영
- `main` 반영: 기능 브랜치를 push한 뒤 GitHub에서 PR로 병합
- PR 전 확인: 자기 패키지의 테스트 통과, `main`의 최신 내용 반영
- 다른 PR이 병합된 뒤: 자기 브랜치에 `main`을 받아 옴

## 메시지 수정 절차

1. `twolink_msgs/msg/` 안의 파일을 수정하고, 이 문서의 표도 함께 수정
2. 변경 내용을 커밋해서 팀원 모두가 같은 커밋을 받음
3. 모든 PC에서 `twolink_msgs`를 다시 빌드

- 주의: PC마다 메시지 정의가 다르면 서로 통신할 수 없음

## 여러 PC에서 실행할 때

- 모든 PC를 같은 네트워크에 연결
- 모든 PC의 `ROS_DOMAIN_ID`를 같은 값으로 설정
- 모든 PC에서 같은 커밋을 받아 빌드
