# object_gs (Ubuntu) — RealSense + ArUco 실시간 3D Gaussian Splatting

RealSense로 찍은 장면을 실시간으로 3DGS로 복원하고, ArUco 마커의 위치·자세를 추적합니다.

| 모드 (`config.yaml`의 `mode`) | 하는 일 |
|---|---|
| `track` (기본) | 방/책상을 3DGS로 복원하고, 그 3D 장면 안에 마커의 실시간 위치·자세를 표시합니다. 마커와 그걸 든 손은 배경에서 제외합니다. 포즈는 `output/marker_poses.csv`에 매 프레임 기록됩니다 |
| `reconstruct` | 마커를 붙인 물체 자체를 별도 가우시안으로 복원합니다 |

지금은 **카메라 고정**을 가정합니다. 실행 중 카메라가 움직이면 다시 시작해야 합니다.

## 1. 설치 (처음 한 번)

준비물: Ubuntu 22.04 / 24.04, NVIDIA GPU + 드라이버, **CUDA 툴킷 12.x**

```bash
sudo apt install git build-essential python3-venv curl
nvcc --version          # CUDA 12.x 가 나와야 합니다 (없으면 CUDA 툴킷 설치)

cd object_gs_ubuntu
bash setup_ubuntu.sh --udev
```

`setup_ubuntu.sh`가 하는 일 (10분 내외):
1. `.venv` 가상환경 생성, PyTorch(CUDA 12.8 빌드)와 패키지 설치
2. MonoGS의 래스터라이저(`diff-gaussian-rasterization`, `simple-knn`)를 `third_party/`에 받아 이 GPU용으로 빌드
   (최신 GCC에서 `simple-knn`이 `FLT_MAX` 때문에 빌드가 실패하는 문제를 자동으로 고침)
3. `--udev`: RealSense를 sudo 없이 쓰기 위한 USB 권한 설치 (sudo 비밀번호를 묻습니다). 끝나면 RealSense를 **뽑았다 다시 꽂으세요**
4. GPU, RealSense 연결 자체 점검

설치 옵션:
| 상황 | 명령 |
|---|---|
| `nvcc`가 CUDA 12.6 등 다른 버전 | `TORCH_CUDA=cu126 bash setup_ubuntu.sh` (PyTorch와 nvcc의 CUDA **주 버전**이 같아야 함) |
| Python 버전 지정 (3.10~3.12 권장) | `PYTHON=python3.12 bash setup_ubuntu.sh` |
| `nvcc`가 PATH에 없음 | `CUDA_HOME=/usr/local/cuda-12.8 bash setup_ubuntu.sh` |

## 2. 실행

```bash
./run_ros.sh            # ROS 2 카메라 토픽 (로봇 제어와 카메라 공유, 기본)
./run_synthetic.sh      # 하드웨어 없이 합성 장면으로 확인 (회전하는 상자)
./run_realsense.sh      # RealSense를 직접 엶 (ROS 카메라 드라이버와 동시 사용 불가)
```

### 로봇 제어와 같이 실행 (`run_ros.sh`)

RealSense는 ROS 드라이버 하나만 열고, `marker_detection`과 3DGS가 같은 토픽을 받습니다.
`.venv`는 시스템 `python3`(Ubuntu 22.04 = 3.10)로 만들어야 `rclpy`를 쓸 수 있습니다.

```bash
# 터미널마다 먼저: source /opt/ros/humble/setup.bash && source ~/Desktop/robot_programing-main/install/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true \
  rgb_camera.color_profile:=640x480x30 depth_module.depth_profile:=640x480x30   # 1. 카메라
ros2 launch twolink_gazebo gazebo.launch.py                                      # 2. 시각화
ros2 run marker_detection detection_realsense                                    # 3. 마커 인식
ros2 run twolink_kinematics tracking_node                                        # 4. 기구학·제어
ros2 run twolink_control serial_node                                             # 5. 로봇 (실기기)
cd ~/Desktop/robot_programing-main/object_gs_ubuntu && ./run_ros.sh              # 6. 3DGS
```

- 받는 토픽: `config.yaml`의 `ros` 항목 (컬러, 정렬된 깊이, `camera_info`)
- 카메라가 로봇팔에 달린 경우: `robot_state`의 관절각으로 매 프레임 카메라 위치를 계산해서 3DGS 시점이 팔을 따라 움직입니다
  - 카메라 장착 위치는 `twolink_kinematics/twolink_kinematics/arm_model.py`의 `camera_x`, `camera_y`, `camera_yaw` (로봇 제어와 같은 값)
  - 마커를 따라 팔이 돌면 카메라가 10°/5 cm 움직일 때마다 키프레임을 추가해서 주변 공간이 맵으로 쌓임 (마커가 안 보여도 추가)
  - 관절 속도가 `max_kf_vel`(기본 0.3 rad/s)보다 빠를 때는 건너뜀. 돌 때 맵이 번지면 이 값을 낮추거나 `state_latency_s`를 올림
  - 오른쪽 두 화면: 로봇 베이스를 중심으로 도는 시점, 위에서 본 전체 맵 (초록 = 카메라 경로, 빨강 = 베이스)
  - 월드 좌표계 = 시작할 때의 카메라 위치. 로봇 없이 고정 카메라로 쓰려면 `./run_ros.sh --fixed-camera`

- 실행 권한 오류가 나면 `chmod +x *.sh` 또는 `bash run_realsense.sh`
- 추가 인자는 `main.py`로 전달됩니다: `./run_synthetic.sh --headless --duration 60` (창 없이 60초 자체 테스트 + 품질 측정)

키: `q` 종료(자동 저장) · `s` 저장 · `k` 키프레임 수집 켜기/끄기 · `o` 시점 회전 켜기/끄기

`track` 모드 화면:
```
┌──────────────────────────┬──────────────────────────┐
│ 입력 + 마커 축 + 포즈 수치 │ 3DGS 렌더링 + 마커         │
├──────────────────────────┼──────────────────────────┤
│ 3D 장면 돌려보기           │ 위에서 본 장면             │
│ (흰색=카메라, 주황=궤적)   │                          │
└──────────────────────────┴──────────────────────────┘
```

결과는 `output/`에 저장됩니다.
- `background.ply`, `object.ply`: 표준 3DGS 형식. [SuperSplat](https://superspl.at/editor)에 끌어다 놓으면 3D로 볼 수 있습니다
- `marker_poses.csv`: `t,x,y,z,qw,qx,qy,qz` (카메라 좌표계, 미터, 쿼터니언)

## 3. 마커 준비

```bash
.venv/bin/python tools/make_markers.py marker --id 0 --size-mm 60
```
- `markers/`의 PNG를 **실제 크기(100%)** 로 인쇄합니다.
- 인쇄된 **검은 정사각형** 한 변을 자로 재서 `config.yaml`의 `aruco.marker_size`(미터, 예: `0.06`)에 넣습니다.
- 출력한 id와 `config.yaml`의 `aruco.object_markers` 번호가 같아야 합니다 (기본 `0`).

## 4. 설정 (`config.yaml`)

| 항목 | 설명 |
|---|---|
| `mode` | `track` / `reconstruct` |
| `aruco.marker_size` | 마커 검은 사각형 한 변 (m) |
| `track.mask_box_min/max` | `track` 모드: 마커 주변 이 범위는 "움직이는 것"으로 보고 배경 학습에서 제외 |
| `mapping.object_bbox_min/max` | `reconstruct` 모드: 마커 기준으로 물체를 감싸는 상자. 안의 점은 물체, 밖은 배경 |
| `masking.mask_skin` | 피부색(손) 영역을 학습에서 제외. 벽/책상이 피부색과 비슷해 구멍이 생기면 `false` |
| `mapping.downscale` | 매핑 해상도 배율 (0.5 = 320×240). 1.0이면 선명하지만 약 3배 느림 |

마커 좌표계: x 오른쪽, y 종이 위쪽, z 종이 밖(카메라 쪽).

## 5. 잘 안 될 때

| 증상 | 대책 |
|---|---|
| `nvcc not found` | CUDA 툴킷 12.x 설치 후 `export PATH=/usr/local/cuda/bin:$PATH` |
| `major versions must match` | `TORCH_CUDA`를 nvcc 버전에 맞추기 (예: CUDA 12.4 → `cu124`) |
| `Device or resource busy` (RealSense) | 다른 프로그램(realsense-viewer 등)이 카메라를 쓰는 중. 종료 후 다시 실행 |
| RealSense가 안 잡힘 | `bash setup_ubuntu.sh --udev` 후 다시 꽂기, USB 3 포트 사용 |
| 창이 안 뜸 (Wayland) | 실행 스크립트가 `QT_QPA_PLATFORM=xcb`를 설정합니다. 그래도 안 되면 로그인 화면에서 "Ubuntu on Xorg" 선택 |
| `marker=lost`가 계속 뜸 | 마커 id 확인 (화면에 `id=N`으로 표시됨), 조명 밝게, 60° 이상 기울이지 않기 |
| 손/종이 잔상이 배경에 남음 | 카메라 고정 확인, `mask_skin: true`, `track.mask_box` 넓히기 |

## 6. 로봇팔 (eye-in-hand) 단계

1. 보드 출력: `.venv/bin/python tools/make_markers.py charuco` → 책상에 고정
2. 촬영: `.venv/bin/python tools/handeye.py capture --out calib_data` — 로봇을 15~25개 자세로 옮기며 SPACE (회전 30° 이상, 축을 골고루)
3. 이미지마다 플랜지 포즈를 `calib_data/poses.csv`에 기록
   ```
   image,x,y,z,qw,qx,qy,qz
   img_000.png,0.412,0.035,0.301,0.0,1.0,0.0,0.0
   ```
4. 계산: `.venv/bin/python tools/handeye.py solve --data calib_data` → `calib_data/T_ee_cam.json` (편차 2mm 이내 권장)
5. `camera_pose.RobotStateReader`를 상속해 `get_T_base_ee(t)`, `is_stationary(t)` 구현 (로봇 SDK에서 플랜지 포즈 읽기)
6. `config.yaml`의 `robot.reader`에 `"모듈명:클래스명"` 입력

## 파일 구성

| 파일 | 역할 |
|---|---|
| `main.py` | 캡처 루프, 키프레임 선택, 뷰어, 포즈 기록 |
| `aruco_tracker.py` | 마커 포즈 (뒤집힘 방지, 필터링, 여러 마커 융합) |
| `mapper.py` | 가우시안 최적화 (별도 프로세스) |
| `gaussians.py` | 가우시안 세트, 밀집화/가지치기, PLY 저장 |
| `renderer.py` | 래스터화 (MonoGS의 `diff-gaussian-rasterization`) |
| `camera_pose.py` | 고정 카메라 / 로봇팔 카메라 포즈 |
| `sources.py` | RealSense 입력, 합성 테스트 장면 |
| `tools/` | 마커·보드 생성, hand-eye 캘리브레이션 |
| `setup_ubuntu.sh` | 설치 |
| `run_realsense.sh`, `run_synthetic.sh` | 실행 |

이 폴더는 Windows 버전(`object_gs`)과 코드가 같습니다. Ubuntu 실기기에서는 아직 테스트하지 않았습니다.
