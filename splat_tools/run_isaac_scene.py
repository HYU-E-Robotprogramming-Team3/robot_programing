#!/usr/bin/env python3
"""Isaac Sim 창에서 장면을 열고, ROS 2 토픽대로 로봇 관절과 ArUco 마커 판을 움직인다.

make_scene.py가 --robot 으로 만든 장면(/World/Robot 에 로봇이 있는 장면)을 연다.
ROS 쪽은 Gazebo를 쓸 때와 같은 launch를 그대로 실행하면 된다.

구독: joint_states (sensor_msgs/JointState, joint_publisher.py가 발행)
      /marker_display/markers (visualization_msgs/MarkerArray, marker_display.py가 base_link 좌표계로 발행)

마커 판은 aruco_display.py가 Gazebo의 판을 옮기는 것과 같은 규칙으로 옮기고,
마커를 0.5초 동안 찾지 못하면 숨긴다.

로봇의 물리 설정, 마커 판, 구독 그래프는 세션 레이어에만 만들기 때문에, 이 창에서 저장해도
장면 파일은 바뀌지 않는다.

실행 예:
    # 1) ROS 2 Humble 셸 (저장소 루트, 빌드한 뒤)
    source install/setup.bash
    ros2 launch twolink_gazebo sim.launch.py

    # 2) (isaacsim) conda 환경. sim.launch.py는 ROS_DOMAIN_ID를 99로 바꾸므로 같은 값을 준다.
    #    실제 로봇(all.launch.py)을 쓸 때는 ROS_DOMAIN_ID=99 를 붙이지 않는다.
    ROS_DOMAIN_ID=99 python splat_tools/run_isaac_scene.py \
        --scene "$HOME/workspace/data/classroom202_splat/scene/classroom_robot.usda"
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROBOT_PATH = "/World/Robot"
GRAPH_PATH = "/World/RosJointGraph"
# 관절 구동의 강성과 감쇠. 이 값에서 화면의 로봇이 명령을 한 프레임 안에 따라간다.
DRIVE_STIFFNESS = 10000.0
DRIVE_DAMPING = 10.0
# 관절 회전 범위 [deg]. 범위가 없는 회전 관절은 PhysX가 목표 각도를 ±2π 안에서만 받는데,
# joint_publisher.py는 여러 바퀴를 누적한 각도를 보내므로 넉넉한 범위(100바퀴)를 준다.
JOINT_LIMIT_DEG = 36000.0

# 마커 판. 로봇 프림의 원점이 base_link 원점이므로 그 아래에 두면 base_link 좌표를 그대로 쓸 수 있다.
PLATE_PATH = f"{ROBOT_PATH}/DetectedMarker"
PLATE_SIZE = 0.08      # 한 변의 길이 [m]. Gazebo의 마커 판과 같다.
PLATE_TEXTURE = (Path(__file__).resolve().parents[1]
                 / "src/twolink_gazebo/models/aruco_marker_0/materials/textures/aruco_0.png")
PLATE_TIMEOUT = 0.5    # 이 시간 동안 마커를 찾지 못하면 판을 숨긴다 [s]
# marker_display.py가 발행하는 표시 번호
MARKER_BOX_ID = 1      # 마커 위치 (파란 상자)
NORMAL_ARROW_ID = 3    # 마커 법선 (빨간 화살표)

parser = argparse.ArgumentParser(description="Open a scene in Isaac Sim and drive the robot from ROS 2 joint_states.")
parser.add_argument("--scene", required=True, type=Path, help="scene made by make_scene.py with --robot")
args = parser.parse_args()

if not args.scene.is_file():
    print(f"ERROR: scene file not found: {args.scene}", file=sys.stderr)
    sys.exit(1)

# Isaac Sim이 시작할 때 명령줄 인자를 자기 설정으로 해석하려 하므로, 이 스크립트의 인자를 지운다.
sys.argv = sys.argv[:1]

import charset_normalizer  # noqa: E402,F401  (Kit의 임포터보다 먼저 일관된 사본을 불러온다)
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": False})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.ros2.bridge")
app.update()

import omni.graph.core as og  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

omni.usd.get_context().open_stage(str(args.scene.resolve()))
for _ in range(10):
    app.update()
stage = omni.usd.get_context().get_stage()
robot = stage.GetPrimAtPath(ROBOT_PATH)
if not robot or not robot.GetVariantSets().HasVariantSet("Physics"):
    print(f"ERROR: no robot with a Physics variant at {ROBOT_PATH} in {args.scene}", file=sys.stderr)
    app.close()
    sys.exit(1)

# 여기서부터의 변경은 세션 레이어에 기록한다. 세션 레이어는 저장되지 않는다.
stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))

# 로봇 USD는 물리 설정을 변형(variant)으로 갖고 있고, 장면에서는 선택되어 있지 않다.
robot.GetVariantSet("Physics").SetVariantSelection("physx")
# 로봇 USD는 관절체의 뿌리를 base_link에 두는데, 그러면 받침대가 고정되지 않은 관절체가 되어 큰 목표 각도가
# 들어올 때 로봇 전체가 튕겨 나간다. 뿌리를 고정 관절(base_joint)의 조상인 로봇 프림으로 옮겨 받침대를 고정한다.
base_link = stage.GetPrimAtPath(f"{ROBOT_PATH}/Geometry/world/base_link")
base_link.RemoveAPI(UsdPhysics.ArticulationRootAPI)
UsdPhysics.ArticulationRootAPI.Apply(robot)
if not any(prim.IsA(UsdPhysics.Scene) for prim in stage.Traverse()):
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
for joint_name in ("joint1", "joint2"):
    joint = stage.GetPrimAtPath(f"{ROBOT_PATH}/Physics/{joint_name}")
    drive = UsdPhysics.DriveAPI.Apply(joint, "angular")
    drive.CreateStiffnessAttr(DRIVE_STIFFNESS)
    drive.CreateDampingAttr(DRIVE_DAMPING)
    UsdPhysics.RevoluteJoint(joint).CreateLowerLimitAttr(-JOINT_LIMIT_DEG)
    UsdPhysics.RevoluteJoint(joint).CreateUpperLimitAttr(JOINT_LIMIT_DEG)

# 마커 판: 법선이 +X인 정사각형에 ArUco 무늬를 입힌다. 조명과 무관하게 보이도록 무늬를 발광색으로도 쓴다.
half = PLATE_SIZE / 2
plate = UsdGeom.Mesh.Define(stage, PLATE_PATH)
plate.CreatePointsAttr([(0, -half, -half), (0, half, -half), (0, half, half), (0, -half, half)])
plate.CreateFaceVertexCountsAttr([4])
plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
plate.CreateDoubleSidedAttr(True)
UsdGeom.PrimvarsAPI(plate).CreatePrimvar(
    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
material = UsdShade.Material.Define(stage, f"{PLATE_PATH}/Material")
surface = UsdShade.Shader.Define(stage, f"{PLATE_PATH}/Material/Surface")
surface.CreateIdAttr("UsdPreviewSurface")
st_reader = UsdShade.Shader.Define(stage, f"{PLATE_PATH}/Material/StReader")
st_reader.CreateIdAttr("UsdPrimvarReader_float2")
st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
texture = UsdShade.Shader.Define(stage, f"{PLATE_PATH}/Material/Texture")
texture.CreateIdAttr("UsdUVTexture")
texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(PLATE_TEXTURE))
texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
for color_input in ("diffuseColor", "emissiveColor"):
    surface.CreateInput(color_input, Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(material)
plate_translate = plate.AddTranslateOp()
plate_rotate = plate.AddRotateZOp()
plate.MakeInvisible()

# 매 프레임 joint_states의 최신 값을 읽어 같은 이름의 관절에 위치 목표로 준다.
# 마커 토픽은 범용 구독 노드로 받는다. 이 노드는 마커 하나를 JSON 문자열 하나로 내놓는다.
og.Controller.edit(
    {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
    {
        og.Controller.Keys.CREATE_NODES: [
            ("tick", "omni.graph.action.OnPlaybackTick"),
            ("context", "isaacsim.ros2.bridge.ROS2Context"),
            ("subscribe", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
            ("controller", "isaacsim.core.nodes.IsaacArticulationController"),
            ("markers", "isaacsim.ros2.bridge.ROS2Subscriber"),
        ],
        og.Controller.Keys.SET_VALUES: [
            ("subscribe.inputs:topicName", "joint_states"),
            ("controller.inputs:robotPath", ROBOT_PATH),
            ("markers.inputs:messagePackage", "visualization_msgs"),
            ("markers.inputs:messageName", "MarkerArray"),
            ("markers.inputs:topicName", "/marker_display/markers"),
        ],
        og.Controller.Keys.CONNECT: [
            ("tick.outputs:tick", "subscribe.inputs:execIn"),
            ("tick.outputs:tick", "controller.inputs:execIn"),
            ("context.outputs:context", "subscribe.inputs:context"),
            ("tick.outputs:tick", "markers.inputs:execIn"),
            ("context.outputs:context", "markers.inputs:context"),
            ("subscribe.outputs:jointNames", "controller.inputs:jointNames"),
            ("subscribe.outputs:positionCommand", "controller.inputs:positionCommand"),
        ],
    },
)

# 구독과 관절 구동은 Play 상태에서만 동작한다.
omni.timeline.get_timeline_interface().play()
print(f"Listening to joint_states and /marker_display/markers on ROS_DOMAIN_ID {os.environ.get('ROS_DOMAIN_ID', '0')}",
      flush=True)

command = og.Controller.attribute("outputs:positionCommand", f"{GRAPH_PATH}/subscribe")
marker_texts = og.Controller.attribute("outputs:markers", f"{GRAPH_PATH}/markers")
received = False
last_texts = []        # 직전에 처리한 마커 메시지. 발행 시각이 들어 있어서 새 메시지는 항상 다르다.
detected_time = None   # 마커 위치를 마지막으로 받은 시각
plate_visible = False
while app.is_running():
    app.update()
    if not received and len(og.Controller.get(command)) > 0:
        received = True
        print("Received the first joint_states message", flush=True)

    texts = list(og.Controller.get(marker_texts))
    if texts != last_texts:
        if not last_texts:
            print("Received the first /marker_display/markers message", flush=True)
        last_texts = texts
        for marker in map(json.loads, texts):
            if marker["ns"] != "marker_display" or marker["header"]["frame_id"] != "base_link":
                continue
            if marker["id"] == MARKER_BOX_ID:
                point = marker["pose"]["position"]
                plate_translate.Set(Gf.Vec3d(point["x"], point["y"], point["z"]))
                detected_time = time.monotonic()
            elif marker["id"] == NORMAL_ARROW_ID and len(marker["points"]) == 2:
                # 판의 법선(+x)이 마커 법선 방향을 향하게 한다.
                start, end = marker["points"]
                plate_rotate.Set(math.degrees(math.atan2(end["y"] - start["y"], end["x"] - start["x"])))
    show = detected_time is not None and time.monotonic() - detected_time < PLATE_TIMEOUT
    if show != plate_visible:
        plate_visible = show
        if show:
            plate.MakeVisible()
        else:
            plate.MakeInvisible()
app.close()
