#!/usr/bin/env python3
"""로봇 URDF를 Isaac Sim에서 여는 USD로 변환한다.

Isaac Sim에 들어 있는 URDF 변환 기능(isaacsim.asset.importer.urdf)을 창 없이 실행한다.
결과 USD는 Z축이 위를 향하고 단위는 미터이며, <output>/<로봇 이름>/<로봇 이름>.usda 에 저장된다.

입력은 xacro를 이미 펼친 .urdf 파일이어야 한다. xacro는 ROS 환경에서, 이 스크립트는
isaacsim 환경에서 실행해야 하므로 두 단계로 나눈다.

실행 예:
    # 1) ROS 2 Humble 셸 (저장소 루트, 빌드한 뒤)
    source /opt/ros/humble/setup.bash && source install/setup.bash
    xacro src/twolink_gazebo/urdf/twolinkbot.urdf.xacro show_rotation_ranges:=false \
        > "$HOME/workspace/data/twolinkbot_usd/twolinkbot.urdf"

    # 2) (isaacsim) conda 환경
    python splat_tools/make_robot_usd.py \
        --urdf "$HOME/workspace/data/twolinkbot_usd/twolinkbot.urdf" \
        --output "$HOME/workspace/data/twolinkbot_usd/usd"
"""

import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description="Convert a robot URDF to USD with the Isaac Sim URDF importer.")
parser.add_argument("--urdf", required=True, type=Path, help="URDF file (xacro already expanded)")
parser.add_argument("--output", required=True, type=Path, help="folder to write the USD asset into")
args = parser.parse_args()

if not args.urdf.is_file() or args.urdf.suffix != ".urdf":
    print(f"ERROR: URDF file not found or not a .urdf file: {args.urdf}", file=sys.stderr)
    sys.exit(1)
if args.output.exists():
    print(f"ERROR: {args.output} already exists; move or remove it yourself before running again", file=sys.stderr)
    sys.exit(1)

# Isaac Sim이 시작할 때 명령줄 인자를 자기 설정으로 해석하려 하므로, 이 스크립트의 인자를 지운다.
sys.argv = sys.argv[:1]

import charset_normalizer  # noqa: E402,F401  (Kit의 임포터보다 먼저 일관된 사본을 불러온다)
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.asset.importer.urdf")
app.update()

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

config = URDFImporterConfig(
    urdf_path=str(args.urdf.resolve()),
    usd_path=str(args.output.resolve()),
    collision_from_visuals=False,
    merge_mesh=False,
)
result = URDFImporter(config).import_urdf()

stage = Usd.Stage.Open(result)
print(f"Up axis: {UsdGeom.GetStageUpAxis(stage)}, meters per unit: {UsdGeom.GetStageMetersPerUnit(stage)}")
print(f"Default prim: {stage.GetDefaultPrim().GetPath()}")
print(f"Wrote robot USD to {result}")
app.close()
