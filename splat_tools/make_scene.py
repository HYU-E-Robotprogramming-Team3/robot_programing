#!/usr/bin/env python3
"""3DGS 결과(.usdz)를 책상 좌표계에 맞추어 놓은 Isaac Sim 장면 파일(.usda)을 만든다.

정합 기록(JSON)에는 COLMAP 좌표계에서 본 책상 좌표계가 들어 있다:
원점(책상 윗면 모서리), X/Y/Z축의 방향, 1 단위당 미터 값.
장면 파일은 원본 .usdz를 수정하지 않고 참조하며, 그 위에 축척, 회전, 이동을 한 번에 적용한다.
결과 장면은 Z축이 위를 향하고 단위는 미터이며, 책상 윗면이 z = 0이다.
확인용으로 실제 크기의 책상 윤곽선을 함께 넣는다.
--robot을 주면 로봇 USD(make_robot_usd.py의 결과)를 책상 좌표계의 지정한 위치와 방향에 함께 놓는다.

실행 예 ((3dgrut) conda 환경):
    python splat_tools/make_scene.py \
        --splat "$HOME/workspace/data/room_splat/runs/room_3dgut_mcmc/undistorted-0612_225607/export_last_lightfield.usdz" \
        --frame "$HOME/workspace/data/room_splat/alignment/desk_frame.json" \
        --output "$HOME/workspace/data/room_splat/scene/room_desk.usda"
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom


def find_splat_prim(stage: Usd.Stage) -> Usd.Prim | None:
    """가우시안 데이터를 담은 프림(ParticleField 계열)을 찾는다."""
    for prim in stage.Traverse():
        if prim.GetTypeName().startswith("ParticleField"):
            return prim
    return None


def desk_matrix(frame: dict) -> np.ndarray:
    """COLMAP 좌표의 점(행 벡터)을 책상 좌표(미터)로 옮기는 4x4 행렬을 만든다."""
    rotation = np.array([frame["x_axis"], frame["y_axis"], frame["z_axis"]], dtype=float)
    scale = float(frame["meters_per_unit"])
    matrix = np.eye(4)
    # USD는 행 벡터 규약(p' = p @ M)을 쓰므로, 회전 행렬을 전치하여 넣는다.
    matrix[:3, :3] = scale * rotation.T
    matrix[3, :3] = -scale * rotation @ np.array(frame["origin"], dtype=float)
    return matrix


def main() -> int:
    parser = argparse.ArgumentParser(description="Write a USD scene that places a 3DGS export in the desk frame.")
    parser.add_argument("--splat", required=True, type=Path, help="3DGS export (.usdz) from 3DGRUT")
    parser.add_argument("--frame", required=True, type=Path, help="alignment record (JSON) with the desk frame")
    parser.add_argument("--output", required=True, type=Path, help="scene file to write (.usda)")
    parser.add_argument("--robot", type=Path, help="robot USD to place on the desk (optional)")
    parser.add_argument("--robot_xy", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Y"),
                        help="position of the robot base on the desk top in meters")
    parser.add_argument("--robot_yaw_deg", type=float, default=0.0,
                        help="rotation of the robot base about the desk Z axis in degrees")
    args = parser.parse_args()

    for path in (args.splat, args.frame) + ((args.robot,) if args.robot else ()):
        if not path.is_file():
            print(f"ERROR: file not found: {path}", file=sys.stderr)
            return 1
    if args.output.exists():
        print(f"ERROR: {args.output} already exists; move or remove it yourself before running again", file=sys.stderr)
        return 1

    frame = json.loads(args.frame.read_text())
    axes = np.array([frame["x_axis"], frame["y_axis"], frame["z_axis"]], dtype=float)
    # 세 축이 서로 수직인 오른손 좌표계인지 확인한다.
    if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-4) or np.linalg.det(axes) < 0:
        print("ERROR: the axes in the frame file are not a right-handed orthonormal set", file=sys.stderr)
        return 1

    source = Usd.Stage.Open(str(args.splat))
    default_prim = source.GetDefaultPrim()
    splat_prim = find_splat_prim(source)
    if not default_prim or splat_prim is None:
        print(f"ERROR: no default prim or no ParticleField prim in {args.splat}", file=sys.stderr)
        return 1

    # 내보낸 파일 안에서 가우시안 프림에 이미 걸려 있는 변환을 상쇄한 뒤, 책상 좌표계로 옮긴다.
    internal = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(splat_prim))
    room_matrix = np.linalg.inv(internal) @ desk_matrix(frame)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(args.output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    room = UsdGeom.Xform.Define(stage, "/World/Room")
    # 데이터 폴더를 통째로 옮겨도 열리도록, 상대 경로로 참조한다.
    relative = os.path.relpath(args.splat.resolve(), args.output.resolve().parent)
    room.GetPrim().GetReferences().AddReference(Sdf.Reference(relative, default_prim.GetPath()))
    room.AddTransformOp().Set(Gf.Matrix4d(room_matrix.tolist()))

    # 확인용: 실제 크기의 책상 윗면 윤곽선 (z = 0)
    width, depth = frame["desk_size_m"]
    outline = UsdGeom.BasisCurves.Define(stage, "/World/DeskOutline")
    outline.CreateTypeAttr(UsdGeom.Tokens.linear)
    outline.CreateWrapAttr(UsdGeom.Tokens.periodic)
    outline.CreatePointsAttr([(0, 0, 0), (width, 0, 0), (width, depth, 0), (0, depth, 0)])
    outline.CreateCurveVertexCountsAttr([4])
    outline.CreateWidthsAttr([0.004])
    outline.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    outline.CreateDisplayColorAttr([(0.0, 1.0, 0.0)])

    if args.robot:
        # 로봇의 베이스 원점을 책상 윗면(z = 0)의 지정한 위치에 놓고, 책상의 Z축을 중심으로 돌린다.
        robot_stage = Usd.Stage.Open(str(args.robot))  # 스테이지를 변수로 잡아 두어야 프림이 유효하다
        robot_default = robot_stage.GetDefaultPrim()
        if not robot_default:
            print(f"ERROR: no default prim in {args.robot}", file=sys.stderr)
            return 1
        robot = UsdGeom.Xform.Define(stage, "/World/Robot")
        robot_relative = os.path.relpath(args.robot.resolve(), args.output.resolve().parent)
        robot.GetPrim().GetReferences().AddReference(Sdf.Reference(robot_relative, robot_default.GetPath()))
        robot.ClearXformOpOrder()
        robot.AddTranslateOp().Set(Gf.Vec3d(args.robot_xy[0], args.robot_xy[1], 0.0))
        robot.AddRotateZOp().Set(args.robot_yaw_deg)

    stage.GetRootLayer().Save()

    print(f"Splat prim: {splat_prim.GetPath()} ({splat_prim.GetTypeName()})")
    print(f"Scale: {frame['meters_per_unit']:.5f} m per COLMAP unit")
    print(f"Reference: {relative}")
    if args.robot:
        print(f"Robot: {robot_relative} at x {args.robot_xy[0]:.3f} m, y {args.robot_xy[1]:.3f} m, yaw {args.robot_yaw_deg:.1f} deg")
    print(f"Wrote scene to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
