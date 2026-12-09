"""arm_model의 좌표 변환 검증."""
import math

import pytest
from twolink_kinematics.arm_model import (
    ArmGeometry, aim_geometry, base_to_camera, camera_pose, marker_normal_in_camera, wrap_angle)

# 카메라가 joint2 축 위에 있고 link2 방향을 바라보는 단순한 치수
SIMPLE = ArmGeometry(link1_length=0.2, camera_x=0.0, camera_y=0.0, camera_yaw=0.0)


def test_wrap_angle_range():
    assert wrap_angle(3.0 * math.pi) == pytest.approx(math.pi)
    assert wrap_angle(-0.5) == pytest.approx(-0.5)
    assert wrap_angle(2.0 * math.pi + 0.3) == pytest.approx(0.3)


def test_camera_pose_straight_arm():
    x, y, heading = camera_pose(0.0, 0.0, SIMPLE)
    assert (x, y, heading) == pytest.approx((0.2, 0.0, 0.0))


def test_camera_pose_bent_arm():
    # joint1을 90도 돌리면 link1이 +y를 향하고, joint2를 -90도 돌리면 카메라는 +x를 본다.
    x, y, heading = camera_pose(math.pi / 2, -math.pi / 2, SIMPLE)
    assert (x, y, heading) == pytest.approx((0.0, 0.2, 0.0), abs=1e-9)


def test_camera_offset_rotates_with_link2():
    geometry = ArmGeometry(link1_length=0.2, camera_x=0.06, camera_y=0.05, camera_yaw=0.0)
    x, y, _ = camera_pose(0.0, math.pi / 2, geometry)
    # link2가 +y를 향하므로 카메라 x 오프셋은 +y로, y 오프셋은 -x로 간다.
    assert (x, y) == pytest.approx((0.2 - 0.05, 0.06))


def test_aim_geometry_measures_from_alignment_point():
    geometry = ArmGeometry(link1_length=0.2, camera_x=0.11, camera_y=0.03, camera_yaw=0.0,
                           aim_x=0.10, aim_y=0.0)
    aim = aim_geometry(geometry)
    assert (aim.camera_x, aim.camera_y) == (0.10, 0.0)
    assert (aim.link1_length, aim.camera_yaw) == (geometry.link1_length, geometry.camera_yaw)
    # 렌즈 정면 0.30 m의 점은 정렬 기준점에서 보면 왼쪽으로 0.03, 앞으로 0.31 떨어져 있다.
    lens_x, lens_y, _ = camera_pose(0.4, 0.7, geometry)
    heading = 0.4 + 0.7
    point = (lens_x + 0.30 * math.cos(heading), lens_y + 0.30 * math.sin(heading))
    assert base_to_camera(0.4, 0.7, point[0], point[1], aim) == pytest.approx((-0.03, 0.31))


def test_base_to_camera_axes():
    # 카메라는 (0.2, 0)에서 +x를 바라본다.
    assert base_to_camera(0.0, 0.0, 0.5, 0.0, SIMPLE) == pytest.approx((0.0, 0.3))
    # base의 +y(왼쪽)에 있는 점은 영상 왼쪽이므로 카메라 x가 음수이다.
    x_cam, z_cam = base_to_camera(0.0, 0.0, 0.5, 0.1, SIMPLE)
    assert (x_cam, z_cam) == pytest.approx((-0.1, 0.3))


def test_marker_normal_facing_camera():
    # 마커가 카메라를 정면으로 보면 마커 좌표계는 카메라 x축으로 180도 돌아가 있다.
    assert marker_normal_in_camera(1.0, 0.0, 0.0, 0.0) == pytest.approx((0.0, -1.0))
